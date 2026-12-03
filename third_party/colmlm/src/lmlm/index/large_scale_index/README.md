# Large-Scale FAISS Index Pipeline

This module builds and queries FAISS indices over corpora too large to fit
in memory on a single machine. Vectors and metadata live as per-shard files
on disk; the pipeline composes them into a searchable index step by step,
with optional collapse-to-single-file and multi-dataset concatenation
stages.

## Pipeline at a glance

```
embedding_workers/     ->  *_vectors.npy + *_entries.jsonl shards
                                   |
build_index.py (train) ->  trained_empty/
                                   |
        +------- single-machine -------+------- distributed -------+
        |                              |                          |
build_index.py (add)            index_build_workers/        merge_index_shards.py
        |                              |                          |
        +-------- non-sharded ---------+--- sharded layout --------+
                       |                          |
                       |              (optional) merge_sharded_index.py
                       |                          |
                       +-> single-file index <----+
                                   |
                       (optional) build_sqlite_db.py        -> entries.db
                       (optional) build_id_mapping_sqlite_db.py -> faiss_id_to_entry_id.db

To grow the global FAISS id space with another dataset:
   concat_sharded_indices.py + merge_entries_dbs.py
   (optionally followed by merge_sharded_index.py and
    build_id_mapping_sqlite_db.py against the combined layout)
```

## Building an index for one dataset

### 1. Embedding shards

Produced by the embedding pipeline under `embedding_workers/`. Out of scope
here. The output is a directory tree containing pairs of files per shard:

- `*_vectors.npy` -- the embedding matrix
- `*_entries.jsonl` -- one JSON entry per row of the matrix; each line
  carries at least an `id` field

Everything below treats this directory as the input root (referred to via
the `embeddings_base_dir` config key).

### 2. Train the empty index

`build_index.py` selects a random subset of shards, samples up to
`num_train_vectors` vectors from them, and trains the FAISS index described
by `factory_string`. Key config keys:

- `factory_string`, `dim`, `metric`, `normalize` -- index shape.
- `num_train_vectors` -- training-set size.
- `train_on_gpu`, `add_on_gpu`, `gpu_ids`, `use_float16`, `use_cuvs` --
  GPU placement and codec knobs.
- `hnsw_ef_construction`, `hnsw_ef_search`, `nprobe` -- search-time params
  that get baked into the saved index.

Setting `train_only: true` stops after training and writes the trained
empty index to `<output_dir>/trained_empty/{faiss.index, index_config.json}`.
This is the cheap pre-step that the distributed add path picks up.

### 3. Add vectors

#### Option A: single-machine

`build_index.py` with `train_only: false`. This walks every shard, adds
vectors to the index (training first if `trained_empty/` is absent;
otherwise reuse it via `resume_from_trained: true`), and writes:

- `faiss.index` + `index_config.json` -- the final FAISS index
- `manifest.json` -- maps faiss-id ranges to embedding shard files
- `faiss_id_to_entry_id.txt` -- one entry id per line; line `N` is faiss
  id `N` (empty when the entry could not be read)
- `build_config.json` -- provenance copy of the config

If `max_vectors_per_shard` is set, this path instead writes the sharded
layout described below (one FAISS file per group of vectors) -- useful
when the final index won't fit in RAM as a single file.

#### Option B: distributed (SLURM)

`index_build_workers/run_manager.py` bin-packs embedding super-shards into
tasks under `max_vectors_per_task` and submits one SLURM array task per
group. Each worker (`index_build_workers/worker.py`):

- clones `trained_empty/` (path supplied via `trained_index_dir`)
- adds its assigned super-shards' vectors
- writes a per-task FAISS file + local manifest under
  `<output_base_dir>/shards/task_NNNNN/`, plus a `_COMPLETE` marker

After all tasks finish, `merge_index_shards.py` discovers the task dirs
under `<workers_output_dir>/shards/` and synthesizes the top-level sharded
layout:

- `sharded_manifest.json` -- which task dir holds which faiss-id range
- `manifest.json` -- merged version of the per-task manifests, with
  globally shifted `start_id`s
- `faiss_id_to_entry_id.txt` -- built from the embedding shards' jsonl
  files
- `build_config.json` -- provenance

The result is loadable by `ShardedIndexSearcher.load(...)`.

### 4. (Optional) Collapse to a single-file index

`merge_sharded_index.py` reads a sharded layout, merges every per-task
FAISS file into one in-memory index via FAISS `merge_from`, and writes a
self-contained single-file index dir:

- `faiss.index` (single file) + `index_config.json`
- `manifest.json`, `faiss_id_to_entry_id.txt` (copied through)
- `faiss_id_to_entry_id.db` (copied if present)

Requires that the merged index fits in RAM and that the index type
supports `merge_from` (IVF-based and Flat indices do; HNSW does not).
Loadable by `LargeScaleIndex.load(...)`.

### 5. Build the entries DB

`build_sqlite_db.py` reads every `*_entries.jsonl` under
`embeddings_base_dir` and writes a SQLite table
`entries(entry_id TEXT PRIMARY KEY, data TEXT NOT NULL)` to
`output_db_path`. Used at search time to resolve a faiss-id's `entry_id`
back to the full entry JSON without re-reading shard files.

Independent of the index build -- can run in parallel.

### 6. (Optional) Build the SQLite faiss_id -> entry_id mapping

`build_id_mapping_sqlite_db.py` streams `faiss_id_to_entry_id.txt` into a
`faiss_id_to_entry_id.db` SQLite file. Use when the positional in-memory
list (one Python string per faiss id) would be too large. The reader picks
it up automatically when `use_sqlite_id_mapping=True` is passed to
`LargeScaleIndex.load` / `ShardedIndexSearcher.load`.

## Adding a second dataset to an existing index

You can grow an existing index's faiss-id space with another dataset *as
long as the second build uses the same trained template* (so OPQ rotation,
IVF centroids, and PQ codebook all match).

### A. Re-use the trained template

Run the same Step 1 -> Step 3 pipeline for the new dataset, with:

- `trained_index_dir` (or `resume_from_trained: true` on `build_index.py`)
  pointing at the *existing* `trained_empty/`
- a fresh output directory

Result: a second sharded layout (or single-file index) with the same
`factory_string` / `dim` / `metric` / `normalize` as the original.

### B. Concatenate the index layouts

`concat_sharded_indices.py` takes any number of input dirs and writes a
combined sharded layout. Each input may be either:

- a sharded layout (`sharded_manifest.json` + `manifest.json` +
  `faiss_id_to_entry_id.txt`), or
- a merged single-file index (`faiss.index` + `index_config.json` + the
  same two side-files), which is automatically treated as a one-shard
  sharded layout pointing at the dir itself.

The script:

- validates that `dim`, `factory_string`, `metric`, and `normalize` match
  across inputs (mismatched codebooks would silently produce a
  non-searchable union)
- shifts each input's `base_offset` and `start_id` by the running total of
  preceding inputs' vector counts
- byte-concatenates the `faiss_id_to_entry_id.txt` files in input order
- references all per-shard FAISS files in place by absolute path -- no
  large files are copied

Result: a sharded layout loadable by `ShardedIndexSearcher.load(...)`.

### C. Merge entries DBs

`merge_entries_dbs.py` ATTACHes each source DB to the target and runs an
`INSERT OR IGNORE` (default) or `INSERT OR REPLACE` from
`src.entries` into the target's `entries` table. Key behavior:

- creates the target DB with the standard schema if it doesn't exist;
  otherwise mutates the existing one in place
- on `entry_id` collisions, `on_conflict: ignore` keeps the target row
  and `on_conflict: replace` overwrites it
- finalizes the target in DELETE journal mode (no `-wal` file), so the
  result is safe for readers that open it with `immutable=1`

Entry ids must be unique across datasets if you care about collision-free
results -- otherwise the conflict policy decides which row survives.

### D. (Optional) Rebuild the faiss_id -> entry_id mapping DB

The concat step does *not* combine `faiss_id_to_entry_id.db` files (their
layout is row-per-non-empty-id, not positional, so a byte concat would not
work). If you use the SQLite mapping path, re-run
`build_id_mapping_sqlite_db.py` against the combined `.txt`.

### E. (Optional) Collapse the combined sharded layout to a single file

Run `merge_sharded_index.py` on the concatenated dir exactly as you would
on any other sharded layout. Same RAM and index-type constraints apply.

## Artifact reference

| Artifact | Produced by | Consumed by |
| --- | --- | --- |
| `*_vectors.npy`, `*_entries.jsonl` (per-shard) | `embedding_workers/` | `build_index.py`, `build_sqlite_db.py` |
| `trained_empty/{faiss.index, index_config.json}` | `build_index.py` (train_only or first pass) | `build_index.py` (resume), `index_build_workers/worker.py` |
| `shards/task_NNNNN/{faiss.index, index_config.json, manifest.json, _COMPLETE}` | `index_build_workers/worker.py` | `merge_index_shards.py` |
| `sharded_manifest.json` | sharded `build_index.py`, `merge_index_shards.py`, `concat_sharded_indices.py` | `ShardedIndexSearcher`, `merge_sharded_index.py`, `concat_sharded_indices.py` |
| `manifest.json` | every index-producing script above | every index-consuming script above |
| `faiss_id_to_entry_id.txt` | every index-producing script above | resolution path at search time; `build_id_mapping_sqlite_db.py` |
| `faiss_id_to_entry_id.db` | `build_id_mapping_sqlite_db.py`; copied through by `merge_sharded_index.py` | `LargeScaleIndex`, `ShardedIndexSearcher` (opt-in) |
| `faiss.index` + `index_config.json` (top-level, single-file) | non-sharded `build_index.py`, `merge_sharded_index.py` | `LargeScaleIndex`, `ShardedIndexSearcher` (per-shard load), `concat_sharded_indices.py` |
| `entries.db` | `build_sqlite_db.py`, `merge_entries_dbs.py` | `LargeScaleIndex`, `ShardedIndexSearcher` at search time |
| `build_config.json` | every index-producing script | informational; provenance only |

## Searching

- Sharded layout -> `ShardedIndexSearcher.load(...)`.
- Single-file layout -> `LargeScaleIndex.load(...)`.

Both accept an optional `db_path=` pointing at an `entries.db` for fast
metadata resolution, and an opt-in `use_sqlite_id_mapping=True` for the
RAM-light mapping path.
