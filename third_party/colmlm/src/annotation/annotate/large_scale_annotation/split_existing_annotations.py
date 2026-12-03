#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "loguru",
#   "pyrallis",
#   "tqdm",
#   "pyyaml",  # used by _reject_renamed_keys to read raw YAML for the renamed-key guard
# ]
# ///
"""
Split an already-annotated directory into train/val/test (or arbitrary) splits.

Takes an existing annotation output (from the large-scale annotation manager)
and reorganizes it into split-specific subdirectories with shuffled shards.

Architecture (bytes-only, single-phase + incremental index):
    Reader threads open source shard files in BINARY mode and forward whole-line
    raw bytes (no json.loads, no dict allocation) to writer threads via
    per-writer queues, along with the line's id (extracted by the reader's
    byte-prefix scan). Writers buffer raw bytes per super-shard and append
    directly via os.write. After every successful shard-bytes flush, the
    writer ALSO appends the corresponding `{"id": ..., "shard": "..."}`
    entries to that super-shard's annotations/index.jsonl. The legacy
    sharded-annotations writer is bypassed entirely; per-flush shutil.copy2
    backups are gone. There is no separate "round 2" rebuild — the index
    file is the progress checkpoint.

The on-disk output format is unchanged:
    base_output_dir/<new_splits_base_name>/<split_name>/super_shard_NNNN/annotations/
        ├── shard_NNNN.jsonl   {"id": ..., "text": ..., "annotated_text": ...}
        └── index.jsonl        {"id": ..., "shard": "shard_NNNN.jsonl"}

Crash-safety contract:
    Per flush, the writer always (1) os.writes shard bytes, then (2) os.writes
    the matching index entries. Crashes between those two writes (or mid-write)
    leave at most ONE id "on disk but not in the index" — that id will be
    re-routed on resume, producing a small leak of dead bytes (the original
    line in the truncated-tail of the old shard) but preserving correctness:
    every planned id ends up indexed exactly once.

Determinism contract:
    Given the same `seed` and the same input, the *id-set assigned to each
    super-shard* is byte-identical across runs (driven by
    random.Random(seed).shuffle(ids) on a deterministic id list). The *order
    of lines within each shard_NNNN.jsonl and index.jsonl* is NOT stable
    across runs: it depends on the round-1 reader/writer thread interleaving.

Resume semantics:
    A super-shard is COMPLETE iff its index.jsonl covers every planned id;
    PARTIAL iff index.jsonl exists but is missing planned ids; FRESH iff
    index.jsonl does not exist. Resume is the default — partial super-shards
    have their missing ids routed into a fresh shard at
    `max_existing_shard_idx + 1`. Set `allow_wipe_partial: true` in the YAML
    to wipe partial super-shards (and start them over) instead of resuming.

Usage:
    uv run src/annotation/annotate/large_scale_annotation/split_existing_annotations.py \
        --config_path split_config.yaml
"""

import json
import os
import random
import resource
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BufferedReader
from pathlib import Path
from queue import Empty, Full, Queue

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pyrallis
import yaml
from loguru import logger
from tqdm import tqdm

from annotation.annotate.sharded_cache import (
    ANNOTATIONS_SUBDIR,
    INDEX_FILE,
    SHARD_EXTENSION,
    SHARD_PREFIX,
)


# Module-level constants for the byte-prefix id scan.
# The manager uses default json.dumps separators (", ", ": "), so the
# on-disk prefix is `{"id": "..."` with a space. We accept both spaced and
# unspaced variants for robustness.
_ID_PREFIX_KEY = b'{"id"'
_ID_PREFIX_KEY_LEN = len(_ID_PREFIX_KEY)
_BYTE_SPACE = ord(" ")
_BYTE_TAB = ord("\t")
_BYTE_COLON = ord(":")
_BYTE_DQUOTE = ord('"')

# Map of removed/renamed YAML keys -> message describing what to do.
# Kept here (rather than inline in `_reject_renamed_keys`) so future renames
# add a single line of data rather than another `if` branch.
_RENAMED_KEYS: dict[str, str] = {
    "write_batch_size": (
        "renamed to `write_batch_size_bytes` (now a byte budget, not an entry "
        "count). Set e.g. `write_batch_size_bytes: 10485760` (10 MB)."
    ),
    "resume_partial": "removed; resuming from partial super-shards is the default. Delete this key.",
    "index_rebuild_workers": "removed; index.jsonl is built incrementally. Delete this key.",
}


@dataclass(kw_only=True)
class SplitExistingAnnotationsConfig:
    """Configuration for splitting existing annotations into train/val/test."""
    base_output_dir: Path
    """Path to the existing annotated directory (output from the manager)."""
    split_files: dict[str, Path]
    """Mapping from split name -> path to .txt file with one ID per line.
    IDs must be post-add_unique_ids (the IDs stored in the annotation shards)."""
    new_splits_base_name: str
    """Name for the new splits directory under base_output_dir."""
    samples_per_super_shard: int = 50000
    """Target number of samples per super-shard. Actual super-shard count is computed per split."""
    num_readers: int = 32
    """Number of reader threads that scan source shard files."""
    num_writers: int = 16
    """Number of writer threads that flush entries to super-shard directories."""
    num_index_workers: int = 16
    """Number of parallel workers for reading SOURCE-side index files (step 3 of orchestrator).
    Set to 0 to read sequentially in the main process."""
    write_batch_size_bytes: int = 10 * 1024 * 1024
    """Bytes to buffer per super-shard before flushing to disk.
    Default 10 MB matches max_shard_size_bytes so each flush typically straddles
    at most one shard rotation. Coupled with the FD pool: live buffer count is
    bounded by max_open_output_shards (see _WriterPool eviction)."""
    seed: int = 42
    """Random seed for shuffling."""
    max_shard_size_bytes: int = 10 * 1024 * 1024
    """Maximum size per output shard file (bytes)."""
    max_open_shards_per_reader: int = 64
    """Maximum source shard files a single reader holds open at once.
    Bounds total reader FDs to roughly num_readers * this value."""
    max_open_output_shards: int = 64
    """Per-writer LRU cap on simultaneously open OUTPUT shard FDs and live
    per-super-shard byte buffers (eviction is coupled). Each slot also owns a
    parallel index.jsonl FD, so total per-writer FDs are bounded at
    2 * max_open_output_shards. Default 64 chosen so
    num_writers * max_open_output_shards * write_batch_size_bytes
    = 16 * 64 * 10 MB = ~10 GB worst-case buffer RAM, well under budget. Default
    is a tuning knob with no obviously-correct user choice; safe to leave."""
    allow_wipe_partial: bool = False
    """Safety gate: when False (default), the script RESUMES from any partial
    super-shard (index.jsonl exists but does not yet cover every planned id) by
    routing only the missing ids into a fresh shard at
    `max_existing_shard_idx + 1`. When True, the script WIPES partial
    super-shards before re-routing (deletes shard_*.jsonl, index.jsonl, and any
    .tmp/.backup leftovers). MUST default to False: wiping is destructive and
    silent overwrites lose data."""


def _extract_id_bytes(line: bytes) -> str | None:
    """Extract the `id` field from a serialized annotation line WITHOUT json.loads.

    Contract:
      - Caller may pass a line with or without a trailing b"\\n". Both b"\\n"
        and b"\\r\\n" terminators are tolerated (we only inspect the prefix
        and the next b'"'; the trailing CR/LF never appears before the
        closing quote of the id value because the id value never contains a
        bare unescaped quote).
      - Returns None when the line does not start with `{"id"...` (partial
        line, upstream variation, blank line, malformed). Also returns None
        if the id slice is not valid UTF-8. Caller decides whether to skip
        or warn.
      - Tolerates the optional whitespace produced by `json.dumps` defaults
        (`{"id": "..."`) AS WELL AS the compact form (`{"id":"..."`).
      - Assumes the manager always serializes `id` first.
        Verified at startup by `_sanity_check_id_first`.
      - Assumes the id value contains no JSON-escaped quotes (`\\"`). All
        producers in this repo emit UUID-like / integer-like ids; ids
        containing a literal `"` would be silently truncated here.
    """
    if not line.startswith(_ID_PREFIX_KEY):
        return None
    n = len(line)
    i = _ID_PREFIX_KEY_LEN
    # Skip optional whitespace before the `:`.
    while i < n and line[i] in (_BYTE_SPACE, _BYTE_TAB):
        i += 1
    if i >= n or line[i] != _BYTE_COLON:
        return None
    i += 1
    # Skip optional whitespace before the opening quote.
    while i < n and line[i] in (_BYTE_SPACE, _BYTE_TAB):
        i += 1
    if i >= n or line[i] != _BYTE_DQUOTE:
        return None
    i += 1
    end = line.find(b'"', i)
    if end == -1:
        return None
    try:
        return line[i:end].decode("utf-8")
    except UnicodeDecodeError:
        return None


def _sanity_check_id_first(some_source_shard_path: Path) -> None:
    """Open one source shard, parse the first non-blank line via json.loads,
    and assert that the dict's first key is 'id'. Fails loudly otherwise.

    This is a SMOKE test, not an exhaustive check: only one shard from one
    task directory is sampled. The upstream contract is
    that *all* shards from a producer serialize `id` first; this check
    catches the common failure mode (a producer-wide layout regression)
    without paying the cost of opening every source shard.
    """
    with open(some_source_shard_path, "rb") as f:
        for raw in f:
            stripped = raw.strip()
            if not stripped:
                continue
            entry = json.loads(stripped)
            first_key = next(iter(entry))
            if first_key != "id":
                raise RuntimeError(
                    f"Source shard {some_source_shard_path} has first key "
                    f"{first_key!r}; the bytes-only splitter requires `id` "
                    f"first. Either fix the upstream serialization or revert "
                    f"to the JSON-based splitter."
                )
            return
    logger.warning(f"Sanity check: source shard {some_source_shard_path} is empty")


class _WriterPool:
    """Per-writer pool of (super-shard -> open shard FD + open index FD) with
    LRU eviction.

    Each writer thread owns one _WriterPool. Buffers are coupled to the FD
    pool: when an FD is evicted, its buffer is drained-then-popped and its
    parallel index FD is also closed. This bounds the live buffer count to
    <= max_open_fds, so the per-writer buffer RAM bound is
    max_open_fds * write_batch_size_bytes regardless of how many super-shards
    the writer is responsible for. Total per-writer FDs are bounded at
    2 * max_open_fds (one shard FD + one index FD per slot).
    """

    def __init__(
            self,
            assigned_keys: list[tuple[str, int]],
            output_base: Path,
            max_shard_size_bytes: int,
            write_batch_size_bytes: int,
            max_open_fds: int,
            start_shard_idx: dict[tuple[str, int], int] | None = None,
    ) -> None:
        """Initialize the per-writer FD pool.

        Pre-creates each assigned super-shard's annotations dir (so the
        first `os.open` never has to wait on mkdir contention).

        Resume contract: the upstream classifier (`_classify_super_shards`)
        guarantees that any super-shard reaching this point is either truly
        new (no shard files / no index) or a partial write whose existing
        shard files we deliberately leave untouched. When the orchestrator
        opts in via `start_shard_idx`, those partial super-shards write
        their remaining ids into a fresh shard at `start_shard_idx[key]`
        (== max_existing + 1). Keys without an entry in `start_shard_idx`
        must have NO existing shard files.

        Args:
            start_shard_idx: per-key index of the first shard to write. Keys
                absent from the dict (or `None`) start at 0. Keys with an
                entry skip the partial-write assertion above and start
                writes at the supplied index, leaving any pre-existing
                shard files on disk untouched.
        """
        self.output_base = output_base
        self.max_shard_size_bytes = max_shard_size_bytes
        self.write_batch_size_bytes = write_batch_size_bytes
        self.max_open_fds = max_open_fds
        if start_shard_idx is None:
            start_shard_idx = {}

        # byte_buffers is an OrderedDict, populated lazily on first append for
        # a given key. Each value is (byte_buffer, id_buffer). The id_buffer
        # mirrors line ordering: position N in the id list corresponds to the
        # N-th `\n`-terminated line in the byte buffer, so that on flush we
        # know which id metadata to write into index.jsonl alongside the
        # shard bytes. Eviction is coupled to open_fds eviction: when an FD
        # is evicted, the associated buffer is drained-then-popped.
        self.byte_buffers: OrderedDict[
            tuple[str, int], tuple[bytearray, list[str]]
        ] = OrderedDict()
        self.current_shard: dict[tuple[str, int], int] = {
            k: start_shard_idx.get(k, 0) for k in assigned_keys
        }
        self.current_shard_bytes: dict[tuple[str, int], int] = {k: 0 for k in assigned_keys}
        self.open_fds: OrderedDict[tuple[str, int], int] = OrderedDict()
        # Parallel pool of index.jsonl FDs (one per super-shard). The index
        # file does NOT rotate when the shard rotates — there is exactly one
        # index.jsonl per super-shard for its lifetime. Eviction is coupled
        # to open_fds: evicting a key's shard FD also pops+closes its index
        # FD if open. This keeps total FDs bounded at 2 * max_open_fds.
        self.open_index_fds: OrderedDict[tuple[str, int], int] = OrderedDict()

        # Pre-create directories so first os.open never has to wait on mkdir
        # contention, and assert clean state (see resume contract above).
        for split_name, idx in assigned_keys:
            key = (split_name, idx)
            d = output_base / split_name / f"super_shard_{idx:04d}" / ANNOTATIONS_SUBDIR
            d.mkdir(parents=True, exist_ok=True)
            if key in start_shard_idx:
                # Resume opt-in: existing shard files are expected and
                # deliberately left untouched. Writes go to a fresh shard
                # at start_shard_idx[key].
                continue
            existing_shards = [
                p for p in d.iterdir()
                if p.name.startswith(SHARD_PREFIX) and p.name.endswith(SHARD_EXTENSION)
            ]
            if existing_shards:
                raise RuntimeError(
                    f"_WriterPool: assigned key {(split_name, idx)} already has "
                    f"shard files on disk: {sorted(p.name for p in existing_shards)}. "
                    f"This means the classifier let a partial-write through. "
                    f"Inspect {d} and either delete the stale shard files or "
                    f"set allow_wipe_partial=true in the YAML."
                )

    def _shard_path(self, key: tuple[str, int]) -> Path:
        """Return the on-disk path to `key`'s current shard file."""
        split_name, idx = key
        n = self.current_shard[key]
        return (
            self.output_base / split_name / f"super_shard_{idx:04d}"
            / ANNOTATIONS_SUBDIR / f"{SHARD_PREFIX}{n:04d}{SHARD_EXTENSION}"
        )

    def _index_path(self, key: tuple[str, int]) -> Path:
        """Return the on-disk path to `key`'s index.jsonl (one per super-shard)."""
        split_name, idx = key
        return (
            self.output_base / split_name / f"super_shard_{idx:04d}"
            / ANNOTATIONS_SUBDIR / INDEX_FILE
        )

    def _close_index_fd(self, key: tuple[str, int]) -> None:
        """Close `key`'s index FD if open (no-op otherwise)."""
        fd = self.open_index_fds.pop(key, None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError as e:
                logger.warning(f"_WriterPool._close_index_fd({key}): {e}")

    def _evict_one(self) -> None:
        """Evict the LRU FD AND drain its buffer to disk before closing.

        If `_flush_to_fd` triggers a shard rotation while draining, it will
        close the old FD and install the new FD into `self.open_fds[key]`
        itself; we detect that case via the (key, new_fd) pair returned by
        `_flush_to_fd` and pop+close the new FD here so the eviction
        actually frees a pool slot. Without this guard we would either
        double-close the original (now-stale) FD or leave the pool one slot
        over its budget.

        The matching index FD (if any) is closed as part of the same
        eviction so the FD budget remains 2 * max_open_fds rather than
        2 * max_open_fds + (drift over time).
        """
        evict_key, evict_fd = self.open_fds.popitem(last=False)
        rotated_fd = None
        bufs = self.byte_buffers.get(evict_key)
        if bufs is not None and bufs[0]:
            rotated_fd = self._flush_to_fd(evict_key, evict_fd)
        self.byte_buffers.pop(evict_key, None)
        if rotated_fd is None:
            # No rotation happened — original FD is still the active one.
            os.close(evict_fd)
        else:
            # Rotation closed evict_fd already and installed rotated_fd into
            # self.open_fds[evict_key]. Pop+close the new FD to honor the
            # "free a pool slot" contract of _evict_one.
            self.open_fds.pop(evict_key, None)
            os.close(rotated_fd)
        self._close_index_fd(evict_key)

    def _open_fd(self, key: tuple[str, int]) -> int:
        """Return the open FD for `key`'s current shard.

        Opens it (and evicts the LRU pool entry if the pool is full) when
        not already in the pool; otherwise marks it as most-recently-used.
        """
        if key in self.open_fds:
            self.open_fds.move_to_end(key)
            return self.open_fds[key]
        if len(self.open_fds) >= self.max_open_fds:
            self._evict_one()
        fd = os.open(
            self._shard_path(key),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        self.open_fds[key] = fd
        return fd

    def _open_index_fd(self, key: tuple[str, int]) -> int:
        """Return the open FD for `key`'s index.jsonl, opening it if needed.

        The index file does not rotate, so this FD lives for as long as the
        super-shard slot is in the pool. It is closed in concert with the
        shard FD eviction (see `_evict_one`).
        """
        if key in self.open_index_fds:
            return self.open_index_fds[key]
        fd = os.open(
            self._index_path(key),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        self.open_index_fds[key] = fd
        return fd

    def append(
            self,
            key: tuple[str, int],
            sample_id: str,
            line_with_newline: bytes,
    ) -> None:
        """Buffer one raw line + its id for `key`; flush when the byte
        buffer crosses `write_batch_size_bytes`. Lazily creates the per-key
        buffers and marks them as MRU on every append (so eviction follows
        recency-of-write, not just recency-of-flush)."""
        bufs = self.byte_buffers.get(key)
        if bufs is None:
            bufs = (bytearray(), [])
            self.byte_buffers[key] = bufs
        else:
            self.byte_buffers.move_to_end(key)
        byte_buf, id_buf = bufs
        byte_buf += line_with_newline
        id_buf.append(sample_id)
        if len(byte_buf) >= self.write_batch_size_bytes:
            self._flush(key)

    def _flush(self, key: tuple[str, int]) -> None:
        """Flush the byte buffer for `key` to disk via its current shard FD
        (opening / evicting as needed)."""
        bufs = self.byte_buffers.get(key)
        if bufs is None or not bufs[0]:
            return
        fd = self._open_fd(key)
        self._flush_to_fd(key, fd)

    def _append_index_entries(self, key: tuple[str, int], ids: list[str]) -> None:
        """Append `{"id": ..., "shard": ...}` lines for `ids` into `key`'s index.jsonl.

        Called AFTER the matching shard bytes have been written. The shard
        basename is captured at call time, which means each call's entries
        all point at whatever shard `_flush_to_fd` was writing into for the
        chunk that produced this id list.
        """
        if not ids:
            return
        shard_basename = self._shard_path(key).name
        payload = b"".join(
            json.dumps({"id": sid, "shard": shard_basename}).encode("utf-8") + b"\n"
            for sid in ids
        )
        fd = self._open_index_fd(key)
        written = 0
        while written < len(payload):
            written += os.write(fd, payload[written:])

    def _flush_to_fd(self, key: tuple[str, int], fd: int) -> int | None:
        """Write byte_buffers[key] onto fd, rotating shards as needed, and
        emit matching index entries after each chunk.

        The line-boundary discipline guarantees \\n-terminated chunks per
        shard (a JSON object never spans two shards). `fd` must already
        point at the current shard for `key`; on rotation we close fd and
        re-open the new shard via os.open (NOT _open_fd, which would
        re-enter the LRU dance).

        Crash-safety contract: shard bytes are os.written FIRST, then the
        index entries for those bytes. A crash between the two leaves at
        most one id "on disk but not in the index" — the resume path
        re-routes that id, producing a small leak of dead bytes but
        preserving correctness.

        Returns:
            None if no rotation happened (caller still owns `fd`).
            The newly-opened FD if rotation happened (in which case
            `fd` was already closed and the new FD has been installed
            into `self.open_fds[key]`). The eviction caller uses this
            return value to avoid the double-close + FD-aliasing race.
        """
        bufs = self.byte_buffers.get(key)
        if bufs is None or not bufs[0]:
            return None
        byte_buf, id_buf = bufs
        # Snapshot to immutable bytes so we can slice without ever risking
        # an alias to the live bytearray. `byte_buf.clear()` runs at the
        # end and this method is called from a single writer thread, but
        # the cost of one small copy is trivial relative to the os.write
        # that follows, and being explicit avoids future foot-guns if the
        # flush path ever grows callbacks.
        remaining = bytes(byte_buf)
        offset = 0
        id_offset = 0
        cur_fd = fd
        rotated_fd: int | None = None
        while offset < len(remaining):
            room = self.max_shard_size_bytes - self.current_shard_bytes[key]
            if room <= 0:
                cur_fd = self._rotate_shard(key, cur_fd)
                rotated_fd = cur_fd
                room = self.max_shard_size_bytes
            available = len(remaining) - offset
            chunk_len = min(available, room)
            # Bytes must end on a line boundary (otherwise a downstream
            # reader could split a JSON object across two shards).
            if chunk_len < available:
                last_nl = remaining.rfind(b"\n", offset, offset + chunk_len)
                if last_nl == -1:
                    # Next line is longer than the room left in the current
                    # shard. Two cases:
                    #  (a) line fits in a fresh shard -> rotate and retry,
                    #      so the line lands cleanly in the next shard.
                    #  (b) line is genuinely larger than max_shard_size_bytes
                    #      -> write it intact (single oversized shard) and
                    #      warn. This is the only path that can produce a
                    #      shard above max_shard_size_bytes.
                    next_nl = remaining.find(b"\n", offset)
                    line_end_abs = (
                        next_nl + 1 if next_nl != -1 else len(remaining)
                    )
                    line_len = line_end_abs - offset
                    if (
                        line_len <= self.max_shard_size_bytes
                        and self.current_shard_bytes[key] > 0
                    ):
                        cur_fd = self._rotate_shard(key, cur_fd)
                        rotated_fd = cur_fd
                        continue
                    chunk_end_abs = line_end_abs
                    logger.warning(
                        f"Single line of {line_len} bytes exceeds "
                        f"max_shard_size_bytes={self.max_shard_size_bytes}; "
                        f"writing it intact to {self._shard_path(key)}."
                    )
                else:
                    chunk_end_abs = last_nl + 1
            else:
                chunk_end_abs = offset + chunk_len
            chunk_size = chunk_end_abs - offset
            # CRITICAL ORDER: shard bytes first, then index entries. Never
            # the reverse. See module docstring "Crash-safety contract".
            written = 0
            while written < chunk_size:
                written += os.write(cur_fd, remaining[offset + written:chunk_end_abs])
            self.current_shard_bytes[key] += chunk_size
            n_lines_in_chunk = remaining.count(b"\n", offset, chunk_end_abs)
            if n_lines_in_chunk > 0:
                chunk_ids = id_buf[id_offset:id_offset + n_lines_in_chunk]
                self._append_index_entries(key, chunk_ids)
                id_offset += n_lines_in_chunk
            offset = chunk_end_abs
        byte_buf.clear()
        id_buf.clear()
        return rotated_fd

    def _rotate_shard(self, key: tuple[str, int], cur_fd: int) -> int:
        """Close `cur_fd`, advance shard index, open and install the new FD.

        Returns the newly-opened FD. Caller must update its own `cur_fd`
        and (if it tracks one) `rotated_fd` from the return value.
        """
        if self.open_fds.get(key) == cur_fd:
            self.open_fds.pop(key)
        os.close(cur_fd)
        if self.current_shard[key] >= 9999:
            split_name, idx = key
            raise RuntimeError(
                f"Super-shard {split_name}/super_shard_{idx:04d} would "
                f"overflow the 4-digit shard ceiling (shard_9999.jsonl). "
                f"Increase max_shard_size_bytes or reduce "
                f"samples_per_super_shard."
            )
        self.current_shard[key] += 1
        self.current_shard_bytes[key] = 0
        new_fd = os.open(
            self._shard_path(key),
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o644,
        )
        self.open_fds[key] = new_fd
        self.open_fds.move_to_end(key)
        return new_fd

    def close(self) -> None:
        """Drain every live buffer to disk and close every open FD.

        Must be called exactly once per writer thread (in a `try/finally`
        so partial writes are still drained on exception). Each `os.close`
        is wrapped so one failure does not leak the remaining FDs.
        """
        for key in list(self.byte_buffers.keys()):
            bufs = self.byte_buffers[key]
            if bufs[0]:
                self._flush(key)
        for fd in self.open_fds.values():
            try:
                os.close(fd)
            except OSError as e:
                logger.warning(f"_WriterPool.close: os.close({fd}) failed: {e}")
        for fd in self.open_index_fds.values():
            try:
                os.close(fd)
            except OSError as e:
                logger.warning(f"_WriterPool.close: os.close(index {fd}) failed: {e}")
        self.open_fds.clear()
        self.open_index_fds.clear()
        self.byte_buffers.clear()


def _read_index_file(index_path: str) -> list[tuple[str, str]]:
    """Read an index.jsonl file and return (sample_id, shard_filename) pairs.

    Args are strings (not Path) for pickling compatibility with ProcessPoolExecutor.

    Tolerates a partial trailing line (no terminating newline). Such a line
    is the signature of a crash mid-`os.write` of an index entry; the
    matching id is treated as "not in the index" and will be re-routed by
    the resume path.
    """
    entries: list[tuple[str, str]] = []
    with open(index_path, "rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                # Partial trailing line — ignore it. The resume path will
                # treat the corresponding id as not yet written.
                break
            line = raw.strip()
            if not line:
                continue
            entry = json.loads(line)
            entries.append((entry["id"], entry["shard"]))
    return entries


def _find_all_index_files(tasks_dir: Path) -> list[tuple[Path, Path]]:
    """Find all annotation index files across task output directories.

    Returns:
        List of (index_file_path, annotations_dir) tuples.
    """
    results = []
    if not tasks_dir.exists():
        return results

    for task_dir in tasks_dir.iterdir():
        if not task_dir.is_dir():
            continue
        annotations_dir = task_dir / "output" / ANNOTATIONS_SUBDIR
        index_file = annotations_dir / INDEX_FILE
        if index_file.exists():
            results.append((index_file, annotations_dir))

    return sorted(results)


def _read_shards_round_robin_bytes(
        shard_paths: list[str],
        id_to_destination: dict[str, tuple[str, int]],
        destination_to_writer: dict[tuple[str, int], int],
        writer_queues: list[Queue],
        progress_queue: Queue,
        max_open_shards: int,
        shutdown: threading.Event,
        progress_interval: int = 1000,
) -> tuple[int, int]:
    """Round-robin read source shards in BINARY mode and route raw lines.

    Maintains an active pool of up to max_open_shards open files. Each
    iteration reads one line from each open file (round-robin), extracts
    the leading `id` via byte-prefix scan (no json.loads), looks up the
    destination, and forwards (dest, sample_id, raw_line_bytes_with_newline)
    to the owning writer's queue.

    `shutdown` is checked before each `writer_queues.put` so a dying writer
    (which sets the event from the orchestrator's watchdog) cannot leave
    readers blocked indefinitely on a full bounded queue.

    Returns:
        (routed, malformed) — routed = lines forwarded to a writer,
        malformed = lines whose `id` could not be extracted (logged once
        per shard).
    """
    pending = iter(shard_paths)
    open_files: list[tuple[BufferedReader, str]] = []
    for shard_path in pending:
        open_files.append((open(shard_path, "rb"), shard_path))
        if len(open_files) >= max_open_shards:
            break

    routed = 0
    malformed = 0
    unreported = 0
    # Track shards that have already produced a malformed-line warning so
    # we emit at most one per source shard.
    warned_shards: set[str] = set()
    try:
        while open_files:
            if shutdown.is_set():
                break
            exhausted = []
            for i, (fh, shard_path) in enumerate(open_files):
                line = fh.readline()
                if not line:  # EOF
                    exhausted.append(i)
                    continue
                # Detect partial trailing line (no terminating newline).
                if not line.endswith(b"\n"):
                    if line.strip():
                        logger.warning(
                            f"Partial trailing line in {shard_path} "
                            f"({len(line)} bytes); skipping."
                        )
                    exhausted.append(i)
                    continue
                # Skip blank lines (b"\n" alone or whitespace-only).
                if not line.strip():
                    continue
                sample_id = _extract_id_bytes(line)
                if sample_id is None:
                    malformed += 1
                    if shard_path not in warned_shards:
                        warned_shards.add(shard_path)
                        logger.warning(
                            f"Malformed line in {shard_path}: "
                            f"prefix={line[:64]!r}; skipping (further "
                            f"warnings suppressed for this shard)."
                        )
                    continue
                dest = id_to_destination.get(sample_id)
                if dest is None:
                    continue  # not in any split (or skipped via resume)
                writer_id = destination_to_writer[dest]
                # Bounded put with a short timeout so we periodically check
                # the shutdown event. If a writer dies we want readers to
                # unblock within seconds, not hang forever.
                # Increment routed/unreported INSIDE the put-success branch so
                # a shutdown that flips right after the put still credits the
                # line we did deliver to the queue (otherwise routed_total
                # would undercount and look like data loss to operators).
                while not shutdown.is_set():
                    try:
                        writer_queues[writer_id].put(
                            (dest, sample_id, line), timeout=0.5,
                        )
                        routed += 1
                        unreported += 1
                        if unreported >= progress_interval:
                            progress_queue.put(unreported)
                            unreported = 0
                        break
                    except Full:
                        # Queue full; loop and re-check shutdown.
                        continue
                if shutdown.is_set():
                    break
            if shutdown.is_set():
                break
            for i in reversed(exhausted):
                open_files[i][0].close()
                replacement = next(pending, None)
                if replacement is not None:
                    open_files[i] = (open(replacement, "rb"), replacement)
                else:
                    open_files.pop(i)
    finally:
        for fh, _ in open_files:
            fh.close()

    if unreported > 0:
        progress_queue.put(unreported)
    return routed, malformed


def _writer_loop_bytes(
        writer_id: int,
        queue: Queue,
        assigned_keys: list[tuple[str, int]],
        output_base: Path,
        max_shard_size_bytes: int,
        write_batch_size_bytes: int,
        max_open_fds: int,
        shutdown: threading.Event,
        start_shard_idx: dict[tuple[str, int], int] | None = None,
) -> int:
    """Writer thread body: drain (dest, sample_id, raw_line) tuples into a _WriterPool.

    Uses a short timeout on `queue.get` so a `shutdown` event raised by
    a sibling writer's death (or by reader-side failure) can interrupt
    this writer instead of blocking forever on an empty queue.
    """
    pool = _WriterPool(
        assigned_keys=assigned_keys,
        output_base=output_base,
        max_shard_size_bytes=max_shard_size_bytes,
        write_batch_size_bytes=write_batch_size_bytes,
        max_open_fds=max_open_fds,
        start_shard_idx=start_shard_idx,
    )
    written = 0
    try:
        while True:
            if shutdown.is_set():
                break
            try:
                item = queue.get(timeout=0.5)
            except Empty:
                continue
            if item is None:  # sentinel — all readers done
                break
            dest, sample_id, line = item
            pool.append(dest, sample_id, line)
            written += 1
    finally:
        pool.close()
    logger.info(f"Writer {writer_id}: wrote {written} entries")
    return written


def _check_fd_budget(
        config: SplitExistingAnnotationsConfig,
        num_super_shards: int,
        num_source_shards: int,
) -> None:
    """Refuse to start if the configured worst-case FD demand exceeds RLIMIT_NOFILE.

    Both reader and writer counts are capped against the actual workload
    (`num_source_shards` and `num_super_shards` respectively), matching what
    `split_existing_annotations` will end up using. Writers count
    `2 * max_open_output_shards` because each pool slot owns one shard FD
    and one parallel index.jsonl FD.
    """
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    num_writers_actual = min(config.num_writers, num_super_shards)
    num_readers_actual = min(config.num_readers, num_source_shards)
    worst_case = (
        num_readers_actual * config.max_open_shards_per_reader
        + num_writers_actual * 2 * config.max_open_output_shards
        + 1024  # stdio, queue pipes, Python imports
    )
    logger.info(
        f"FD budget: worst-case {worst_case}, soft cap {soft}. "
        f"(readers={num_readers_actual}*{config.max_open_shards_per_reader}, "
        f"writers={num_writers_actual}*2*{config.max_open_output_shards})"
    )
    if worst_case >= soft:
        raise RuntimeError(
            f"Configured worst-case FD count {worst_case} exceeds soft cap "
            f"{soft}. Lower num_readers, max_open_shards_per_reader, "
            f"num_writers, or max_open_output_shards."
        )


def _wipe_partial_super_shard(annotations_dir: Path) -> None:
    """Remove shard_*.jsonl, index.jsonl, *.tmp, and *.backup under annotations_dir.

    Called only when config.allow_wipe_partial is True AND the directory is
    classified as PARTIAL (index.jsonl exists but doesn't cover every
    planned id, or shard files exist without an index). The wipe must
    remove BOTH shard_*.jsonl AND index.jsonl AND .checkpoint files so the
    super-shard truly starts over.
    """
    if not annotations_dir.exists():
        return
    for p in annotations_dir.iterdir():
        if (
            p.name == INDEX_FILE
            or p.name.startswith(SHARD_PREFIX)
            or p.name.endswith(".tmp")
            or p.name.endswith(".backup")
            or p.name.endswith(".checkpoint")
        ):
            p.unlink()


def _reject_renamed_keys(config_path: Path | None) -> None:
    """Read the raw YAML and reject removed/renamed keys with a clear error.

    Pyrallis silently ignores unknown YAML keys, so an old YAML carrying
    `write_batch_size: 5000` would otherwise be a silent no-op while the
    semantics changed under the operator. Catch the rename here.

    Limitation: this only inspects the YAML pointed to by `--config_path`
    in argv. Pyrallis can also be driven by env vars or command-line key
    overrides; in those (uncommon) cases the guard is bypassed. The repo
    convention is to always invoke pyrallis scripts via `--config_path`, so
    we accept this limitation rather than re-doing pyrallis's full config
    discovery here.
    """
    if config_path is None or not config_path.exists():
        return
    with config_path.open("r") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        return
    for old_key, advice in _RENAMED_KEYS.items():
        if old_key in raw:
            raise ValueError(
                f"Config field `{old_key}` is no longer accepted: {advice}"
            )


def _read_split_file(split_file: Path) -> set[str]:
    """Read a split file containing one ID per line."""
    with split_file.open("r") as f:
        return {line.strip() for line in f if line.strip()}


def _truncate_partial_trailing_line(path: Path) -> None:
    """Truncate any partial trailing line (no terminating newline) in `path`.

    Called once per partial super-shard's index.jsonl on resume, BEFORE the
    writer pool opens the file in O_APPEND mode. Without this pre-flight,
    the next `os.write` to the file would land directly after the partial
    bytes, producing a single corrupted line that no longer parses (the
    partial JSON object's tail concatenated with a fresh JSON object).

    The partial id, if any, is NOT recovered — `_read_index_file` already
    skips it on resume, so the corresponding sample is treated as
    "not yet indexed" and re-routed by the orchestrator. The leak is one
    truncated index line per crash, traded for a clean append surface.
    """
    if not path.exists():
        return
    size = path.stat().st_size
    if size == 0:
        return
    with path.open("rb") as f:
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        # Find the offset of the last newline; truncate just past it.
        # In the worst case (no newline anywhere) we truncate to zero —
        # equivalent to "the entire file was a single partial line".
        f.seek(0)
        data = f.read()
    last_nl = data.rfind(b"\n")
    truncate_to = 0 if last_nl == -1 else last_nl + 1
    with path.open("ab") as f:
        f.truncate(truncate_to)


def _max_existing_shard_idx(annotations_dir: Path) -> int:
    """Return the max shard index in `annotations_dir` (or -1 if none).

    Stat-only operation: only filenames are inspected, no shard contents
    are read. This is the cost we pay per partial super-shard on resume.
    """
    max_idx = -1
    if not annotations_dir.exists():
        return max_idx
    for p in annotations_dir.iterdir():
        if not (
            p.name.startswith(SHARD_PREFIX) and p.name.endswith(SHARD_EXTENSION)
        ):
            continue
        try:
            shard_idx = int(p.name[len(SHARD_PREFIX):-len(SHARD_EXTENSION)])
        except ValueError:
            continue
        if shard_idx > max_idx:
            max_idx = shard_idx
    return max_idx


def _classify_super_shards(
        super_shard_keys: list[tuple[str, int]],
        super_shard_id_lists: dict[tuple[str, int], list[str]],
        output_base: Path,
) -> tuple[
    list[tuple[tuple[str, int], Path, set[str], int]],
    list[tuple[tuple[str, int], int]],
]:
    """Classify each planned super-shard as partial / complete (FRESH = neither).

    The index file is the single source of truth for "what's already on
    disk". Reading the small per-super-shard index is cheap (a few KB
    per super-shard versus ~1 GB of shard contents).

    Returns:
        partial: list of (key, annotations_dir, already_written_ids,
            max_existing_shard_idx) for super-shards whose index.jsonl
            exists but does NOT cover every planned id.
        complete_with_count: list of ((split, idx), index_line_count)
            for super-shards whose index.jsonl covers every planned id.
    """
    partial: list[tuple[tuple[str, int], Path, set[str], int]] = []
    complete_with_count: list[tuple[tuple[str, int], int]] = []
    for key in super_shard_keys:
        split_name, idx = key
        annotations_dir = (
            output_base / split_name / f"super_shard_{idx:04d}" / ANNOTATIONS_SUBDIR
        )
        index_path = annotations_dir / INDEX_FILE
        if not index_path.exists():
            # Truly fresh — no index file to read.
            continue
        entries = _read_index_file(str(index_path))
        already = {sid for sid, _ in entries}
        planned = set(super_shard_id_lists[key])
        if planned.issubset(already):
            complete_with_count.append((key, len(entries)))
            continue
        max_idx = _max_existing_shard_idx(annotations_dir)
        partial.append((key, annotations_dir, already, max_idx))
    return partial, complete_with_count


def split_existing_annotations(config: SplitExistingAnnotationsConfig) -> None:
    """Split existing annotations into train/val/test directories."""
    tasks_dir = config.base_output_dir / "tasks"
    output_base = config.base_output_dir / config.new_splits_base_name

    if output_base.exists():
        logger.warning(
            f"Output directory {output_base} already exists. Will skip "
            f"complete super-shards (resume) and route only the missing "
            f"ids for partial super-shards (set allow_wipe_partial=True "
            f"to wipe partials and start them over)."
        )

    # Step 1: Find all index files.
    logger.info("Scanning for annotation index files...")
    index_entries = _find_all_index_files(tasks_dir)
    logger.info(f"Found {len(index_entries)} task directories with index files")

    if not index_entries:
        logger.error("No annotation index files found. Check base_output_dir.")
        return

    # Step 2: Build id -> source shard absolute path.
    logger.info("Building ID index from index files...")
    id_to_shard: dict[str, str] = {}

    if config.num_index_workers == 0:
        for index_file, annotations_dir in tqdm(index_entries, desc="Reading indices"):
            for sample_id, shard_filename in _read_index_file(str(index_file)):
                id_to_shard[sample_id] = str(annotations_dir / shard_filename)
    else:
        with ProcessPoolExecutor(max_workers=config.num_index_workers) as pool:
            futures = {
                pool.submit(_read_index_file, str(index_file)): annotations_dir
                for index_file, annotations_dir in index_entries
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Reading indices"):
                annotations_dir = futures[future]
                for sample_id, shard_filename in future.result():
                    id_to_shard[sample_id] = str(annotations_dir / shard_filename)

    all_annotation_ids = set(id_to_shard.keys())
    logger.info(
        f"Indexed {len(all_annotation_ids)} annotations across "
        f"{len(index_entries)} task directories"
    )

    # Sanity-check: the bytes path requires `id` first in every line. Verify
    # against the first source shard discovered; failure aborts the run.
    _first_index_file, first_annotations_dir = index_entries[0]
    first_shard_paths = sorted(
        p for p in first_annotations_dir.iterdir()
        if p.name.startswith(SHARD_PREFIX) and p.name.endswith(SHARD_EXTENSION)
    )
    if first_shard_paths:
        _sanity_check_id_first(first_shard_paths[0])

    # Step 3: Read split files and assign IDs.
    logger.info("Reading split files...")
    split_assignments: dict[str, list[str]] = {}

    for split_name, split_file in config.split_files.items():
        split_file_ids = _read_split_file(split_file)
        matched = all_annotation_ids & split_file_ids
        if not matched:
            logger.warning(f"Split '{split_name}': no matching IDs found, skipping")
            continue
        logger.info(
            f"Split '{split_name}': {len(matched)}/{len(split_file_ids)} IDs matched "
            f"({len(split_file_ids) - len(matched)} not found in annotations)"
        )
        split_assignments[split_name] = list(matched)

    if not split_assignments:
        logger.error("No splits have matching IDs. Nothing to do.")
        return

    # Step 4: Shuffle within each split.
    # Sort first so the unordered set->list conversion above does not affect
    # determinism. The seed-driven shuffle then defines the assignment.
    rng = random.Random(config.seed)
    for split_name, ids in split_assignments.items():
        ids.sort()
        rng.shuffle(ids)
        logger.info(f"Shuffled {len(ids)} IDs for split '{split_name}'")

    # Step 5: Assign IDs to super-shard chunks.
    logger.info("Planning super-shard assignments...")

    # (split_name, shard_idx) -> list of IDs in shuffled order
    super_shard_id_lists: dict[tuple[str, int], list[str]] = {}
    # sample_id -> (split_name, shard_idx)
    id_to_destination: dict[str, tuple[str, int]] = {}

    for split_name, ids in split_assignments.items():
        n = max(
            1,
            (len(ids) + config.samples_per_super_shard - 1)
            // config.samples_per_super_shard,
        )
        chunk_size = (len(ids) + n - 1) // n
        logger.info(
            f"Split '{split_name}': {len(ids)} samples -> {n} super-shards "
            f"(~{chunk_size} samples each)"
        )
        for i in range(n):
            chunk = ids[i * chunk_size: (i + 1) * chunk_size]
            if not chunk:
                continue
            key = (split_name, i)
            super_shard_id_lists[key] = chunk
            for id_ in chunk:
                id_to_destination[id_] = key

    total_super_shards = len(super_shard_id_lists)
    logger.info(
        f"Planned {total_super_shards} super-shards across "
        f"{len(split_assignments)} splits"
    )

    # Step 5.5: Resume / partial-write detection.
    # The index file is the source of truth — it is built incrementally
    # during round 1, so its contents == "ids durable on disk".
    partial, complete_with_count = _classify_super_shards(
        list(super_shard_id_lists.keys()), super_shard_id_lists, output_base,
    )
    resume_start_shard: dict[tuple[str, int], int] = {}
    resume_already_count = 0
    if partial:
        if config.allow_wipe_partial:
            logger.warning(
                f"Wiping {len(partial)} partial super-shard(s) "
                f"(allow_wipe_partial=True)"
            )
            for _key, annotations_dir, _already, _max_idx in partial:
                _wipe_partial_super_shard(annotations_dir)
        else:
            logger.info(
                f"Resuming from {len(partial)} partial super-shard(s); "
                f"routing only the missing ids into a fresh shard at "
                f"max_existing_shard_idx + 1."
            )
            for key, annotations_dir, already, max_idx in partial:
                # Subtract already-written ids from the route plan.
                for sid in already:
                    id_to_destination.pop(sid, None)
                resume_already_count += len(already)
                # max_idx == -1 means index.jsonl was non-empty but no
                # shard files exist — that's only physically possible if
                # the user manually deleted shard files. Start at 0 in
                # that case (the resulting writes will be appended into
                # shard_0000 which was the original location anyway).
                resume_start_shard[key] = max(max_idx, -1) + 1
                # Pre-flight: drop any partial trailing line in index.jsonl
                # so the writer's O_APPEND writes land on a clean line
                # boundary. Without this, a crash mid-`os.write` of an
                # index entry would corrupt the next entry on resume by
                # concatenating onto the truncated tail.
                _truncate_partial_trailing_line(annotations_dir / INDEX_FILE)
            logger.info(
                f"resume: {resume_already_count} ids already on disk; "
                f"{len(id_to_destination)} ids remaining to route across "
                f"{len(partial)} partial super-shard(s)."
            )

    # Prune complete super-shards from the route plan: their assigned ids
    # are not routed (saves the wasted source reads).
    skipped_total = 0
    for key, existing in complete_with_count:
        split_name, idx = key
        logger.info(
            f"Skipping {split_name}/super_shard_{idx:04d}: already complete "
            f"({existing} entries)"
        )
        for id_ in super_shard_id_lists[key]:
            id_to_destination.pop(id_, None)
        del super_shard_id_lists[key]
        skipped_total += existing

    total_super_shards = len(super_shard_id_lists)

    # Step 6: Build the unique source-shard list (each shard read once).
    # Note: the bytes-path reader looks up id_to_destination directly, so no
    # per-shard needed_id set is required.
    source_shards: set[str] = set()
    for sample_id in id_to_destination:
        source_shards.add(id_to_shard[sample_id])
    source_shards_sorted = sorted(source_shards)
    logger.info(f"Will read {len(source_shards_sorted)} source shard files")

    # Step 6.5: FD budget guard.
    _check_fd_budget(config, total_super_shards, len(source_shards_sorted))

    # Step 7: Assign super-shards to writer threads (round-robin).
    written_total = 0
    routed_total = 0
    if total_super_shards > 0:
        num_writers = min(config.num_writers, total_super_shards)
        all_keys = sorted(super_shard_id_lists.keys())
        writer_assignments: dict[int, list[tuple[str, int]]] = {
            i: [] for i in range(num_writers)
        }
        destination_to_writer: dict[tuple[str, int], int] = {}
        for i, key in enumerate(all_keys):
            wid = i % num_writers
            writer_assignments[wid].append(key)
            destination_to_writer[key] = wid

        logger.info(
            f"Assigned {total_super_shards} super-shards to {num_writers} writer threads"
        )

        # Step 8: Create writer queues and start writer threads.
        # NOTE: maxsize=4096. With bytes payloads of ~32KB, 4096 caps each
        # queue at ~130 MB; total across 16 writers is ~2 GB.
        writer_queues: list[Queue] = [Queue(maxsize=4096) for _ in range(num_writers)]
        writer_results: list[int] = [0] * num_writers
        # Per-writer exception slot. None until the writer raises (or exits
        # cleanly). The orchestrator polls this and sets `shutdown` so
        # readers and sibling writers don't block indefinitely if one
        # writer dies (e.g., disk full, FD bug). After all writers join,
        # the first non-None entry is re-raised on the main thread.
        writer_exceptions: list[BaseException | None] = [None] * num_writers
        shutdown = threading.Event()

        def _writer_target(wid: int) -> None:
            try:
                writer_results[wid] = _writer_loop_bytes(
                    writer_id=wid,
                    queue=writer_queues[wid],
                    assigned_keys=writer_assignments[wid],
                    output_base=output_base,
                    max_shard_size_bytes=config.max_shard_size_bytes,
                    write_batch_size_bytes=config.write_batch_size_bytes,
                    max_open_fds=config.max_open_output_shards,
                    shutdown=shutdown,
                    start_shard_idx=resume_start_shard,
                )
            except BaseException as e:  # noqa: BLE001 — propagate everything
                writer_exceptions[wid] = e
                shutdown.set()
                logger.exception(f"Writer {wid} died: {e!r}")

        writer_threads = []
        for wid in range(num_writers):
            t = threading.Thread(target=_writer_target, args=(wid,), daemon=True)
            t.start()
            writer_threads.append(t)

        # Step 9: Divide source shards across reader threads (round-robin).
        num_readers = min(config.num_readers, len(source_shards_sorted))
        logger.info(
            f"Starting {num_readers} reader threads "
            f"(round-robin across {len(source_shards_sorted)} shards)..."
        )
        shard_items = list(source_shards_sorted)
        # Shuffle shard assignment for extra mixing. Use a seeded RNG so the
        # routing-thread layout is reproducible per `seed`.
        random.Random(config.seed).shuffle(shard_items)

        reader_shard_groups: list[list[str]] = [[] for _ in range(num_readers)]
        for i, item in enumerate(shard_items):
            reader_shard_groups[i % num_readers].append(item)

        total_to_route = len(id_to_destination)
        progress_queue: Queue = Queue()
        malformed_total = 0

        with ThreadPoolExecutor(max_workers=num_readers) as reader_pool:
            futures = [
                reader_pool.submit(
                    _read_shards_round_robin_bytes,
                    group,
                    id_to_destination,
                    destination_to_writer,
                    writer_queues,
                    progress_queue,
                    config.max_open_shards_per_reader,
                    shutdown,
                )
                for group in reader_shard_groups
            ]

            done_count = 0
            with tqdm(total=total_to_route, desc="Routing entries", unit="entry") as pbar:
                while done_count < len(futures):
                    newly_done = [
                        f for f in futures
                        if f.done() and not getattr(f, "_counted", False)
                    ]
                    for f in newly_done:
                        f._counted = True  # type: ignore[attr-defined]
                        done_count += 1

                    # Watchdog: if any writer thread died, surface the
                    # error after the readers unblock and join.
                    for wid, t in enumerate(writer_threads):
                        if not t.is_alive() and writer_exceptions[wid] is not None:
                            shutdown.set()

                    while not progress_queue.empty():
                        try:
                            delta = progress_queue.get_nowait()
                            pbar.update(delta)
                        except Empty:
                            break

                    if done_count < len(futures):
                        time.sleep(0.1)

                while not progress_queue.empty():
                    try:
                        delta = progress_queue.get_nowait()
                        pbar.update(delta)
                    except Empty:
                        break

            for f in futures:
                routed, malformed = f.result()
                routed_total += routed
                malformed_total += malformed

        logger.info(
            f"Readers done: routed {routed_total} entries to writers "
            f"({malformed_total} malformed lines skipped)"
        )

        # Step 10: Signal writers to flush and wait.
        # Sentinel delivery must be shutdown-aware: a writer that died with a
        # near-full bounded queue would deadlock an unbounded `q.put(None)`
        # because no consumer is left to drain it. Retry with a short timeout
        # and skip writers that have already died (their queue items are lost
        # but the orchestrator re-raises their exception below).
        for wid, q in enumerate(writer_queues):
            while writer_threads[wid].is_alive():
                try:
                    q.put(None, timeout=0.5)
                    break
                except Full:
                    # Writer is alive but slow — keep retrying.
                    continue
        for t in writer_threads:
            t.join()

        # Surface any writer-thread exception now that everyone has joined.
        # Without this the orchestrator would silently report "wrote N
        # entries" while the disk state was inconsistent.
        for wid, exc in enumerate(writer_exceptions):
            if exc is not None:
                raise RuntimeError(
                    f"Writer {wid} died with {type(exc).__name__}: {exc}"
                ) from exc

        written_total = sum(writer_results)
    else:
        logger.info("No super-shards to route; all are already complete.")

    # Final summary.
    logger.info("=" * 60)
    logger.info("SPLIT COMPLETE")
    logger.info(f"Routed (round 1):           {routed_total}")
    logger.info(f"Written by writers:         {written_total}")
    logger.info(f"Skipped (already complete): {skipped_total}")
    logger.info(f"Resumed (already on disk):  {resume_already_count}")
    for split_name, ids in split_assignments.items():
        logger.info(f"  {split_name}: {len(ids)} annotations")
    logger.info(f"Output: {output_base}")
    logger.info("=" * 60)


def _find_config_path_from_argv() -> Path | None:
    """Mirror pyrallis's --config_path / -c lookup so we can pre-validate."""
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg in ("--config_path", "-c") and i + 1 < len(argv):
            return Path(argv[i + 1])
        if arg.startswith("--config_path="):
            return Path(arg.split("=", 1)[1])
        if arg.startswith("-c="):
            return Path(arg.split("=", 1)[1])
    return None


@pyrallis.wrap()
def main(config: SplitExistingAnnotationsConfig):
    # Pre-validate the raw YAML for renamed/removed keys BEFORE we trust
    # the parsed config (pyrallis silently ignores unknown YAML keys).
    _reject_renamed_keys(_find_config_path_from_argv())

    logger.info("Starting annotation split")
    logger.info(f"Base output dir: {config.base_output_dir}")
    logger.info(f"New splits base name: {config.new_splits_base_name}")
    logger.info(f"Splits: {list(config.split_files.keys())}")
    logger.info(f"Samples per super-shard: {config.samples_per_super_shard}")
    logger.info(f"Reader threads: {config.num_readers}")
    logger.info(f"Max open shards per reader: {config.max_open_shards_per_reader}")
    logger.info(f"Writer threads: {config.num_writers}")
    logger.info(f"Max open output shards (per writer): {config.max_open_output_shards}")
    logger.info(f"Write batch size (bytes): {config.write_batch_size_bytes}")
    logger.info(f"Max shard size (bytes): {config.max_shard_size_bytes}")
    logger.info(f"Index workers (source-side): {config.num_index_workers}")
    logger.info(f"Allow wipe partial: {config.allow_wipe_partial}")
    logger.info(f"Seed: {config.seed}")

    split_existing_annotations(config)


if __name__ == "__main__":
    main()
