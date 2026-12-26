r"""Build a global BM25 index from the SQLite file used for FActScore verification.

Standalone usage
    python eval/build_factscore_index.py --db /path/to/enwiki-20230401.db \
        --out "$FCP_WORK_DIR/wiki/factscore" --threads 8

Use --wiki "$FCP_WORK_DIR/wiki/factscore/index" in eval/generation.py.
The source database is read-only. Allow room for temporary JSONL plus Lucene.
"""
import argparse
import fcntl
import hashlib
import json
import os
import sqlite3
import subprocess
from contextlib import closing, ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

# https://github.com/shmsw25/FActScore/blob/main/factscore/retrieval.py
SEPARATOR = "####SPECIAL####SEPARATOR####"


def export_passages(db, folder, shard_size=100_000):
    """Preserve documents.text passage boundaries and skip empty fragments."""
    folder.mkdir()
    articles = passages = skipped = 0
    uri = db.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn, ExitStack() as files:
        for title, text in conn.execute("SELECT title, text FROM documents"):
            articles += 1
            if not isinstance(title, str) or not isinstance(text, str):
                raise ValueError(f"Invalid FActScore article at row {articles}")
            for offset, part in enumerate(text.split(SEPARATOR)):
                # Match FActScore's BM25 preprocessing. Keep titles as metadata.
                contents = part.replace("<s>", "").replace("</s>", "").strip()
                if not contents:
                    skipped += 1
                    continue
                if passages % shard_size == 0:
                    if passages:
                        files.close()
                    path = folder / f"part-{passages // shard_size:06d}.jsonl"
                    stream = files.enter_context(path.open("x", encoding="utf-8"))
                row = dict(id=f"{articles}-{offset}", title=title, contents=contents)
                if not passages:
                    first_id = row["id"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                passages += 1
            if articles % 100_000 == 0:
                print(f"Exported {articles:,} articles, {passages:,} passages", flush=True)
    if not passages:
        raise ValueError("No nonempty passages found in documents.text")
    return dict(first_id=first_id, articles=articles, passages=passages, skipped_empty=skipped)


def verify_index(index, stats):
    """Catch silent indexing failures before publishing the index."""
    try:
        from pyserini.index.lucene import LuceneIndexReader as IndexReader
    except ImportError:  # Pyserini 0.25 and earlier
        from pyserini.index.lucene import IndexReader

    reader = IndexReader(str(index))
    try:
        n = reader.reader.numDocs()
        if n != stats["passages"]:
            raise RuntimeError(f"Expected {stats['passages']} passages, indexed {n}")
        raw = reader.doc_raw(stats["first_id"])
        if not raw or not json.loads(raw).get("contents"):
            raise RuntimeError("Index lacks stored JSON with contents")
    finally:
        reader.reader.close()


def build(db, out, threads, *, expected_sha256=None):
    if out.exists():
        raise FileExistsError(f"Choose a new --out directory. Already exists: {out}")
    db = db.resolve(strict=True)
    before = db.stat()
    digest = hashlib.sha256()
    with db.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    if expected_sha256 and digest.hexdigest() != expected_sha256:
        raise ValueError(f'Unexpected Wikipedia database checksum for {db}. Check the April 2023 snapshot.')
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".factscore-") as tmp:
        root = Path(tmp)
        shards = root / "passages"
        result = root / "collection"
        result.mkdir()
        index = result / "index"
        stats = export_passages(db, shards)
        if db.stat().st_mtime_ns != before.st_mtime_ns or db.stat().st_size != before.st_size:
            raise RuntimeError("Source changed during export. Use a static SQLite snapshot.")
        print(f"Indexing {stats['passages']:,} passages from {stats['articles']:,} articles", flush=True)
        subprocess.run([
            "java", "-cp", str(anserini_jar()), "io.anserini.index.IndexCollection",
            "-collection", "JsonCollection", "-input", str(shards),
            "-index", str(index), "-generator", "DefaultLuceneDocumentGenerator",
            "-threads", str(threads), "-storeRaw",
        ], check=True)
        verify_index(index, stats)
        manifest = dict(source=str(db), sha256=digest.hexdigest(), **stats)
        (result / "source.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        result.rename(out)
    print(f"Ready: --wiki {out / 'index'}")


def anserini_jar():
    """Find the same Anserini JAR for indexing and search."""
    import pyserini
    root = Path(os.getenv('ANSERINI_CLASSPATH') or Path(pyserini.__file__).parent / 'resources/jars')
    return max(root.glob('anserini-*-fatjar.jar'), key=os.path.getctime)


def configure_java():
    """Use the packaged JVM for indexing and search, or keep an existing system JDK."""
    try:
        from jdk4py import JAVA_HOME
    except ImportError:
        return  # Use the system JDK.
    # BM25 needs only the standard JVM. Start it before Pyserini requests
    # the optional vector module, which the compact jdk4py runtime omits.
    import jnius_config
    if not jnius_config.vm_running:
        os.environ["JAVA_HOME"] = str(JAVA_HOME)
        for key, suffix in (("PATH", "bin"), ("LD_LIBRARY_PATH", "lib/server")):
            old = os.getenv(key)
            os.environ[key] = str(Path(JAVA_HOME) / suffix) + (os.pathsep + old if old else "")
        jnius_config.add_classpath(str(anserini_jar()))
        import jnius  # noqa: F401


def prepare_default_index(root):
    """Build the shared April 2023 index once, even for concurrent dataset workers."""
    root.mkdir(parents=True, exist_ok=True)
    collection = root / 'factscore'
    db = root / 'enwiki-20230401.db'
    with (root / '.factscore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (collection / 'index').is_dir():
            return
        if collection.exists():
            raise FileExistsError(f'Incomplete Wikipedia collection at {collection}')
        if not db.is_file():
            import gdown
            print(f'Downloading the April 2023 Wikipedia database to {db}', flush=True)
            if not gdown.download(id='1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I', output=str(db), resume=True):
                raise RuntimeError(f'Could not download {db}. Supply the database or an existing --wiki index.')
        configure_java()
        threads = max(1, int(os.getenv('SLURM_CPUS_PER_TASK', '4')))
        build(db, collection, threads,
              expected_sha256='31cf7b6b4465459844bb00f3a6ac75560fc7d1525112205a21859323dc5d33d7')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", required=True, type=Path, help="Static FActScore SQLite file")
    parser.add_argument("--out", required=True, type=Path, help="New collection directory")
    parser.add_argument("--threads", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", "4")))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.db.is_file():
        parser.error(f"Missing database: {args.db}")
    configure_java()
    build(args.db, args.out.absolute(), args.threads)


if __name__ == "__main__":
    main()
