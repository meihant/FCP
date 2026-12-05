#!/usr/bin/env python3
"""Anonymize one or more JSONL shards with Flair OntoNotes NER."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import Counter
from pathlib import Path

from kllm_anonymization import ANONYMIZED_TYPES, EntitySpan, anonymize_text


DEFAULT_NER_MODEL = "flair/ner-english-ontonotes-large"


def open_text(path: Path, mode: str):
    """Open plain or compressed UTF-8 text in the requested mode."""
    if path.name.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def list_shards(path: Path) -> list[Path]:
    """List input JSONL shards in deterministic order."""
    if path.is_file():
        return [path]
    files = sorted(p for p in path.iterdir() if p.is_file() and p.name.endswith((".jsonl", ".jsonl.gz")))
    if not files:
        raise FileNotFoundError(f"No JSONL shards found under {path}")
    return files


def load_tagger(model_name: str):
    """Load the configured Flair named-entity recognition model."""
    try:
        from flair.models import SequenceTagger
    except ImportError as exc:
        raise SystemExit(f"Flair import failed: {exc!r}") from exc
    return SequenceTagger.load(model_name)


def flair_spans(sentence, document_offset: int = 0) -> list[EntitySpan]:
    """Convert Flair predictions into source-aligned entity spans."""
    result = []
    for label_span in sentence.get_spans("ner"):
        result.append(
            EntitySpan(
                start=document_offset + label_span.start_position,
                end=document_offset + label_span.end_position,
                label=label_span.get_label("ner").value,
                text=label_span.text,
                score=float(label_span.get_label("ner").score),
            )
        )
    return result


def process_batch(
    tagger,
    texts: list[str],
    mini_batch_size: int,
    use_amp: bool,
    sentence_batching: bool,
) -> tuple[list[tuple[str, list[dict]]], int]:
    """Predict entity spans and anonymize a batch of source records."""
    from flair.data import Sentence
    from flair.splitter import SegtokSentenceSplitter
    from flair.tokenization import SpaceTokenizer
    import torch

    fallback_documents = 0
    if sentence_batching:
        splitter = SegtokSentenceSplitter()
        inference_items = []
        for document_index, text in enumerate(texts):
            for sentence in splitter.split(text):
                inference_items.append((document_index, sentence.start_position, sentence))
    else:
        inference_items = []
        for document_index, text in enumerate(texts):
            try:
                sentence = Sentence(text, use_tokenizer=True)
            except ValueError:
                # Segtok occasionally emits a normalized token that cannot be
                # located in text containing unusual Unicode controls. Keep the
                # original text and offsets, and fall back only for that document
                # to exact whitespace tokenization rather than dropping a sample
                # or aborting a many-hour shard.
                sentence = Sentence(text, use_tokenizer=SpaceTokenizer())
                fallback_documents += 1
            inference_items.append((document_index, 0, sentence))

    # Transformer batches are padded to their longest sequence. Sorting a large
    # cross-document sentence buffer minimizes padding without changing output.
    inference_items.sort(key=lambda item: len(item[2]))
    sorted_sentences = [item[2] for item in inference_items]
    amp_enabled = use_amp and torch.cuda.is_available()
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.float16, enabled=amp_enabled
    ):
        tagger.predict(sorted_sentences, mini_batch_size=mini_batch_size, verbose=False)

    spans_by_document: list[list[EntitySpan]] = [[] for _ in texts]
    for (document_index, document_offset, sentence) in inference_items:
        spans_by_document[document_index].extend(flair_spans(sentence, document_offset))
    return (
        [anonymize_text(text, spans) for text, spans in zip(texts, spans_by_document)],
        fallback_documents,
    )


def output_name(
    source: Path,
    start_document: int,
    max_documents: int,
    sample_modulus: int,
    sample_remainder: int,
) -> str:
    """Construct an output filename reflecting shard selection."""
    name = source.name if source.name.endswith(".gz") else source.name + ".gz"
    stem = name[:-9] if name.endswith(".jsonl.gz") else name
    suffixes = []
    if sample_modulus > 1:
        suffixes.append(f"sample-mod{sample_modulus}-rem{sample_remainder}")
    if start_document or max_documents:
        limit = "all" if not max_documents else str(max_documents)
        suffixes.append(f"part-{start_document:09d}-{limit}")
    return f"{stem}.{'.'.join(suffixes)}.jsonl.gz" if suffixes else name


def process_shard(args, source: Path, output_dir: Path, tagger) -> dict:
    """Stream, select, anonymize, and audit a source shard."""
    destination = output_dir / output_name(
        source,
        args.start_document,
        args.max_documents,
        args.sample_modulus,
        args.sample_remainder,
    )
    stats_path = output_dir / f"{destination.name}.stats.json"
    if destination.exists() and stats_path.exists() and not args.overwrite:
        print(f"[SKIP] completed: {destination}", flush=True)
        return json.loads(stats_path.read_text(encoding="utf-8"))

    temp_path = output_dir / f".{destination.name}.tmp.{os.getpid()}"
    started = time.time()
    counters = Counter()
    type_counts = Counter()
    audit_rows: list[dict] = []

    def flush(batch_objects, batch_texts, writer):
        """Anonymize the buffered records and update output statistics."""
        if not batch_objects:
            return
        processed, fallback_documents = process_batch(
            tagger,
            batch_texts,
            args.mini_batch_size,
            args.amp,
            args.sentence_batching,
        )
        counters["fallback_tokenizer_documents"] += fallback_documents
        for obj, original, (anonymized, audit) in zip(batch_objects, batch_texts, processed):
            out = dict(obj)
            out[args.text_field] = anonymized
            out.pop(args.facts_field, None)
            out["kllm_num_entities"] = len(audit)
            writer.write(json.dumps(out, ensure_ascii=False) + "\n")
            counters["written"] += 1
            counters["entity_mentions"] += len(audit)
            counters["documents_with_entities"] += bool(audit)
            type_counts.update(item["label"] for item in audit)
            if len(audit_rows) < args.audit_samples and audit:
                audit_rows.append({"original": original, "anonymized": anonymized, "entities": audit})
        batch_objects.clear()
        batch_texts.clear()

    batch_objects: list[dict] = []
    batch_texts: list[str] = []
    try:
        with open_text(source, "rt") as reader, gzip.open(temp_path, "wt", encoding="utf-8") as writer:
            valid_document_index = 0
            for line in reader:
                if args.max_documents and counters["written"] + len(batch_objects) >= args.max_documents:
                    break
                counters["raw_lines"] += 1
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    counters["invalid_json"] += 1
                    continue
                text = str(obj.get(args.text_field, "")).strip()
                if not text:
                    counters["empty_text"] += 1
                    continue
                if valid_document_index < args.start_document:
                    valid_document_index += 1
                    counters["skipped_documents"] += 1
                    continue
                if valid_document_index % args.sample_modulus != args.sample_remainder:
                    valid_document_index += 1
                    counters["sampling_skipped"] += 1
                    continue
                valid_document_index += 1
                batch_objects.append(obj)
                batch_texts.append(text)
                if len(batch_objects) >= args.batch_size:
                    flush(batch_objects, batch_texts, writer)
                    if counters["written"] % args.log_every < args.batch_size:
                        print(f"[{source.name}] written={counters['written']:,}", flush=True)
            flush(batch_objects, batch_texts, writer)
        os.replace(temp_path, destination)
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise

    stats = {
        "schema_version": 1,
        "source": str(source),
        "output": str(destination),
        "ner_model": args.ner_model,
        "start_document": args.start_document,
        "max_documents": args.max_documents,
        "sample_modulus": args.sample_modulus,
        "sample_remainder": args.sample_remainder,
        "batch_size": args.batch_size,
        "mini_batch_size": args.mini_batch_size,
        "amp": args.amp,
        "sentence_batching": args.sentence_batching,
        "anonymized_types": sorted(ANONYMIZED_TYPES),
        "counts": dict(counters),
        "entity_type_counts": dict(sorted(type_counts.items())),
        "elapsed_seconds": time.time() - started,
    }
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if audit_rows:
        audit_dir = output_dir / "_audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        audit_path = audit_dir / f"{destination.name}.audit.jsonl"
        audit_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit_rows), encoding="utf-8")
    return stats


def parse_args():
    """Parse explicit data, model, and training options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--ner-model", default=DEFAULT_NER_MODEL)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--facts-field", default="facts")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mini-batch-size", type=int, default=32)
    parser.add_argument("--audit-samples", type=int, default=20)
    parser.add_argument("--start-document", type=int, default=0)
    parser.add_argument("--max-documents", type=int, default=0)
    parser.add_argument("--sample-modulus", type=int, default=1)
    parser.add_argument("--sample-remainder", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--sentence-batching", action=argparse.BooleanOptionalAction, default=False
    )
    return parser.parse_args()


def main():
    """Run prepare kllm anonymized corpus using explicit command-line inputs."""
    args = parse_args()
    if args.sample_modulus < 1:
        raise SystemExit("sample-modulus must be >= 1")
    if not 0 <= args.sample_remainder < args.sample_modulus:
        raise SystemExit("sample-remainder must be in [0, sample-modulus)")
    shards = list_shards(Path(args.input))
    if args.shard_index is not None:
        if not 0 <= args.shard_index < len(shards):
            raise SystemExit(f"shard-index {args.shard_index} outside [0, {len(shards)})")
        shards = [shards[args.shard_index]]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading NER model: {args.ner_model}", flush=True)
    tagger = load_tagger(args.ner_model)
    for shard in shards:
        stats = process_shard(args, shard, output_dir, tagger)
        print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
