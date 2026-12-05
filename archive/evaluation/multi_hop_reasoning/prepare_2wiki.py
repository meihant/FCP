#!/usr/bin/env python3
"""Convert official 2Wiki/MuSiQue archives to the HotpotQA oracle SFT schema."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile


class InvalidEvidence(ValueError):
    pass


def json_array(stream):
    """Iterate an official JSON array without loading the training split in RAM."""
    decoder = json.JSONDecoder()
    buffer = stream.read(1 << 20).lstrip()
    if not buffer.startswith("["):
        raise ValueError("expected JSON array")
    buffer = buffer[1:]
    while True:
        buffer = buffer.lstrip()
        if buffer.startswith(","):
            buffer = buffer[1:].lstrip()
        if buffer.startswith("]"):
            return
        try:
            row, end = decoder.raw_decode(buffer)
        except json.JSONDecodeError:
            more = stream.read(1 << 20)
            if not more:
                raise ValueError("incomplete JSON array")
            buffer += more
            continue
        yield row
        buffer = buffer[end:]


def convert(example, dataset, split, aliases):
    """Convert. Inputs: example, dataset, split, aliases."""
    target = str(example["answer"]).strip()
    if dataset == "2wikimultihopqa":
        example_id = example["_id"]
        contexts = dict(example["context"])
        support = dict.fromkeys((title, int(idx)) for title, idx in example["supporting_facts"])
        invalid = [(title, idx) for title, idx in support
                   if title not in contexts or not 0 <= idx < len(contexts[title])]
        if invalid:
            raise InvalidEvidence(f"unresolvable supporting facts: {invalid}")
        parts = [contexts[title][idx].strip() for title, idx in support]
        titles = list(dict.fromkeys(title for title, _ in support))
        answer_aliases = aliases.get(example.get("answer_id"), [])
        source = "2wiki_official_supporting_sentences"
        evidence_ids = list(support)
        question_type = example["type"]
    else:
        if example["answerable"] is not True:
            raise ValueError("MuSiQue-Ans contains an unanswerable row")
        example_id = example["id"]
        support = [p for p in example["paragraphs"] if p["is_supporting"]]
        parts = [p["paragraph_text"].strip() for p in support]
        titles = [p["title"] for p in support]
        evidence_ids = [p["idx"] for p in support]
        expected = {q["paragraph_support_idx"] for q in example["question_decomposition"]}
        if expected != set(evidence_ids):
            raise ValueError(f"incomplete support for {example_id}")
        answer_aliases = example["answer_aliases"]
        source = "musique_ans_v1.0_official_supporting_paragraphs"
        question_type = example_id.split("__")[0]
    query = example["question"].strip()
    if not target or not query or not parts or not all(parts):
        raise ValueError(f"empty target/question/evidence for {example_id}")
    return {
        "id": example_id, "dataset": dataset, "split": split, "query": query,
        "answers": list(dict.fromkeys([target] + [a.strip() for a in answer_aliases if a.strip()])),
        "target": target, "context": "\n\n".join(parts),
        "context_title": " + ".join(titles), "oracle_source": source,
        "evidence_ids": evidence_ids, "question_type": question_type,
    }


def sha256(path):
    """Return the SHA-256 fingerprint of the supplied file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    data_dir = args.root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for dataset, archive_name in [("2wikimultihopqa", "2wiki.zip")]:
        archive = args.root / "raw" / archive_name
        archive_hash = sha256(archive)
        split_ids = {}
        with zipfile.ZipFile(archive) as zipped:
            aliases = {}
            if dataset == "2wikimultihopqa":
                with zipped.open("id_aliases.json") as stream:
                    for line in stream:
                        item = json.loads(line)
                        aliases[item["Q_id"]] = item["aliases"] + item["demonyms"]
            for split, source_split in [("train", "train"), ("validation", "dev")]:
                member = (f"{source_split}.json" if dataset == "2wikimultihopqa" else
                          f"data/musique_ans_v1.0_{source_split}.jsonl")
                destination = data_dir / f"{dataset}_{split}.jsonl"
                if destination.exists():
                    raise FileExistsError(destination)
                ids, types = set(), Counter()
                rejected = []
                words = evidence_count = 0
                temporary = destination.with_suffix(".jsonl.partial")
                with zipped.open(member) as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream, temporary.open("w") as out:
                    examples = json_array(stream) if dataset == "2wikimultihopqa" else map(json.loads, stream)
                    for example in examples:
                        try:
                            row = convert(example, dataset, split, aliases)
                        except InvalidEvidence as error:
                            rejected.append({"id": example["_id"], "reason": str(error)})
                            continue
                        if row["id"] in ids:
                            raise ValueError(f"duplicate id: {row['id']}")
                        ids.add(row["id"])
                        types[row["question_type"]] += 1
                        words += len(row["context"].split())
                        evidence_count += len(row["evidence_ids"])
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if not ids:
                    raise ValueError(f"empty split: {dataset}/{split}")
                split_ids[split] = ids
                if split == "validation" and ids & split_ids["train"]:
                    raise ValueError(f"train/dev ID overlap: {dataset}")
                temporary.replace(destination)
                destination.with_suffix(".rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
                stats = {"dataset": dataset, "split": split, "examples": len(ids),
                         "source_examples": len(ids) + len(rejected), "rejected_invalid_evidence": len(rejected),
                         "question_types": dict(types), "mean_context_words": words / len(ids),
                         "mean_evidence_units": evidence_count / len(ids),
                         "archive_sha256": archive_hash, "archive_member": member,
                         "data_sha256": sha256(destination), "oracle_source": row["oracle_source"],
                         "sampling": "none; all resolvable official examples", "train_validation_id_overlap": 0 if split == "validation" else None,
                         "prompt": "Context:{context}\nQuestion:{query}\nAnswer:"}
                destination.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
                print(json.dumps(stats), flush=True)
    (data_dir / "READY").write_text("2WikiMultiHopQA validated; full train/dev, disjoint IDs.\n")


if __name__ == "__main__":
    main()
