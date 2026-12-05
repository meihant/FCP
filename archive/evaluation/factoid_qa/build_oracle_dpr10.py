#!/usr/bin/env python3
"""Build answerable zero-shot QA data with one oracle block plus nine DPR passages."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset
from pyserini.search.faiss import DprQueryEncoder, FaissSearcher
from pyserini.search.lucene import LuceneSearcher

from archive.evaluation.factoid_qa.common import passage_has_answer, write_jsonl
from archive.evaluation.factoid_qa.prepare_retrieval import attach_gold_evidence_text, decode_hit, outputs


def norm_title(value):
    """Norm title. Inputs: value."""
    return re.sub(r"\W+", " ", str(value).casefold()).strip()


def stable_oracle_position(dataset, example_id):
    """Stable oracle position. Inputs: dataset, example_id."""
    digest = hashlib.sha256(f"oracle-dpr10-v1:{dataset}:{example_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 10


def answer_window(text, answers, radius_words=80):
    """Select a passage-sized answer-bearing window from an official evidence page."""
    text = " ".join(str(text).split())
    lowered = text.casefold()
    matches = []
    for answer in answers:
        pos = lowered.find(str(answer).casefold())
        if pos >= 0:
            matches.append((pos, len(str(answer))))
    if not matches:
        return text
    pos, answer_len = min(matches)
    before = text[:pos].split()
    answer_and_after = text[pos:pos + answer_len] + text[pos + answer_len:]
    after = answer_and_after.split()
    return " ".join(before[-radius_words:] + after[:radius_words + 1])


def kilt_examples(dataset, split="validation", limit=None, kilt_index=None):
    """Kilt examples. Inputs: dataset, split, limit, kilt_index."""
    config = "nq" if dataset == "nq" else "hotpotqa"
    ds = load_dataset("facebook/kilt_tasks", config, split=split)
    kilt_searcher = (LuceneSearcher(kilt_index) if kilt_index else
                     LuceneSearcher.from_prebuilt_index("wikipedia-kilt-doc"))
    emitted = 0
    for idx, ex in enumerate(ds):
        answers, evidence_sets = outputs(ex, dataset)
        if not answers or not evidence_sets:
            continue
        resolved = attach_gold_evidence_text(evidence_sets, kilt_searcher)
        chosen = next((es for es in resolved if es and all(x.get("evidence_text") for x in es)), None)
        if chosen is None:
            continue
        parts, titles, wiki_ids = [], [], []
        for item in chosen:
            wid = str(item["wikipedia_id"])
            doc = kilt_searcher.doc(wid)
            raw = json.loads(doc.raw()) if doc is not None else {}
            contents = str(raw.get("contents", ""))
            title = contents.splitlines()[0] if contents else str(raw.get("title", ""))
            parts.append(str(item["evidence_text"]))
            titles.append(title)
            wiki_ids.append(wid)
        yield {
            "id": str(ex.get("id", idx)), "dataset": dataset,
            "query": str(ex["input"]).strip(), "answers": answers,
            "oracle": {"title": " + ".join(titles), "text": "\n\n".join(parts),
                       "wikipedia_ids": wiki_ids, "source": "kilt_provenance"},
        }
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def trivia_examples(split="validation", limit=None):
    """Trivia examples. Inputs: split, limit."""
    ds = load_dataset("mandarjoshi/trivia_qa", "rc.wikipedia", split=split)
    emitted = 0
    for idx, ex in enumerate(ds):
        answer = ex["answer"]
        answers = [str(answer.get("value", ""))] + [str(x) for x in answer.get("aliases", [])]
        answers = sorted({x for x in answers if x})
        pages = ex.get("entity_pages") or {}
        titles = pages.get("title", []) if isinstance(pages, dict) else []
        contexts = pages.get("wiki_context", []) if isinstance(pages, dict) else []
        candidates = list(zip(titles, contexts))
        chosen = next(((t, c) for t, c in candidates
                       if any(passage_has_answer(c, a) for a in answers)), None)
        if chosen is None:
            continue
        title, full_context = chosen
        oracle_text = answer_window(full_context, answers)
        yield {
            "id": str(ex.get("question_id", idx)), "dataset": "triviaqa",
            "query": str(ex["question"]).strip(), "answers": answers,
            "oracle": {"title": str(title), "text": oracle_text,
                       "wikipedia_ids": [], "source": "triviaqa_rc_wikipedia_answer_window"},
        }
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def squad_examples(split="validation", limit=None):
    """Squad examples. Inputs: split, limit."""
    ds = load_dataset("rajpurkar/squad", split=split)
    emitted = 0
    for idx, ex in enumerate(ds):
        answers = sorted({str(x) for x in ex["answers"]["text"] if x})
        if not answers:
            continue
        yield {
            "id": str(ex.get("id", idx)), "dataset": "squad_open",
            "query": str(ex["question"]).strip(), "answers": answers,
            "oracle": {"title": str(ex.get("title", "")), "text": str(ex["context"]),
                       "wikipedia_ids": [], "source": "squad_gold_paragraph"},
        }
        emitted += 1
        if limit is not None and emitted >= limit:
            return


def source_examples(dataset, split="validation", limit=None, kilt_index=None):
    """Source examples. Inputs: dataset, split, limit, kilt_index."""
    if dataset in {"nq", "hotpotqa"}:
        return kilt_examples(dataset, split, limit, kilt_index)
    if dataset == "triviaqa":
        return trivia_examples(split, limit)
    return squad_examples(split, limit)


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["nq", "triviaqa", "hotpotqa", "squad_open"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--index", default="wikipedia-dpr-100w.dpr-multi")
    ap.add_argument("--encoder", default="facebook/dpr-question_encoder-multiset-base")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--dpr-count", type=int, default=9)
    ap.add_argument(
        "--oracle-first", action="store_true",
        help="Put the oracle passage before the DPR passages instead of at a stable random position.",
    )
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    examples = list(source_examples(args.dataset, "validation", args.limit))
    encoder = DprQueryEncoder(args.encoder, device="cuda")
    searcher = FaissSearcher.from_prebuilt_index(args.index, encoder)
    rows = []
    skipped_insufficient_dpr = []
    skipped_oracle_answer_missing = []
    for start in range(0, len(examples), args.batch_size):
        batch = examples[start:start + args.batch_size]
        qids = [str(i) for i in range(len(batch))]
        hits = searcher.batch_search([x["query"] for x in batch], qids, k=40, threads=args.threads)
        for qid, ex in zip(qids, batch):
            oracle = ex["oracle"]
            oracle_ids = set(oracle["wikipedia_ids"])
            oracle_titles = {norm_title(x) for x in str(oracle["title"]).split(" + ") if x}
            distractors, seen = [], set()
            for hit in hits[qid]:
                p = decode_hit(searcher, hit)
                key = (str(p["wikipedia_id"]), norm_title(p["title"]), " ".join(p["text"].split()))
                if key in seen:
                    continue
                seen.add(key)
                if str(p["wikipedia_id"]) in oracle_ids or norm_title(p["title"]) in oracle_titles:
                    continue
                distractors.append(dict(p, evidence_role="dpr"))
                if len(distractors) == args.dpr_count:
                    break
            if len(distractors) != args.dpr_count:
                skipped_insufficient_dpr.append(
                    {"id": ex["id"], "available_dpr": len(distractors)}
                )
                continue
            oracle_block = {"docid": f"oracle:{ex['id']}", "title": oracle["title"],
                            "text": oracle["text"], "evidence_role": "oracle",
                            "oracle_source": oracle["source"],
                            "wikipedia_ids": oracle["wikipedia_ids"]}
            position = 0 if args.oracle_first else stable_oracle_position(args.dataset, ex["id"])
            passages = list(distractors)
            passages.insert(position, oracle_block)
            oracle_has_answer = any(passage_has_answer(oracle["text"], a) for a in ex["answers"])
            if args.dataset != "hotpotqa" and not oracle_has_answer:
                skipped_oracle_answer_missing.append({"id": ex["id"]})
                continue
            rows.append({**ex, "split": "validation", "passages": passages,
                         "oracle_position": position + 1, "oracle_has_answer": oracle_has_answer})
        print(f"built {len(rows)}/{len(examples)}", flush=True)
    write_jsonl(args.output, rows)
    stats = {
        "dataset": args.dataset, "examples": len(rows), "blocks_per_example": args.dpr_count + 1,
        "oracle_blocks": 1, "dpr_blocks": args.dpr_count,
        "oracle_first": args.oracle_first,
        "skipped_insufficient_dpr": len(skipped_insufficient_dpr),
        "skipped_oracle_answer_missing": len(skipped_oracle_answer_missing),
        "oracle_complete_rate": sum(len(x["passages"]) == args.dpr_count + 1 and
                                    x["passages"][x["oracle_position"] - 1]["evidence_role"] == "oracle"
                                    for x in rows) / len(rows) if rows else None,
        "oracle_answer_visible_rate": sum(x["oracle_has_answer"] for x in rows) / len(rows) if rows else None,
    }
    Path(args.output).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
