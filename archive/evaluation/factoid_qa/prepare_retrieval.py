#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset
from pyserini.search.lucene import LuceneSearcher
from transformers import AutoTokenizer

from archive.evaluation.factoid_qa.common import ABSTAIN, DATASET_CONFIG, fit_passages_to_prompt, normalize_answer, passage_has_answer, visible_passage_text, write_jsonl


def page_hit(evidence_sets, passages):
    """Page hit. Inputs: evidence_sets, passages."""
    retrieved = {p["wikipedia_id"] for p in passages}
    return any(all(item["wikipedia_id"] in retrieved for item in es) for es in evidence_sets)


def outputs(example, dataset):
    """Outputs. Inputs: example, dataset."""
    vals = []
    evidence_sets = []
    for out in example.get("output", []):
        answer = out.get("answer", "")
        if answer:
            vals.append(str(answer))
        evidence_set = []
        for prov in out.get("provenance") or []:
            wid = prov.get("wikipedia_id")
            if wid is not None:
                evidence_set.append({
                    "wikipedia_id": str(wid),
                    "start_paragraph_id": prov.get("start_paragraph_id"),
                    "end_paragraph_id": prov.get("end_paragraph_id"),
                    "start_character": prov.get("start_character"),
                    "end_character": prov.get("end_character"),
                })
        if evidence_set:
            # One KILT output provenance list is one complete, alternative evidence set.
            evidence_sets.append(evidence_set)
    if dataset == "fever":
        vals = [v.upper() for v in vals]
    return sorted(set(vals)), evidence_sets


def attach_gold_evidence_text(evidence_sets, kilt_searcher):
    """Resolve KILT paragraph spans to text for cross-snapshot DPR labelling."""
    cache = {}
    resolved = []
    for evidence_set in evidence_sets:
        resolved_set = []
        for item in evidence_set:
            row = dict(item)
            wid = item["wikipedia_id"]
            if wid not in cache:
                doc = kilt_searcher.doc(wid)
                raw = json.loads(doc.raw()) if doc is not None else {}
                cache[wid] = str(raw.get("contents", "")).splitlines()[1:]
            paragraphs = cache[wid]
            start, end = item.get("start_paragraph_id"), item.get("end_paragraph_id")
            if start is not None and end is not None and start >= 0 and end >= start:
                # KILT paragraph ids include the title line as position zero.
                span = " ".join(paragraphs[max(0, start - 1):end])
                char_start = item.get("start_character")
                char_end = item.get("end_character")
                if char_start is not None and char_end is not None and char_start >= 0 and char_end > char_start:
                    span = span[char_start:char_end]
                row["evidence_text"] = span
            resolved_set.append(row)
        resolved.append(resolved_set)
    return resolved


def visible_direct_label(dataset, answers, evidence_sets, passages):
    """Visible direct label. Inputs: dataset, answers, evidence_sets, passages."""
    if dataset != "fever":
        found = any(
            passage_has_answer(visible_passage_text(p), answer)
            for p in passages for answer in answers
        )
        return ((answers[0], True, "visible_answer_alias") if found else
                (ABSTAIN, False, "no_visible_answer_alias"))
    complete = []
    for evidence_set in evidence_sets:
        texts = [x.get("evidence_text", "") for x in evidence_set]
        if texts and all(
            text and any(passage_has_answer(visible_passage_text(p), text) for p in passages)
            for text in texts
        ):
            complete.append(evidence_set)
    return ((answers[0], True, "visible_complete_fever_evidence_set") if complete else
            (ABSTAIN, False, "no_visible_complete_fever_evidence_set"))


def direct_label(dataset, answers, evidence_sets, passages):
    """Return (target, answerable, reason) from gold evidence vs retrieved docs."""
    if not evidence_sets:
        if dataset != "triviaqa":
            return None, None, "missing_gold_provenance"
        # KILT TriviaQA officially has no provenance. Use answer containment in
        # the exact model-visible BM25 context as an explicitly marked weak label.
        visible = normalize_answer(" ".join(visible_passage_text(p) for p in passages))
        found = any(normalize_answer(a) and normalize_answer(a) in visible for a in answers)
        return ((answers[0], True, "triviaqa_visible_answer_alias_weak") if found else
                (ABSTAIN, False, "triviaqa_no_visible_answer_alias_weak"))
    retrieved_ids = {p["wikipedia_id"] for p in passages}
    def evidence_item_found(item):
        """Evidence item found. Inputs: item."""
        start = item.get("start_paragraph_id")
        end = item.get("end_paragraph_id")
        for passage in passages:
            if passage["wikipedia_id"] != item["wikipedia_id"]:
                continue
            pstart = passage.get("start_paragraph_id")
            pend = passage.get("end_paragraph_id")
            if pstart is None or pend is None or start is None or end is None or start < 0 or end < 0:
                return True
            if pstart <= end and pend >= start:
                return True
        return False
    complete_sets = [
        es for es in evidence_sets
        if all(evidence_item_found(item) for item in es)
    ]
    if not complete_sets:
        any_gold = any(
            p["wikipedia_id"] in retrieved_ids for es in evidence_sets for p in es
        )
        reason = "partial_gold_evidence" if any_gold else "no_gold_evidence"
        return ABSTAIN, False, reason
    if dataset == "fever":
        return answers[0], True, "complete_fever_evidence_set"

    return answers[0], True, "complete_gold_passage_evidence"


def decode_hit(searcher, hit):
    """Decode hit. Inputs: searcher, hit."""
    raw = json.loads(searcher.doc(hit.docid).raw())
    title = raw.get("title") or raw.get("wikipedia_title") or ""
    text = raw.get("text") or raw.get("contents") or ""
    if isinstance(text, list):
        text = " ".join(text)
    if not title and isinstance(text, str) and "\n" in text:
        title, text = text.split("\n", 1)
    wid = raw.get("wikipedia_id") or raw.get("id") or hit.docid
    return {"docid": hit.docid, "wikipedia_id": str(wid),
            "start_paragraph_id": raw.get("start_paragraph_id"),
            "end_paragraph_id": raw.get("end_paragraph_id"),
            "passage_id": raw.get("passage_id"),
            "title": title, "text": text, "score": float(hit.score)}


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=DATASET_CONFIG, required=True)
    ap.add_argument("--split", choices=["train", "validation"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--index", default="data/kilt_index")
    ap.add_argument("--retriever", choices=["bm25", "dpr"], default="bm25")
    ap.add_argument("--dpr-encoder", default="facebook/dpr-question_encoder-multiset-base")
    ap.add_argument("--label-mode", choices=["provenance", "visible"], default="provenance")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--candidate-k", type=int, default=100)
    ap.add_argument("--reranker")
    ap.add_argument("--reranker-batch-size", type=int, default=16)
    ap.add_argument("--reranker-max-length", type=int, default=512)
    ap.add_argument("--stats-only", action="store_true",
                    help="Measure first-stage retrieval without reranking or storing contexts")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tokenizer", default="models/vanilla")
    ap.add_argument("--max-input-length", type=int, default=2048)
    args = ap.parse_args()

    ds = load_dataset("facebook/kilt_tasks", DATASET_CONFIG[args.dataset], split=args.split)
    trivia_questions = None
    if args.dataset == "triviaqa":
        # KILT TriviaQA contains IDs/support annotations but intentionally omits
        # question text. Restore it from the official unfiltered TriviaQA split.
        try:
            original = load_dataset("mandarjoshi/trivia_qa", "unfiltered.nocontext", split=args.split)
        except Exception:
            original = load_dataset("trivia_qa", "unfiltered.nocontext", split=args.split)
        trivia_questions = {
            str(x["question_id"]): str(x["question"]) for x in original
        }
    if args.retriever == "dpr":
        from pyserini.search.faiss import FaissSearcher
        # Pyserini 0.24 runs this prebuilt FlatIP index on CPU and predates the
        # explicit faiss_device keyword added by later releases. Its factory
        # also expects the encoder model name, not a DprQueryEncoder instance.
        searcher = FaissSearcher.from_prebuilt_index(args.index, args.dpr_encoder)
    else:
        searcher = LuceneSearcher(args.index) if Path(args.index).exists() else LuceneSearcher.from_prebuilt_index(args.index)
    kilt_searcher = None
    if args.label_mode == "visible" and args.dataset == "fever":
        kilt_searcher = LuceneSearcher.from_prebuilt_index("wikipedia-kilt-doc")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    reranker = None
    if args.reranker:
        if args.candidate_k < args.top_k:
            ap.error("--candidate-k must be >= --top-k")
        from qwen3_reranker import Qwen3Reranker
        reranker = Qwen3Reranker(
            args.reranker, args.reranker_batch_size, args.reranker_max_length
        )
    rows = []
    skipped_missing_query = 0
    retrieval_stats = {"examples": 0, "first_stage_top5": 0,
                       "first_stage_top100": 0, "reranked_top5": 0}
    for idx, ex in enumerate(ds):
        if args.limit is not None and idx >= args.limit:
            break
        answers, evidence_sets = outputs(ex, args.dataset)
        if kilt_searcher is not None:
            evidence_sets = attach_gold_evidence_text(evidence_sets, kilt_searcher)
        if not answers:
            continue
        query = str(ex["input"] or "").strip()
        if args.dataset == "triviaqa":
            query = trivia_questions.get(str(ex["id"]), query).strip()
        if not query:
            if args.dataset == "triviaqa":
                # This is the official KILT merge behavior: support-only IDs
                # absent from the selected original TriviaQA split are filtered.
                skipped_missing_query += 1
                continue
            raise ValueError(f"empty retrieval query for {args.dataset} id={ex.get('id')}")
        retrieval_k = args.candidate_k if (reranker or args.stats_only) else args.top_k
        candidates = [decode_hit(searcher, h) for h in searcher.search(query, k=retrieval_k)]
        labeler = visible_direct_label if args.label_mode == "visible" else direct_label
        if args.label_mode == "visible" or evidence_sets:
            retrieval_stats["examples"] += 1
            if args.label_mode == "visible":
                retrieval_stats["first_stage_top5"] += int(
                    labeler(args.dataset, answers, evidence_sets, candidates[:args.top_k])[1]
                )
                retrieval_stats["first_stage_top100"] += int(
                    labeler(args.dataset, answers, evidence_sets, candidates)[1]
                )
            else:
                retrieval_stats["first_stage_top5"] += int(page_hit(evidence_sets, candidates[:args.top_k]))
                retrieval_stats["first_stage_top100"] += int(page_hit(evidence_sets, candidates))
        if args.stats_only:
            if (idx + 1) % 1000 == 0:
                print(f"retrieved {idx + 1}", flush=True)
            continue
        if reranker:
            from qwen3_reranker import rerank_passages
            passages = rerank_passages(query, candidates, reranker, args.top_k)
        else:
            passages = candidates[:args.top_k]
        if args.label_mode == "visible" or evidence_sets:
            if args.label_mode == "visible":
                retrieval_stats["reranked_top5"] += int(
                    labeler(args.dataset, answers, evidence_sets, passages)[1]
                )
            else:
                retrieval_stats["reranked_top5"] += int(page_hit(evidence_sets, passages))
        shell = {"dataset": args.dataset, "query": query, "passages": passages}
        passages, prompt_tokens = fit_passages_to_prompt(shell, tokenizer, args.max_input_length)
        direct_target, gold_present, direct_reason = labeler(args.dataset, answers, evidence_sets, passages)
        gold_pages = sorted({
            p["wikipedia_id"] for es in evidence_sets for p in es
        })
        rows.append({
            "id": str(ex.get("id", idx)), "dataset": args.dataset, "split": args.split,
            "query": query, "answers": answers, "gold_pages": gold_pages,
            "gold_evidence_sets": [
                [{k: v for k, v in item.items() if k != "evidence_text"} for item in es]
                for es in evidence_sets
            ], "gold_present": gold_present,
            "direct_target": direct_target, "direct_reason": direct_reason,
            "passages": passages, "prompt_tokens": prompt_tokens,
        })
        if (idx + 1) % 1000 == 0:
            print(f"retrieved {idx + 1}", flush=True)
    if not args.stats_only:
        write_jsonl(args.output, rows)
    denom = retrieval_stats["examples"]
    rates = {
        key: (value / denom if denom else None)
        for key, value in retrieval_stats.items() if key != "examples"
    }
    if args.stats_only:
        retrieval_stats.pop("reranked_top5", None)
        rates.pop("reranked_top5", None)
    summary = {"dataset": args.dataset, "split": args.split,
               "retriever": args.retriever, "reranker": args.reranker,
               "label_mode": args.label_mode, "stats_only": args.stats_only,
               "rows": len(rows) if not args.stats_only else retrieval_stats["examples"],
               "output": args.output,
               "skipped_missing_query": skipped_missing_query,
               "retrieval_counts": retrieval_stats,
               "retrieval_rates": rates}
    stats_path = str(Path(args.output).with_suffix(".retrieval_stats.json"))
    Path(stats_path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
