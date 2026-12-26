"""Answer one English question with FCP and the top five Wikipedia passages.

    python inference.py "Who is the current prime minister of Canada?"
    python inference.py --question "Who wrote Hamlet?" --show-evidence
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from eval.benchmark_preprocessing import (
    REWRITE_SYSTEM, build_completion_rewrite_request, parse_completion_rewrite,
)
from eval.generation import CONFIG, WORK, FCPPipeline, rerank, retrieve
from eval.generation import isolated as run_in_separate_process
from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
import pysbd

segmenter = pysbd.Segmenter(language="en", clean=False)

# Use the same local checkpoints as the evaluation suite. No model downloads are needed.
ROOT = WORK.resolve().parent
CHECKPOINT = WORK / 'models/FCP-SmolLM2-360M-20B-8k/checkpoints/20B'
EXTRACTOR = ROOT / 'models/speed_golden_Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218'
RERANKER = (ROOT / 'cache/hf_hub_cache/models--Qwen--Qwen3-Reranker-4B/snapshots'
            / '22e683669bc0f0bd69640a1354a6d0aebcfeede5')



def parse_args(argv):
    """Accept exactly one question, either on the command line or at the prompt."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    question = parser.add_mutually_exclusive_group()
    question.add_argument('text', nargs='?', help='One English question')
    question.add_argument('--question', help='One English question')
    parser.add_argument('--checkpoint', type=Path, default=os.getenv('FCP_CHECKPOINT') or CHECKPOINT)
    parser.add_argument('--extractor', type=Path, default=CONFIG['extractor'] or EXTRACTOR)
    parser.add_argument('--reranker', type=Path, default=CONFIG['reranker'] or RERANKER)
    parser.add_argument('--wiki', default='live', help='live (default) or a local Lucene index')
    parser.add_argument('--retrieve-k', type=int, default=20, help='Number of candidate passages to retrieve')
    parser.add_argument('--top-k', type=int, default=10, help='Number of passages to retain after reranking')
    parser.add_argument('--show-evidence', action='store_true', help='Print the selected passages')
    parser.add_argument('--retrieve-only', action='store_true', help='Cache local BM25 hits on a CPU node')
    args = parser.parse_args(argv)
    if args.retrieve_only and args.wiki == 'live':
        parser.error('--retrieve-only requires a local --wiki index')
    if not 1 <= args.top_k <= args.retrieve_k:
        parser.error('Require 1 <= --top-k <= --retrieve-k')
    if args.wiki == 'live' and args.retrieve_k > 20:
        parser.error('Live Wikipedia supports up to 20 extracts per request')
    value = args.question if args.question is not None else args.text
    args.question = (input('Question: ') if value is None else value).strip()
    if not args.question or len(args.question.splitlines()) != 1:
        parser.error('Enter one nonempty question on a single line.')
    return args


def search_wikipedia(question, retrieve_k):
    """Read fresh article introductions in one MediaWiki request."""
    # Remove common question scaffolding for keyword search. Reranking uses the full question.
    query = re.sub(r'^(who|what|where|when|which)\s+(is|are|was|were)\s+(the\s+)?',
                   '', question, flags=re.I).rstrip('?')
    query = re.sub(r'^(current|latest)\s+', '', query, flags=re.I)
    params = dict(action='query', format='json', formatversion=2, generator='search',
                  gsrsearch=query, gsrnamespace=0, gsrlimit=retrieve_k, prop='extracts|info',
                  exintro=1, explaintext=1, exlimit=retrieve_k, exchars=1000)
    request = Request('https://en.wikipedia.org/w/api.php?' + urlencode(params),
                      headers={'User-Agent': 'FCP-QA/1.0 (https://github.com/meihant/FCP)'})
    try:
        with urlopen(request, timeout=20) as response:
            data = json.load(response)
    except (URLError, TimeoutError, ValueError) as error:
        raise RuntimeError(f'Wikipedia request failed. Check network access or use --wiki INDEX. {error}') from error
    if 'error' in data:
        raise RuntimeError(data['error']['info'])

    # Keep the exact page revision so the reader can check an answer after the page changes.
    hits = []
    for page in sorted(data.get('query', {}).get('pages', []), key=lambda p: p['index']):
        text = page.get('extract', '').strip()
        if text:
            url = f"https://en.wikipedia.org/w/index.php?oldid={page['lastrevid']}"
            hits.append(dict(id=url, text=text))
    if not hits:
        raise ValueError('Wikipedia returned no passages. Try a more specific question.')
    return hits


def rank_live_passages(question, hits, model, top_k):
    """Use the evaluation reranker on current Wikipedia text without a persistent cache."""
    from experiments.noisy_evidence.rank_passages import load_reranker
    return rerank(question, hits, load_reranker(model), batch_size=10)[:top_k]


def get_evidence(args):
    """Select up to five passages using live search or the evaluation BM25 index."""
    if args.wiki == 'live':
        hits = search_wikipedia(args.question, args.retrieve_k)
        # The reranker process exits and releases its GPU memory before extraction.
        return run_in_separate_process(
            rank_live_passages, question=args.question, hits=hits, model=args.reranker, top_k=args.top_k
        )

    # The local path shares BM25 and reranker caches with eval/generation.py.
    options = argparse.Namespace(
        wiki=args.wiki, wiki_root=Path(CONFIG['wiki_root']),
        retrieval_cache=Path(CONFIG['retrieval_cache']), bm25_k=args.retrieve_k,
        reranker=None if args.retrieve_only else args.reranker,
        rerank_batch_size=CONFIG['rerank_batch_size'], retrieval_top_k=args.top_k,
    )
    groups, _ = retrieve(options, [args.question])
    return next(groups)


def question_to_completion(question, extractor):
    """Rewrite the question alone into an answer-final prefix with the resident Qwen model."""
    from vllm import SamplingParams

    # Reuse the benchmark instructions and validator. The rewriter never sees the evidence.
    request = build_completion_rewrite_request(dict(mode='single', question=question))
    messages = [dict(role='system', content=REWRITE_SYSTEM), dict(role='user', content=request)]
    prompt = extractor.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    params = SamplingParams(temperature=0.0, max_tokens=256)
    result = extractor.engine.generate([prompt], params, use_tqdm=False)
    raw = result[0].outputs[0].text
    return parse_completion_rewrite(raw, 'single', question)['completion']


def rewrite_and_extract_triples(question, context, model):
    """Use one Qwen instance for both rewriting and completion-guided extraction."""
    extractor = QueryGuidedTripleExtractor(model)
    extractor.load_resident()
    try:
        completion = question_to_completion(question, extractor)
        # Omit the original question so the extractor uses the same cue as FCP evaluation.
        row = dict(source_id='0', context=context, completion=completion)
        records, _, _, _ = extractor.extract_batch([row])
        return records[0]
    finally:
        extractor.close()


def answer_question(args, hits):
    """Release each auxiliary model before loading the FCP checkpoint on the same GPU."""
    context = '\n\n'.join(hit['text'] for hit in hits)
    # Release Qwen's GPU memory before loading FCP on the same device.
    record = run_in_separate_process(
        rewrite_and_extract_triples, question=args.question, context=context, model=args.extractor
    )

    # Use the standard QA defaults and the shared raw-evidence fallback for empty triples.
    with FCPPipeline.from_pretrained(args.checkpoint, window=8192, batch_size=1) as pipeline:
        answer = pipeline(record)
        sentences = segmenter.segment(answer.strip())
        answer = sentences[0].strip() if sentences else ""
    if not answer.strip():
        raise RuntimeError('FCP returned an empty answer.')
    return answer.strip()


def main(argv=None):
    """Run one question and display the answer and its Wikipedia sources."""
    argv = sys.argv[1:] if argv is None else argv
    # Preserve existing benchmark and manual-evidence commands through the archived CLI.
    if any(arg.split('=')[0] in ('--config', '--evidence-text', '--evidence-triples') for arg in argv):
        from archive.inference import main as legacy_main
        return legacy_main(argv)

    args = parse_args(argv)
    hits = get_evidence(args)
    if args.retrieve_only:
        print('BM25 candidates cached. Run the same command without --retrieve-only on the GPU node.')
        return

    answer = answer_question(args, hits)
    print(f'\nQuestion: {args.question}\nAnswer: {answer}\n\nWikipedia sources:')
    for index, hit in enumerate(hits, 1):
        print(f"{index}. {hit['id']}")
        if args.show_evidence:
            print(hit['text'], end='\n\n')


if __name__ == '__main__':
    main()
