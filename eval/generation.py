"""Run evidence-conditioned factoid QA and biography evaluation."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, variance

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import baseline_cli, share
from eval.baseline_cli import MODEL_NAMES, print_examples, resolve_runs
from eval.benchmark_io import add_hub_arguments
from eval.device_placement import select_cuda_device
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from eval.fcp_evidence import (
    build_prompt, completion_extraction_input, load_evidence_representations,
    load_triples, prepare_inputs, prepare_triples,
)
from eval.share import DecodingOptions, GenerationPipeline

# Preserve the existing API for matrix evaluation and pipeline callers.
from eval.run_inference import (
    add_fcp_arguments, fcp_pipeline_options, generate_benchmark_answers,
    generate_fcp_predictions, record_fcp_answer_repeats,
)


QA = ('nq', 'squad', 'triviaqa', 'hotpotqa', '2wikimultihopqa')
DATASETS = QA + ('factscore',)
METHODS = ('vanilla', 'kllm', 'co-lmlm', 'co-lmlm+rag', 'fcp')
WORK = Path(os.getenv('FCP_WORK_DIR') or os.getenv('DIR') or 'fcp-work').expanduser()
CONFIG = dict(
    method='fcp',  # vanilla, kllm, co-lmlm (index only), co-lmlm+rag (prompt + index), fcp
    checkpoint=os.getenv('MODEL'),  # A single checkpoint or the models directory.
    out=os.getenv('OUT'),
    architectures=['smollm360m'],  # smollm135m, smollm360m, smollm17b, gemma1b
    datasets=list(QA),  # Add 'factscore' to include the 500 biographies.
    input_format='native',  # native, raw, triples, random-triples
    scorer='auto',  # auto, factoid, factscore
    evidence='gold',  # gold or retrieval. Retrieved passages replace the gold evidence.
    wiki=os.getenv('FCP_WIKI'),  # A Lucene index path or a name under wiki_root.
    wiki_root=os.getenv('FCP_WIKI_ROOT', WORK / 'wiki'),
    retrieval_cache=os.getenv('FCP_RETRIEVAL_CACHE', WORK / 'retrieval'),
    bm25_k=100,
    retrieval_top_k=5,
    reranker=os.getenv('FCP_RERANKER'),  # Local Qwen3-Reranker checkpoint. None uses BM25 only.
    rerank_batch_size=32,
    triple_cache=os.getenv('FCP_TRIPLE_CACHE') or WORK / 'triples/completion',
    extractor=os.getenv('FCP_EXTRACTOR'),
    extraction_batch_size=128,
    ner_model=os.getenv('NER_MODEL'),
    vendor_src=os.getenv('FCP_COLMLM_SRC') or WORK.parent / 'dependencies/Co-LMLM/src',
    annotator_model=os.getenv('COLMLM_ANNOTATOR_MODEL'),
    annotation_cache=os.getenv('COLMLM_ANNOTATION_CACHE') or WORK / 'annotations/colmlm',
    anonymous_cache=os.getenv('KLLM_REPRESENTATIONS') or WORK / 'annotations/kllm',
    window=8192, batch_size=128, show_examples=False, local_files_only=True,
    factoid=dict(max_new_tokens=32, temperature=0.0, top_p=1.0),
    factscore_runs=3,  # Consecutive seeds starting at seed.
    factscore=dict(max_new_tokens=128, temperature=0.7, top_p=0.9),
    top_k=-1, repetition_penalty=1.0, frequency_penalty=0.0, seed=42,
)


def generate_batch(engine, rows, budget):
    """Decode prepared evidence with the same prompt and fallback rules as online FCP."""
    answers = engine.generate_batch(rows, max_new_tokens=budget, return_details=True)
    for row, answer in zip(rows, answers, strict=True):
        answer['source_id'] = row['source_id']
    return answers


def generate(args, task, rows):
    """Resume a completed dataset or run only the answer model on one GPU."""
    if args.full_run and share.validate_prediction_resume(args, task, 'fcp'):
        return
    with FCPPipeline.from_pretrained(
        args.checkpoint, batch_size=args.batch_size, window=args.window, decoding=args.decoding
    ) as engine:
        predict = partial(generate_batch, engine, budget=args.max_new_tokens)
        share.write_predictions(args, rows, predict)


def isolated(fn, *values, **kwargs):
    """Release the worker's CUDA context before loading the next model."""
    with ProcessPoolExecutor(1, mp_context=get_context('spawn')) as pool:
        return pool.submit(fn, *values, **kwargs).result()


def wiki_index(args):
    """Resolve a named Wikipedia collection or a direct Lucene index directory."""
    if not args.wiki:
        raise ValueError('Retrieval requires --wiki NAME or --wiki /path/to/index')
    path = Path(args.wiki).expanduser()
    if not path.is_absolute() and len(path.parts) == 1:
        path = args.wiki_root / path
    default = WORK / 'wiki' / 'factscore'
    if (path in (default, default / 'index') and not (default / 'index').is_dir()
            and not getattr(args, 'local_files_only', True) and not args.plan):
        from eval.build_factscore_index import prepare_default_index
        prepare_default_index(default.parent)
    if (path / 'index').is_dir():
        path = path / 'index'
    if not path.is_dir():
        raise ValueError(f'Wikipedia index does not exist: {path}')
    return path.resolve()


def bm25_search(index, queries, k):
    """Search only public queries and read the stored Wikipedia passage text."""
    # Some Pyserini releases import the OpenAI client even for local Lucene search.
    os.environ.setdefault('OPENAI_API_KEY', 'unused-local-lucene-only')
    from eval.build_factscore_index import configure_java
    configure_java()
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher(str(index))
    try:
        searcher.set_bm25(0.9, 0.4)
        for query in queries:
            seen, hits = set(), []
            for hit in searcher.search(query, k=k):
                record = json.loads(searcher.doc(hit.docid).raw())
                text = record.get('contents') or record.get('text')
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f'No stored text for Wikipedia passage {hit.docid}')
                if text not in seen:
                    hits.append(dict(id=hit.docid, text=text, bm25_score=float(hit.score)))
                    seen.add(text)
            if not hits:
                raise ValueError(f'No Wikipedia hits for {query!r}')
            yield query, hits
    finally:
        searcher.close()


def rerank(query, hits, compute, batch_size):
    """Score all distinct candidates and preserve BM25 order on ties."""
    ranked = []
    for offset in range(0, len(hits), batch_size):
        batch = hits[offset:offset + batch_size]
        scores = compute([(query, hit['text']) for hit in batch])
        for hit, score in zip(batch, scores, strict=True):
            if not math.isfinite(score):
                raise ValueError('Nonfinite Qwen relevance score')
            ranked.append(dict(hit, rerank_score=score))
    return sorted(ranked, key=lambda hit: -hit['rerank_score'])


def cached_hits(folder, query):
    """Reject corrupt cache entries and queries from another run."""
    item = share.read_json(folder / (share.hash_json(query) + '.json'))
    if item['query'] != query or not item['hits'] or item['sha256'] != share.hash_json(item['hits']):
        raise ValueError(f'Invalid Wikipedia cache for {query!r}')
    return item['hits']


def fill_cache(folder, pairs):
    """Save per-query results atomically for reuse across datasets, methods and models."""
    for i, (query, hits) in enumerate(pairs, 1):
        share.write_json(folder / (share.hash_json(query) + '.json'),
                         dict(query=query, hits=hits, sha256=share.hash_json(hits)))
        if i % 100 == 0:
            print(f'{folder.name}: {i} queries', flush=True)


def rank_queries(source, dest, queries, model, batch_size):
    """Run Qwen in a short-lived GPU process."""
    from experiments.noisy_evidence.rank_passages import load_reranker
    compute = load_reranker(model)
    fill_cache(dest, ((q, rerank(q, cached_hits(source, q), compute, batch_size)) for q in queries))


def retrieve(args, queries):
    """Cache the candidate and ranking stages separately. Top-k is applied last."""
    index = wiki_index(args)
    segments = sorted(index.glob('segments_*'))
    if not segments:
        raise ValueError(f'Expected a Lucene index with stored passages under {index}')
    policy = dict(index=str(index), segments={p.name: share.hash_file(p) for p in segments},
                  bm25_k=args.bm25_k, k1=0.9, b=0.4)
    folder = args.retrieval_cache / share.hash_json(policy)
    unique = list(dict.fromkeys(queries))

    def missing(path):
        return [q for q in unique if not (path / (share.hash_json(q) + '.json')).is_file()]

    todo = missing(folder)
    if todo:
        try:
            fill_cache(folder, bm25_search(index, todo, args.bm25_k))
        except ModuleNotFoundError as error:
            raise RuntimeError('Run --retrieve-only with Java and Pyserini first, using the same Wikipedia index.') from error
    if args.reranker:
        policy['reranker'] = share.get_model_identity(args.reranker)
        policy['ranking_code'] = share.hash_file(share.SHARED_ROOT / 'experiments/noisy_evidence/rank_passages.py')
        ranked = folder / share.hash_json(policy)
        todo = missing(ranked)
        if todo:
            isolated(rank_queries, folder, ranked, todo, args.reranker, args.rerank_batch_size)
        folder = ranked
    policy.update(wiki=args.wiki, top_k=args.retrieval_top_k)
    return (cached_hits(folder, q)[:args.retrieval_top_k] for q in queries), policy


def load_data(args, dataset):
    """Select one evidence source without sending labels to the retriever or generator."""
    job = copy(args)
    job.dataset = dataset
    if dataset == 'factscore' and (args.factscore_hub_file or args.evidence == 'retrieval'):
        from eval.factscore_eval import load_topics
        public, receipt = load_topics(topics_only=True)
        if args.factscore_hub_file:
            from huggingface_hub import hf_hub_download
            path = Path(hf_hub_download(args.repo_id, args.factscore_hub_file,
                        repo_type=args.repo_type, revision=args.revision, cache_dir=args.cache_dir,
                        local_files_only=args.local_files_only))
            records = share.read_json(path)
            for row, record in zip(public, records, strict=True):
                if record['topic'] != row['topic'] or not record['context'].strip():
                    raise ValueError('Expected 500 aligned FActScore topic/context records')
                row['context'] = record['context']
            receipt.update(hub_file=args.factscore_hub_file, repo_id=args.repo_id,
                           revision=args.revision, evidence_sha256=share.hash_file(path))
    else:
        public, receipt = share.load_generation_data(job)
    if args.evidence == 'gold':
        return public, receipt

    field = 'context' if dataset == 'factscore' else 'evidence'
    queries = [row['completion' if dataset == 'factscore' else 'question'] for row in public]
    groups, policy = retrieve(args, queries)
    selected = []
    for row, hits in zip(public, groups, strict=True):
        if not hits:
            raise ValueError('Retrieval returned no usable passages')
        selected.append(dict(row, **{field: '\n\n'.join(h['text'] for h in hits)}))
    digest = share.hash_json([r[field] for r in selected])
    return selected, dict(receipt, retrieval=policy, evidence_sha256=digest)


def representation_source(receipt):
    """Bind representations to the actual selected evidence as well as the underlying split."""
    if 'evidence_sha256' not in receipt:
        return receipt
    key = share.hash_json([receipt['data_sha256'], receipt['evidence_sha256']])
    return dict(receipt, data_sha256=key)


def representation_data(args, dataset):
    """Use the same records for preparation and answer generation."""
    public, receipt = load_data(args, dataset)
    return public, representation_source(receipt)


def build_maps(args, rows, receipt):
    """Anonymize the selected context and completion together, without answer labels."""
    if os.getenv('FCP_NER_PACKAGES'):
        sys.path.extend(os.environ['FCP_NER_PACKAGES'].split(os.pathsep))
    from baseline.kllm.generation import anonymize_inputs
    from eval.prepare_evidence import anonymize_text_batch, load_entity_tagger
    tagger = load_entity_tagger(args.ner_model)
    maps = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        texts = [r['context'] + '\n\n' + r['completion'] for r in batch]
        results, _ = anonymize_text_batch(tagger, texts, 32, False, False)
        for row, (_, audit) in zip(batch, results, strict=True):
            item = anonymize_inputs(row['context'], row['completion'], audit)
            maps.append(dict(source_id=row['source_id'], **item))
    path = args.representations / 'rows.json'
    share.write_json(path, maps)
    share.write_json(path.with_name('READY.json'), dict(
        passed=True, method='kllm', dataset=args.dataset, n=len(rows),
        data_sha256=receipt['data_sha256'], sha256=share.hash_file(path),
        identity=dict(ner_model=args.ner_model)))


def co_worker(args, rows=None):
    """Keep official Co-LMLM dependencies and CUDA state out of the scorer process."""
    from baseline.colmlm import generation as co
    extra = WORK.parent / 'envs/colmlm_recovery_20261126'
    if extra.is_dir():
        sys.path.extend([str(extra / 'packages'), str(extra.parent / 'keen_qwen35_4b_32k_packages')])
        os.environ.setdefault('LMLM_PROJECT_DIR', str(WORK.parent / 'colmlm_20b'))
        import nltk
        nltk.data.path.append(str(extra / 'nltk_data'))
    if rows is None:
        co.prepare_annotations(args, [args.dataset], co.load_annotator, loader=representation_data)
    else:
        co.generate(args, args.dataset, rows)


def prepare_method(args, public, receipt):
    """Select or build the method cache once for all decoding seeds."""
    if needs_triples(args):
        if args.extractor:
            isolated(prepare_triples, args, [args.dataset], loader=load_data)
        return

    if args.method not in ('colmlm', 'kllm'):
        return
    from baseline.colmlm.annotations import annotation_folder
    from baseline.kllm.generation import prepare_anonymous_rows, representation_folder
    root = args.representations or (args.anonymous_cache if args.method == 'kllm' else args.annotation_cache)
    if 'evidence_sha256' in receipt:
        root = root / 'evidence' / receipt['evidence_sha256']
    proof = representation_source(receipt)
    rows = build_runtime_records(public, receipt['completion_version'])
    if args.method == 'kllm':
        try:
            args.representations = representation_folder(root, args.dataset)
        except FileNotFoundError:
            args.representations = root / args.dataset / 'kllm'
        if not (args.representations / 'READY.json').is_file():
            if not args.ner_model:
                raise ValueError(f'Missing KLLM cache at {args.representations}. Supply --ner-model.')
            isolated(build_maps, args, rows, proof)
        if args.prepare_only:
            args.full_run = False
            prepare_anonymous_rows(args, rows, proof)
    else:
        if not args.vendor_src or not args.vendor_src.is_dir():
            raise ValueError('Supply the official Co-LMLM src directory via --vendor-src')
        folder = annotation_folder(root, args.dataset)
        if not (folder / 'READY.json').is_file():
            if not args.annotator_model:
                raise ValueError(f'Missing Co-LMLM cache at {folder}. Supply --annotator-model.')
            args.representations = root
            isolated(co_worker, args)
        args.representations = folder
        if args.prepare_only:
            from baseline.colmlm.annotations import read_annotations
            read_annotations(folder, args, rows, proof)


# The random-prefix control uses token IDs from the frozen SmolLM2 training pool.
DONOR_SHA256 = 'c416a3e36fcfdac0ef1f6f3d9bbe929b6ea345dabe05c5d8b5f60697604cc26c'


def load_donors(path):
    """Only deserialize the exact training artifact used in the original control."""
    import pickle
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != DONOR_SHA256:
        raise ValueError('Unrecognized random-triple donor pool')
    return pickle.loads(data)


def generate_control(args, task, rows):
    """Use the standard backend with explicit prompt IDs and no raw-text fallback."""
    if share.validate_prediction_resume(args, task, args.method):
        return
    from experiments.factscore.prompt_inputs import control_ids
    mode = {'raw': 'raw', 'triples': 'guided_triples', 'random-triples': 'random_chatml'}[args.input_format]
    pool = load_donors(args.donor_pool) if args.input_format == 'random-triples' else None
    with share.GenerationPipeline.from_pretrained(
        args.checkpoint, batch_size=args.batch_size, window=args.window, decoding=args.decoding
    ) as engine:
        def predict(batch):
            inputs = []
            for row in batch:
                ids, audit = control_ids(engine.tokenizer, row, args.method, mode, pool)
                inputs.append(dict(row, ids=ids, audit=audit))
            answers = engine.generate_rows(inputs, args.max_new_tokens)
            for item, answer in zip(inputs, answers, strict=True):
                answer.update(source_id=item['source_id'], prompt_sha256=share.hash_json(item['ids']))
                if args.input_format == 'triples':
                    answer['triples'] = item['triples']
                elif pool:
                    answer['prefix_tokens'] = item['audit']['facts_tokens']
            return answers
        share.write_predictions(args, rows, predict)


def generate_and_score(args, argv, public, receipt):
    """Feed each decoder its own representation and use the common scoring path."""
    if args.input_format != 'native':
        helper = share.SHARED_ROOT / 'experiments/factscore/prompt_inputs.py'
        settings = dict(input_format=args.input_format, prompt_code=share.hash_file(helper))
        if args.input_format == 'random-triples':
            settings['donor_sha256'] = DONOR_SHA256
        prepare = load_triples if args.input_format == 'triples' else None
        share.run_generation(args, argv, public, receipt, generate_control, settings, prepare=prepare)
    elif args.method == 'vanilla':
        from baseline.vanilla.generation import generate as generate_vanilla
        share.run_generation(args, argv, public, receipt, generate_vanilla, settings={})
    elif args.method == 'fcp':
        settings = dict(extraction_cue='completion', triple_cache=str(args.triple_cache))
        share.run_generation(args, argv, public, receipt, generate, settings, prepare=load_triples)
    elif args.method == 'kllm':
        from baseline.kllm import generation as kllm

        def anonymize(job, rows, source):
            return kllm.prepare_anonymous_rows(job, rows, representation_source(source))

        share.run_generation(args, argv, public, receipt, kllm.generate,
                             settings=dict(ner_model=args.ner_model), prepare=anonymize)
    else:
        from baseline.colmlm.annotations import read_annotations, vendor_identity

        def annotate(job, rows, source):
            texts = read_annotations(job.representations, job, rows, representation_source(source))
            return [dict(r, annotated_text=t) for r, t in zip(rows, texts, strict=True)]

        def predict(job, task, rows):
            isolated(co_worker, job, rows)

        settings = dict(retrieval_only=args.retrieval_only, vendor=vendor_identity(args.vendor_src))
        share.run_generation(args, argv, public, receipt, predict, settings, prepare=annotate)


def repeat_factscore(args, argv, public, receipt):
    """Score complete runs independently, then average the benchmark scores across seeds."""
    if (args.out / 'run_identity.json').exists():
        raise ValueError('Use a fresh output directory for multiple FActScore runs.')
    runs = []
    for seed in range(args.seed, args.seed + args.factscore_runs):
        job = copy(args)
        job.seed = seed
        job.decoding = replace(args.decoding, seed=seed)
        job.out = args.out / f'seed-{seed}'
        print(f'FActScore seed {seed} — {job.out}', flush=True)
        generate_and_score(job, argv, public, receipt)
        score = share.read_json(job.out / 'score.json')
        value = score['factscore_percent']
        if score['n'] != len(public) or value is None or not math.isfinite(value):
            raise ValueError(f'No valid full FActScore for seed {seed}')
        runs.append(dict(seed=seed, folder=job.out.name, factscore_percent=value))
    values = [r['factscore_percent'] for r in runs]
    mean, var = fmean(values), variance(values)
    share.write_json(args.out / 'summary.json', dict(
        dataset='factscore', method=args.variant, architecture=args.architecture, n=len(public),
        runs=runs, mean_percent=mean, sample_variance_pp2=var))
    return args.out / runs[0]['folder']


class GenerationParser(argparse.ArgumentParser):
    """Choose the decoding policy after selecting a dataset, including in batch workers."""

    def parse_args(self, *values, **kwargs):
        args = super().parse_args(*values, **kwargs)
        args.variant = args.method.lower().replace('colmlm', 'co-lmlm')
        args.retrieval_only = args.variant == 'co-lmlm'
        if args.variant.startswith('co-lmlm'):
            args.method = 'colmlm'
        args.backend = 'official_hf' if args.method == 'colmlm' else 'vllm'
        args.smoke, args.skip_smoke = False, True
        task = 'factscore' if args.dataset == ['factscore'] else 'factoid'
        vars(args).update(CONFIG[task])
        return args


def build_generation_parser():
    parser = GenerationParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--method', type=str.lower, choices=METHODS + ('colmlm', 'colmlm+rag'),
                        default=CONFIG['method'])
    parser.add_argument('--dataset', nargs='+', choices=DATASETS)
    parser.add_argument('--architecture', '--architectures', nargs='+', choices=MODEL_NAMES)
    parser.add_argument('--checkpoint', type=Path, help='Models root or a single 20B checkpoint')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--scorer', choices=('auto', 'factoid', 'factscore'), default=CONFIG['scorer'])
    parser.add_argument('--show-examples', action=argparse.BooleanOptionalAction, default=CONFIG['show_examples'])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan', action='store_true')
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--retrieve-only', action='store_true')
    add_hub_arguments(parser)
    parser.add_argument('--allow-download', dest='local_files_only', action='store_false')
    parser.add_argument('--factscore-hub-file', help='Optional Hub JSON list of topic/context records')
    parser.add_argument('--evidence', choices=('gold', 'retrieval'), default=CONFIG['evidence'])
    parser.add_argument('--wiki', default=CONFIG['wiki'], help='Lucene index path or name under --wiki-root')
    parser.add_argument('--retrieval-top-k', '--topk', type=int, default=CONFIG['retrieval_top_k'],
                        help='Maximum number of Wikipedia passages per example')
    parser.add_argument('--input-format', choices=('native', 'raw', 'triples', 'random-triples'),
                        default=CONFIG['input_format'])
    parser.add_argument('--donor-pool', type=Path, default=os.getenv('FCP_DONOR_POOL'))
    parser.add_argument('--representations', type=Path)
    parser.add_argument('--ner-model', default=CONFIG['ner_model'])
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True)
    for key in ('bm25_k', 'rerank_batch_size', 'extraction_batch_size'):
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=CONFIG[key])
    for key in ('wiki_root', 'retrieval_cache', 'reranker', 'extractor', 'triple_cache',
                'vendor_src', 'annotator_model', 'annotation_cache', 'anonymous_cache'):
        parser.add_argument('--' + key.replace('_', '-'), type=Path, default=CONFIG[key])
    parser.set_defaults(**{key: CONFIG[key] for key in (
        'window', 'top_k', 'seed', 'repetition_penalty', 'frequency_penalty',
        'local_files_only', 'factscore_runs')})
    return parser


def needs_triples(args):
    return args.input_format == 'triples' or (args.input_format == 'native' and args.method == 'fcp')


def validate(parser, args, datasets):
    if not datasets or len(set(datasets)) != len(datasets) or not set(datasets) <= set(DATASETS):
        parser.error('Select distinct supported datasets.')
    for dataset in datasets:
        scorer = 'factscore' if dataset == 'factscore' else 'factoid'
        if args.scorer not in ('auto', scorer):
            parser.error(f'{dataset} requires --scorer {scorer} or auto.')
    if args.factscore_runs < 1 or args.extraction_batch_size < 1:
        parser.error('Require positive run count and extraction batch size.')
    if args.evidence == 'retrieval':
        if not args.wiki or not 1 <= args.retrieval_top_k <= args.bm25_k or args.rerank_batch_size < 1:
            parser.error('Retrieval requires --wiki, 1 <= retrieval-top-k <= bm25-k and a positive batch size.')
        if args.factscore_hub_file or (args.method == 'fcp' and args.representations):
            parser.error('Retrieved passages replace all supplied gold evidence. Use --triple-cache for FCP.')
    elif args.retrieve_only:
        parser.error('--retrieve-only requires --evidence retrieval.')
    if args.input_format != 'native' and args.method not in ('vanilla', 'fcp'):
        parser.error('Matched evidence requires Vanilla or FCP.')
    if args.input_format == 'random-triples' and (args.method != 'fcp' or not args.donor_pool):
        parser.error('Random prefixes require --method fcp and --donor-pool.')
    if args.representations and args.input_format != 'native':
        parser.error('Use --triple-cache for matched evidence.')
    if args.prepare_only and args.input_format in ('raw', 'random-triples'):
        parser.error('Raw and random prefixes are prepared directly during generation.')
    if args.method == 'vanilla' and not needs_triples(args) and (args.prepare_only or args.representations):
        parser.error('Vanilla uses unmodified evidence. No representation preparation is needed.')
    if needs_triples(args) and not args.triple_cache and not args.retrieve_only:
        parser.error('Set FCP_TRIPLE_CACHE or pass --triple-cache.')
    if not args.reuse_triples and not (args.prepare_only and args.method == 'fcp'):
        parser.error('Use --no-reuse-triples only with --method fcp --prepare-only.')


def run_label(args):
    label = args.variant
    if args.input_format != 'native':
        label += '/' + args.input_format
    if args.evidence == 'retrieval':
        label += f'/top{args.retrieval_top_k}'
    return label


def dispatch_batch(parser, args, config, argv):
    """Resolve checkpoints once and let each dataset worker select its own defaults."""
    datasets = args.dataset or config['datasets']
    checkpoints, args.out = resolve_runs(parser, args, config, datasets)
    if args.plan:
        print(json.dumps(dict(method=args.variant, datasets=datasets, checkpoints=checkpoints,
                              out=args.out, required_gpus=1), default=str))
        return True
    if args.dataset and len(datasets) == len(checkpoints) == 1:
        args.architecture, args.checkpoint = next(iter(checkpoints.items()))
        args.architecture = args.architecture or config['architectures'][0]
        args.dataset = datasets[0]
        return False

    outputs = {}
    for name, checkpoint in checkpoints.items():
        worker = copy(args)
        worker.architecture = name
        worker.out = args.out / name if len(checkpoints) > 1 else args.out
        outputs[name] = worker.out
        flags = [*argv, '--method', args.variant, '--architecture', name,
                 '--checkpoint', str(checkpoint), '--no-show-examples']
        baseline_cli.run_datasets(worker, datasets, entrypoint=Path(__file__).resolve(), flags=flags)
    baseline_cli.print_results({f'{run_label(args)} {name}': root for name, root in outputs.items()},
                               datasets, args.show_examples)
    return True


def run_dataset(args, argv):
    public, receipt = load_data(args, args.dataset)
    prepare_method(args, public, receipt)
    if args.dataset == 'factscore' and args.factscore_runs > 1:
        return repeat_factscore(args, argv, public, receipt)
    if (args.out / 'summary.json').exists():
        raise ValueError('Use a fresh directory for a single run.')
    generate_and_score(args, argv, public, receipt)
    return args.out


@contextmanager
def dataset_log(args):
    """Capture library logs and the scoring subprocess, including native stderr."""
    path = args.out / 'logs' / f'{args.variant}_{args.dataset}.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    if sys.stdout is not sys.__stdout__ or sys.stderr is not sys.__stderr__:
        yield
        return
    with path.open('a') as stream:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(1), os.dup(2)]
        try:
            for fd in (1, 2):
                os.dup2(stream.fileno(), fd)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            for fd, original in enumerate(saved, 1):
                os.dup2(original, fd)
                os.close(original)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    datasets = args.dataset or CONFIG['datasets']
    validate(parser, args, datasets)
    if args.plan and args.evidence == 'retrieval':
        print(json.dumps(dict(wiki=str(wiki_index(args)), bm25_k=args.bm25_k,
                              top_k=args.retrieval_top_k, reranker=args.reranker,
                              datasets=datasets), default=str))
        if not args.checkpoint:
            return
    if args.retrieve_only:
        for task in datasets:
            rows, source = load_data(args, task)
            print(task, len(rows), source['retrieval'])
        return
    if needs_triples(args) and (args.prepare_only or (args.plan and args.evidence == 'gold')):
        if args.plan and args.checkpoint:
            resolve_runs(parser, args, CONFIG, datasets)
        return prepare_triples(args, datasets, loader=load_data)
    if args.prepare_only:
        for task in datasets:
            job = copy(args)
            job.dataset = task
            prepare_method(job, *load_data(job, task))
            print(task, job.representations)
        return
    if dispatch_batch(parser, args, CONFIG, argv):
        return

    with dataset_log(args):
        example = run_dataset(args, argv)
    if (args.out / 'summary.json').exists() or (args.out / 'completed.json').exists():
        baseline_cli.print_metric(f'{run_label(args)} {args.architecture}', args.dataset, args.out)
    if args.show_examples:
        print_examples(args.dataset, example, share.read_json(example / 'runtime_input.json'))


# Shared FCP pipeline for single questions, batch generation and online evaluation.
def _validate_answer_batch_wait(value):
    """Validate the maximum coalescing delay before any model is loaded."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('answer_batch_wait_ms must be a finite nonnegative number')
    return float(value)


async def _collect_answer_batch(queue, group, batch_size, wait_ms):
    """Collect ready records until full, end-of-input, or one fixed deadline.

    Inputs: bounded queue of record groups, its first group, size cap and delay.
    Outputs: a group and end-of-input flag. A new arrival never renews the deadline;
    zero delay drains only already-ready entries. The caller splits oversized
    groups returned by legacy batch extractors before answering.
    """
    deadline = time.perf_counter() + wait_ms / 1000
    group = list(group)
    while len(group) < batch_size:
        try:
            extra = queue.get_nowait()
        except asyncio.QueueEmpty:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                extra = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
        if extra is None:
            return group, True
        group.extend(extra)
    return group, False


class FCPPipeline(GenerationPipeline):
    """Generate FCP answers through one interface, using vLLM by default."""

    def __init__(self, model, tokenizer, eos_ids, *, backend='vllm', async_mode=False,
                 batch_size=128, extractor=None, extraction_batch_size=2048, reuse_triples=True,
                 answer_batch_wait_ms=20, extraction_max_num_batched_tokens=8192,
                 window=4096, decoding=DecodingOptions()):
        """Bind a shared answer engine and optional extractor to the FCP evidence policy."""
        super().__init__(model, tokenizer, eos_ids, backend=backend, async_mode=async_mode,
                         batch_size=batch_size, window=window, decoding=decoding)
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        self.answer_batch_wait_ms = _validate_answer_batch_wait(answer_batch_wait_ms)
        self.reuse_triples = reuse_triples
        self.extractor = extractor
        self.extraction_batch_size = extraction_batch_size
        self.extraction_max_num_batched_tokens = extraction_max_num_batched_tokens
        self.last_run_trace = []

    @classmethod
    def from_pretrained(cls, checkpoint, *, engine='vllm', async_mode=False,
                        batch_size=128, extractor_model=None, extraction_batch_size=2048, reuse_triples=True,
                        extraction_memory_utilization=0.90, answer_device=None,
                        extraction_device=None, answer_batch_wait_ms=20,
                        extraction_max_num_batched_tokens=8192, records=None,
                        window=4096, decoding=DecodingOptions(), **engine_options):
        """Load a local checkpoint with vLLM, or the explicit HF reference backend.

        Inputs: checkpoint directory; optional async vLLM mode and engine options
        such as gpu_memory_utilization, max_num_seqs or enforce_eager. reuse_triples
        defaults to True; False requires extractor_model and re-extracts every input.
        answer_batch_wait_ms caps two-stage answer coalescing (20 ms by default,
        zero disables waiting). Full batches and end-of-input flush immediately.
        Pass records after cache loading to omit the extractor when every record
        has cached triples. plan_resources reports required GPUs before scheduling.
        Device indices
        select GPUs within the current CUDA_VISIBLE_DEVICES allocation. Resolve Hub
        IDs with eval.share.resolve_model_directory before calling this method.
        Outputs: a reusable pipeline. Defaults are greedy BF16 decoding, seed 42,
        the original tokenizer and a 4096-token window.
        """
        if records is not None:
            plan = cls.plan_resources(records, reuse_triples=reuse_triples)
            if not plan['needs_extractor']:
                extractor_model = None
                if answer_device is None:
                    answer_device = 0
            elif extractor_model is None:
                raise ValueError('Missing triples require extractor_model')
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        if not reuse_triples and extractor_model is None:
            raise ValueError('reuse_triples=False requires extractor_model')
        answer_batch_wait_ms = _validate_answer_batch_wait(answer_batch_wait_ms)
        backend = engine
        for value in (batch_size, extraction_batch_size, extraction_max_num_batched_tokens):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Batch sizes must be positive integers')
        if extractor_model is not None and async_mode:
            raise ValueError('Two-stage concurrency uses resident workers, not async_mode')
        if extractor_model is not None:
            if answer_device is None and extraction_device is None:
                answer_device, extraction_device = 1, 0
            if answer_device is None or extraction_device is None:
                raise ValueError('Specify both stage devices, or leave both at the two-GPU defaults')
            if answer_device == extraction_device and (extraction_memory_utilization
                    + engine_options.get('gpu_memory_utilization', 0.90)) > 1:
                raise ValueError('Combined memory budgets exceed one shared GPU')
            # Validate allocation indices before loading either model.
            with select_cuda_device(answer_device):
                pass
            with select_cuda_device(extraction_device):
                pass
            # vLLM forward/graph state is process-global: isolate the two engines.
            # On exclusive-process GPUs, place the stages on distinct devices.
            os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '1'
            os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        model, tokenizer, eos_ids = cls._load_backend(
            checkpoint, backend, async_mode, batch_size, answer_device, engine_options, window, decoding)
        pipeline = cls(model, tokenizer, eos_ids, backend=backend, async_mode=async_mode,
                       window=window, decoding=decoding, batch_size=batch_size,
                       extraction_batch_size=extraction_batch_size, reuse_triples=reuse_triples,
                       answer_batch_wait_ms=answer_batch_wait_ms,
                       extraction_max_num_batched_tokens=extraction_max_num_batched_tokens)
        return pipeline._load_extractor(extractor_model, extraction_memory_utilization, extraction_device)

    @staticmethod
    def plan_resources(records, *, reuse_triples=True):
        """Inspect loaded records before scheduling; return cached/missing counts and GPUs.

        An explicit empty string is a completed extraction and uses raw fallback.
        Missing/None triples need extraction. This function does not allocate GPUs.
        """
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        cached = sum(isinstance(row.get('triples'), str) for row in records) if reuse_triples else 0
        missing = len(records) - cached
        return dict(records=len(records), cached=cached, missing=missing,
                    needs_extractor=bool(missing), required_gpus=2 if missing else 1)

    def _load_extractor(self, model, memory_fraction, device=None):
        """Attach the optional resident extractor; release the answer engine on failure."""
        if model is not None:
            from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
            try:
                self.extractor = QueryGuidedTripleExtractor(model).load_resident(
                    batch_size=self.extraction_batch_size, gpu_memory_utilization=memory_fraction,
                    max_num_batched_tokens=self.extraction_max_num_batched_tokens,
                    device=device)
            except BaseException:
                self.close()
                raise
        return self

    def _prepare_rows(self, records, budget):
        """Encode records using the shared FCP prompt/fallback policy; reject overflow."""
        if self._closed:
            raise RuntimeError('Pipeline is closed')
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 < budget < self.window:
            raise ValueError('max_new_tokens must be a positive integer below the window size')
        if not self.reuse_triples and self.extractor is None:
            raise ValueError('reuse_triples=False requires an extractor')
        records = [dict(row) for row in records]
        for row in records:
            if row.get('triples') is None:
                row.pop('triples', None)
        rows = [dict(row, _pipeline_triples_reused=row.get('_pipeline_triples_reused',
                                                        self.reuse_triples and 'triples' in row))
                for row in records]
        return prepare_inputs(rows, self.tokenizer, budget, self.window)

    def _format_result(self, prediction, row, budget, details):
        """Return answer text or prediction details with fallback and backend provenance."""
        if not details:
            return prediction['generated_text']
        result = dict(**prediction, fallback_to_raw=row.get('fallback_to_raw', False)
                    or not row.get('triples', '').strip(),
                    input_overflow_fallback=row['input_overflow_fallback'],
                    max_answer_tokens=budget, backend=self.backend,
                      reuse_triples=self.reuse_triples,
                      reused_triples=row.get('_pipeline_triples_reused', False))
        result['triples'] = row.get('triples', '')
        if '_pipeline_extraction' in row:
            result.update(extraction=row['_pipeline_extraction'],
                          extraction_recovered=row.get('extraction_recovered', False))
        return result

    def __call__(self, record, *, max_new_tokens=32, return_details=False):
        """Generate one answer from an extraction record; return text or optional details."""
        return self.generate_batch([record], max_new_tokens=max_new_tokens,
                                   return_details=return_details)[0]

    def generate_batch(self, records, *, max_new_tokens=32, return_details=False):
        """Generate a synchronous batch and return answers in input order."""
        if self.extractor is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._run_evidence_pipeline(records, max_new_tokens, return_details))
            raise RuntimeError('Use await pipeline.agenerate_batch(...) inside an event loop')
        rows = self._prepare_rows(records, max_new_tokens)
        predictions = self.generate_rows(rows, max_new_tokens)
        return [self._format_result(p, r, max_new_tokens, return_details)
                for p, r in zip(predictions, rows, strict=True)]

    async def agenerate(self, record, *, max_new_tokens=32, return_details=False):
        """Submit one request to AsyncLLM; cancellation aborts this request only.

        Inputs: an extraction record and answer budget. Outputs: text or details.
        Call concurrently on one event loop to allow vLLM continuous batching.
        Requires from_pretrained(..., async_mode=True).
        """
        if not self.async_mode:
            return (await self.agenerate_batch([record], max_new_tokens=max_new_tokens,
                                               return_details=return_details))[0]
        row = self._prepare_rows([record], max_new_tokens)[0]
        request_id = uuid.uuid4().hex
        self._active.add(request_id)
        try:
            final = None
            async for output in self.model.generate(dict(prompt_token_ids=row['ids']),
                                                    self._sampling_params(max_new_tokens),
                                                    request_id=request_id):
                final = output
            if final is None:
                raise RuntimeError('vLLM returned no answer')
            prediction = self._decode_output(final, row, max_new_tokens)
            return self._format_result(prediction, row, max_new_tokens, return_details)
        except BaseException as error:
            try:
                await self.model.abort(request_id)
            except Exception as abort_error:
                error.add_note(f'Failed to abort request {request_id}: {abort_error}')
            raise
        finally:
            self._active.discard(request_id)

    async def agenerate_batch(self, records, *, max_new_tokens=32, return_details=False,
                              max_concurrency=32):
        """Decode records concurrently, preserving order; cancel peers on batch failure."""
        if self.extractor is not None:
            return await self._run_evidence_pipeline(records, max_new_tokens, return_details)
        if not self.async_mode:
            return await asyncio.to_thread(self.generate_batch, records,
                                           max_new_tokens=max_new_tokens, return_details=return_details)
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError('max_concurrency must be a positive integer')
        if not self.async_mode:
            raise RuntimeError('Create the pipeline with async_mode=True first')
        semaphore = asyncio.Semaphore(max_concurrency)

        async def decode_record(record):
            """Decode one record while holding a slot in the bounded request queue."""
            async with semaphore:
                return await self.agenerate(record, max_new_tokens=max_new_tokens,
                                            return_details=return_details)

        tasks = [asyncio.create_task(decode_record(record)) for record in records]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_evidence_pipeline(self, records, budget, details):
        """Overlap bounded extraction and answer workers; preserve input ordering.

        Inputs: raw evidence and completion records or already-extracted records.
        Outputs: ordered answers. Raw extraction attempts remain in detailed results.
        Each resident model has one worker; a bounded queue provides backpressure.
        """
        from concurrent.futures import ThreadPoolExecutor
        if self._closed or self._active:
            raise RuntimeError('Pipeline is closed or already processing a batch')
        self._prepare_rows([], budget)
        rows = [dict(row, _pipeline_position=i) for i, row in enumerate(records)]
        for row in rows:
            if row.get('triples') is None:
                row.pop('triples', None)
            if not self.reuse_triples:
                for key in ('triples', 'fallback_to_raw', 'extraction_failed',
                            'extraction_recovered', 'extraction_failure_reasons',
                            'output_exhausted', '_pipeline_extraction'):
                    row.pop(key, None)
            # An explicitly cached empty result is a hit: use raw fallback without retry.
            row['_pipeline_triples_reused'] = self.reuse_triples and 'triples' in row
        if len({row['source_id'] for row in rows}) != len(rows):
            raise ValueError('Each evidence record must have a unique source_id')
        if not rows:
            return []
        queue = asyncio.Queue(maxsize=2)
        import threading
        from concurrent.futures import TimeoutError as FutureTimeout
        stop_extraction = threading.Event()
        loop = asyncio.get_running_loop()
        extraction_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fcp-extract')
        answer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fcp-answer')
        result = [None] * len(rows)
        self.last_run_trace = []
        active_id = uuid.uuid4().hex
        self._active.add(active_id)

        def extract_batch(group):
            """Extract only missing triples, retaining per-record attempts and provenance."""
            start = time.perf_counter()
            pending = [completion_extraction_input(row) for row in group if 'triples' not in row]
            if pending:
                extracted, attempts, mapping, seconds = self.extractor.extract_batch(pending)
                by_id = {}
                for row in extracted:
                    keys = mapping[row['source_id']]
                    row['_pipeline_extraction'] = dict(
                        chunk_ids=keys, attempts={key: attempts[key] for key in keys})
                    by_id[row['source_id']] = row
                group = [by_id.get(row['source_id'], row) for row in group]
            self.last_run_trace.append(dict(stage='extraction', start=start,
                                            end=time.perf_counter(), n=len(group)))
            return group

        def answer_batch(group):
            """Decode ready records through the same FCP preparation and backend helpers."""
            start = time.perf_counter()
            prepared = self._prepare_rows(group, budget)
            encoded = time.perf_counter()
            predictions = self._generate_rows(prepared, budget)
            decoded = time.perf_counter()
            values = [self._format_result(p, r, budget, details)
                      for p, r in zip(predictions, prepared)]
            self.last_run_trace.append(dict(stage='answer', start=start,
                                            end=time.perf_counter(), n=len(group),
                                            prepare_seconds=encoded-start,
                                            decode_seconds=decoded-encoded))
            return values

        def stream_extraction(pending):
            """Own the extraction engine on one thread and apply bounded backpressure."""
            grouped = hasattr(self.extractor, 'extract_ready_groups')
            method = self.extractor.extract_ready_groups if grouped else self.extractor.extract_stream
            stream = method(pending, stop_event=stop_extraction, trace=self.last_run_trace)
            try:
                for item in stream:
                    if stop_extraction.is_set():
                        break
                    group = item if grouped else [item]
                    for offset in range(0, len(group), self.batch_size):
                        if stop_extraction.is_set():
                            break
                        delivery = asyncio.run_coroutine_threadsafe(
                            queue.put(group[offset:offset + self.batch_size]), loop)
                        try:
                            while not stop_extraction.is_set():
                                try:
                                    delivery.result(timeout=0.05)
                                    break
                                except FutureTimeout:
                                    continue
                        finally:
                            if not delivery.done():
                                delivery.cancel()
            finally:
                stream.close()

        async def produce():
            """Stream ready records; retain batch support for external custom extractors."""
            if hasattr(self.extractor, 'extract_stream'):
                cached = [row for row in rows if 'triples' in row]
                for offset in range(0, len(cached), self.batch_size):
                    await queue.put(cached[offset:offset + self.batch_size])
                pending = [completion_extraction_input(row) for row in rows if 'triples' not in row]
                if pending:
                    await loop.run_in_executor(extraction_pool, partial(stream_extraction, pending))
            else:
                for offset in range(0, len(rows), self.extraction_batch_size):
                    group = rows[offset:offset + self.extraction_batch_size]
                    ready = await loop.run_in_executor(extraction_pool, partial(extract_batch, group))
                    for part in range(0, len(ready), self.batch_size):
                        await queue.put(ready[part:part + self.batch_size])
            await queue.put(None)

        async def consume():
            """Coalesce ready records briefly while extraction continues independently."""
            finished = False
            while not finished:
                group = await queue.get()
                if group is None:
                    break
                group, finished = await _collect_answer_batch(
                    queue, group, self.batch_size, self.answer_batch_wait_ms)
                for offset in range(0, len(group), self.batch_size):
                    chunk = group[offset:offset + self.batch_size]
                    answers = await loop.run_in_executor(answer_pool, partial(answer_batch, chunk))
                    for row, answer in zip(chunk, answers):
                        result[row['_pipeline_position']] = answer

        tasks = [asyncio.create_task(produce()), asyncio.create_task(consume())]
        try:
            await asyncio.gather(*tasks)
            if any(answer is None for answer in result):
                raise RuntimeError('The evidence pipeline dropped an answer')
            return result
        finally:
            stop_extraction.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Cancelling an asyncio future does not stop an in-flight GPU call.
            # Wait for both workers before allowing engine reuse or shutdown.
            extraction_pool.shutdown(wait=True, cancel_futures=True)
            answer_pool.shutdown(wait=True, cancel_futures=True)
            self._active.discard(active_id)


    def close(self):
        """Release the extractor and answer engine once all requests have finished."""
        if self._active:
            raise RuntimeError('Await or cancel active requests before closing the pipeline')
        try:
            if not self._closed and self.extractor is not None:
                self.extractor.close()
        finally:
            super().close()


if __name__ == '__main__':
    if '--online' in sys.argv[1:]:
        generate_benchmark_answers()
    else:
        main()
