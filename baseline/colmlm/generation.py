"""Generate Co-LMLM benchmark answers with the shared evaluation workflow."""
import importlib.util
import os
import sys
import time
from copy import copy
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import share
from eval.baseline_cli import build_parser, dispatch_batch, print_examples, resolve_runs
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from baseline.colmlm.annotations import (
    annotation_folder, prepare_annotations, read_annotations, vendor_identity,
)


CONFIG = dict(
    checkpoint=os.getenv("MODEL"),  # Use the models root for a list or one full 20B checkpoint.
    out=os.getenv("OUT"),           # Optional for standard checkpoints.
    vendor_src=os.getenv("FCP_COLMLM_SRC"),  # Official Co-LMLM src directory.
    annotator_model=os.getenv("COLMLM_ANNOTATOR_MODEL"),
    representations=os.getenv("COLMLM_ANNOTATION_CACHE"),  # Shared fact spans, no vectors.
    retrieval_only=False,  # True keeps evidence in the index only.

    architectures=[
        # "smollm135m",
        "smollm360m",
        # "smollm17b",  # SmolLM2-1.7B
        # "gemma1b",    # Gemma-3-1B
    ],
    show_examples=False,
    datasets=["nq", "squad", "triviaqa", "hotpotqa", "2wikimultihopqa"],

    window=8192,             # Total decoder context including injected facts.
    batch_size=128,          # Group questions for indexing and vLLM decoding.
    max_new_tokens=32,       # Visible tokens only.
    temperature=0.0,
    top_p=1.0,
    top_k=-1,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    seed=42,
    local_files_only=True,
)


def prepare_generation_dependencies(vendor_src):
    """Activate upstream imports while preserving a caller's common module.

    Inputs: the pinned Co-LMLM src directory.
    Outputs: its resolved path; the upstream pyrallis registration API is
    available even when a generation launcher already imported common.py.
    """
    vendor_src = Path(vendor_src).resolve()
    if not (vendor_src / 'lmlm').is_dir() or not (vendor_src / 'common.py').is_file():
        raise FileNotFoundError(vendor_src)
    path = str(vendor_src)
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)
    common = sys.modules.get('common')
    if common is not None and not hasattr(common, 'register_pyrallis_encoders'):
        spec = importlib.util.spec_from_file_location(
            '_colmlm_dependency_common', vendor_src / 'common.py')
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        common.register_pyrallis_encoders = upstream.register_pyrallis_encoders
    return vendor_src


def activate_colmlm_dependency(vendor_src):
    """Activate colmlm dependency.

Inputs: vendor_src
Outputs: Return the computed result; invalid inputs raise an exception."""
    work = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
    nltk_data = Path(os.environ.setdefault('NLTK_DATA', str(work / 'cache/nltk')))
    nltk_data.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('LMLM_PROJECT_DIR', str(work / 'runtime'))
    return prepare_generation_dependencies(vendor_src)


def load_annotator(vendor_src, annotator_model):
    """Load the upstream MLM span annotator without loading an answer model."""
    activate_colmlm_dependency(vendor_src)
    os.environ['LIGER_KERNEL_IMPL_ROPE'] = 'nvidia-triton'
    from baseline.colmlm.retrieval import OnlineAnnotator
    return OnlineAnnotator(str(annotator_model), max_seq_length=4096, batch_size=32, device='cuda')


def add_frequency_penalty(generator, penalty):
    """Adjust only visible answer tokens, leaving the official retrieval loop intact."""
    from baseline.colmlm.retrieval import get_visible_answer_tokens
    original = generator.model.generate

    def adjust(input_ids, scores):
        """Subtract the per-token count penalty before upstream masking and stopping."""
        tokens = get_visible_answer_tokens(input_ids[0, generator._prompt_len:].tolist(),
                                           generator.tokenizer, generator.ann_ids)
        if tokens:
            scores[0].scatter_add_(0, input_ids.new_tensor(tokens), scores.new_full((len(tokens),), -penalty))
        return scores

    def generate_segment(**kwargs):
        """Attach the processor to the current decoder segment only."""
        kwargs['logits_processor'].insert(0, adjust)
        return original(**kwargs)

    generator.model.generate = generate_segment


def generate_answer(generator, prompt, index, window=4096):
    """Run upstream retrieval for one question, keeping injected facts out of the answer."""
    from baseline.colmlm.retrieval import get_visible_answer_tokens

    tok = generator.tokenizer
    prefix = tok.encode(prompt, add_special_tokens=True)
    if not 0 < len(prefix) <= window - generator.max_content_tokens:
        raise ValueError('Co-LMLM prompt exceeds the evaluation window')

    # The upstream generator counts injected facts toward total context length.
    index.calls.clear()
    generator.index = index
    generator.generation_config.max_new_tokens = window - len(prefix)
    try:
        result = generator.generate(prompt)
    finally:
        generator.index = None

    if result.token_ids[:len(prefix)] != prefix or len(result.token_ids) > window:
        raise ValueError('Unexpected Co-LMLM prefix or context overflow')
    raw = result.token_ids[len(prefix):]
    content = get_visible_answer_tokens(raw, tok, generator.ann_ids)
    hits = [event for event in index.calls if event]
    if (len(content) > generator.max_content_tokens or len(hits) != result.num_retrievals
            or len(index.calls) - len(hits) != result.failed_retrievals):
        raise ValueError('Invalid answer length or retrieval count')
    if any(hit['metadata']['question_index_id'] != index.identity for event in hits for hit in event):
        raise ValueError('Cross-question retrieval')
    text = tok.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(answer=text, content_tokens=content, raw_generated_tokens=raw, retrieved=hits,
                retrieval_success=[bool(event) for event in index.calls],
                num_retrievals=result.num_retrievals, failed_retrievals=result.failed_retrievals)


def load_official_system(checkpoint, vendor_src, annotator_model, *, budget=32, decoding=None, window=4096,
                         answer_engine=None):
    """Reuse the repository index builder and load the official Co-LMLM generator once."""
    activate_colmlm_dependency(vendor_src)
    os.environ['LIGER_KERNEL_IMPL_ROPE'] = 'nvidia-triton'
    import faiss
    import torch
    from transformers import GenerationConfig
    from lmlm.colmlm.checkpoint import load_retriever_checkpoint
    from lmlm.generate import RetrievalConfig
    from baseline.colmlm.retrieval import (
        OnlineSystem, ResumingRetrieverGenerator, build_golden_prompts,
        build_retrieval_only_prompts, hash_prompt_text,
    )

    decoding = decoding or share.DecodingOptions()
    faiss.omp_set_num_threads(1)
    torch.set_num_threads(1)
    torch.manual_seed(decoding.seed)

    class OfficialSystem(OnlineSystem):
        """Inherit only the existing per-question annotation and index construction."""

        def __init__(self):
            self.loaded = load_retriever_checkpoint(
                str(checkpoint), torch_dtype=torch.bfloat16, device='cuda',
                attn_implementation='flash_attention_2')
            self.loaded.model.config.use_cache = True
            if window > self.loaded.model.config.max_position_embeddings:
                raise ValueError('Decoder window exceeds the Co-LMLM checkpoint context length')
            self.annotator = load_annotator(vendor_src, annotator_model) if annotator_model else None
            if answer_engine is not None:
                return
            tok = self.loaded.tokenizer
            sampling = {}
            if decoding.temperature > 0:
                sampling.update(temperature=decoding.temperature, top_p=decoding.top_p,
                                top_k=max(0, decoding.top_k))
            self.generator = ResumingRetrieverGenerator(
                model=self.loaded.model, tokenizer=tok, index=None, max_content_tokens=budget,
                generation_config=GenerationConfig(
                    do_sample=bool(sampling), repetition_penalty=decoding.repetition_penalty,
                    max_new_tokens=window, use_cache=True, pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id, **sampling),
                retrieval_config=RetrievalConfig(
                    retrieval_top_k=1, similarity_threshold=0.7, max_retrievals=None))

            if decoding.frequency_penalty:
                add_frequency_penalty(self.generator, decoding.frequency_penalty)

        def run(self, contexts, completions, identities, retrieval_only=False, annotated=None):
            """Index the evidence per example, then run the official decoder on each prompt."""
            start = time.perf_counter()
            indexes, audits, times = self.prepare_indexes(contexts, identities, annotated)
            if retrieval_only:
                prompts = build_retrieval_only_prompts(completions)
                policy, usage = 'retrieval_only_query_v1', 'index_only'
            else:
                prompts = build_golden_prompts(contexts, completions)
                policy, usage = 'context_completion_context_index_v1', 'generation_and_index'
            before = time.perf_counter()
            for prompt, index, audit, source_id in zip(prompts, indexes, audits, identities, strict=True):
                if index.identity != source_id or audit['index_id'] != source_id:
                    raise ValueError('Co-LMLM index does not match the input')
                audit.update(prompt_policy=policy, generation_prompt_sha256=hash_prompt_text(prompt),
                             context_usage=usage)
            if answer_engine is not None:
                from baseline.colmlm.vllm_decoder import generate_batch
                answers = generate_batch(answer_engine, self.loaded, prompts, indexes, budget)
            else:
                answers = [generate_answer(self.generator, prompt, index, window)
                           for prompt, index in zip(prompts, indexes, strict=True)]
            torch.cuda.synchronize()
            times['retrieval_injection_generation_seconds'] = time.perf_counter() - before
            times['seconds'] = time.perf_counter() - start
            return answers, audits, times

    return OfficialSystem()


def generate(args, task, rows):
    """Write visible answers, retrieval events and index provenance in dataset order."""
    if args.full_run and share.validate_prediction_resume(args, task, 'colmlm'):
        return

    def predict(batch):
        identities = [task + ':' + r['source_id'] for r in batch]
        answers, audits, _ = system.run(
            [r['context'] for r in batch], [r['completion'] for r in batch],
            identities, retrieval_only=args.retrieval_only,
            annotated=[r['annotated_text'] for r in batch] if args.representations else None)
        return [dict(source_id=row['source_id'], generated_text=answer['answer'],
                     contextual=answer, index_audit=audit)
                for row, answer, audit in zip(batch, answers, audits, strict=True)]

    from contextlib import nullcontext
    # Reserve device memory for the annotator and retrieval encoder.
    if args.backend == "vllm":
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    engine = nullcontext() if args.backend == 'official_hf' else share.GenerationPipeline.from_pretrained(
        args.checkpoint, engine='vllm', batch_size=args.batch_size, window=args.window,
        decoding=args.decoding, gpu_memory_utilization=0.55)
    with engine as answer_engine:
        system = load_official_system(
            args.checkpoint, args.vendor_src, None if args.representations else args.annotator_model,
            budget=args.max_new_tokens, decoding=args.decoding, window=args.window,
            answer_engine=answer_engine)
        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Use shared model and dataset options alongside the upstream retrieval inputs."""
    parser = build_parser('colmlm', CONFIG)
    parser.add_argument('--vendor-src', type=Path, default=CONFIG['vendor_src'] or None)
    parser.add_argument('--annotator-model', type=Path, default=CONFIG['annotator_model'] or None)
    parser.add_argument('--representations', '--annotation-cache', type=Path,
                        default=CONFIG['representations'] or None)
    parser.add_argument('--retrieval-only', action='store_true', default=CONFIG['retrieval_only'])
    parser.add_argument('--prepare-only', action='store_true', help='Cache spans without loading a retriever')
    parser.add_argument('--smoke', action='store_true', help='Run the Co-LMLM scoring preflight')
    return parser


def main(argv=None, *, predictor=None):
    """Plan, annotate or run the selected architectures using the official Co-LMLM backend."""
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    args.local_files_only = args.local_files_only or CONFIG['local_files_only']
    datasets = args.dataset or CONFIG['datasets']
    if not datasets or len(set(datasets)) != len(datasets):
        parser.error('Select distinct supported datasets.')
    if args.smoke and 'factscore' in datasets:
        parser.error('--smoke requires a QA dataset. FActScore uses all 500 topics.')
    for name in ('vendor_src', 'annotator_model', 'representations'):
        path = getattr(args, name)
        if path:
            setattr(args, name, path.expanduser())
    if args.plan or args.prepare_only:
        if args.plan and args.checkpoint and not args.prepare_only:
            checkpoints, out = resolve_runs(parser, args, CONFIG, datasets)
            print(f'Output: {out}', file=sys.stderr)
            for name, path in checkpoints.items():
                print(f'{name}: {path}', file=sys.stderr)
        if not args.plan and not args.representations:
            parser.error('Set COLMLM_ANNOTATION_CACHE or pass --annotation-cache for --prepare-only.')
        return prepare_annotations(args, datasets, load_annotator)

    if not args.vendor_src:
        parser.error('Set FCP_COLMLM_SRC or pass --vendor-src.')
    if not (args.annotator_model or args.representations):
        parser.error('Pass --annotator-model or reuse --annotation-cache.')
    if not args.representations and len(args.architecture or CONFIG['architectures']) > 1:
        checkpoints, args.out = resolve_runs(parser, args, CONFIG, datasets)
        if len(checkpoints) > 1:
            args.representations = args.out / 'annotations'
            prepare_annotations(copy(args), datasets, load_annotator)
    if dispatch_batch(parser, args, CONFIG):
        return

    # The QA smoke subset requires QA IDs and aliases. Keep the shared batch preflight.
    if args.dataset == 'factscore':
        args.skip_smoke = True
    public, receipt = share.load_generation_data(args)
    settings = dict(retrieval_only=args.retrieval_only, vendor=vendor_identity(args.vendor_src))
    if args.representations:
        args.representations = annotation_folder(args.representations, args.dataset)
        if not (args.representations / 'READY.json').is_file():
            parser.error(f'{args.dataset}: missing Co-LMLM annotations. Run --prepare-only first.')
        rows = build_runtime_records(public, receipt['completion_version'])
        texts = read_annotations(args.representations, args, rows, receipt)
        annotations = {row['source_id']: text for row, text in zip(rows, texts, strict=True)}
    else:
        settings['annotator'] = share.get_model_identity(args.annotator_model)

    def attach_annotations(worker, records, data):
        """Join cached spans by source ID after the shared smoke subset selection."""
        return [dict(row, annotated_text=annotations[row['source_id']]) for row in records]

    share.run_generation(args, argv, public, receipt, predictor or generate, settings,
                         prepare=attach_annotations if args.representations else None)
    if args.show_examples and not args.smoke:
        rows = build_runtime_records(public[:1], receipt['completion_version'])
        print_examples(args.dataset, args.out, rows)


if __name__ == '__main__':
    main()
