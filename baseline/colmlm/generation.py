"""Generate Co-LMLM benchmark answers with the shared evaluation workflow."""
import os
import sys
import json
import time
import importlib.util
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from eval import share

# Edit these settings and run without arguments, or supply the complete CLI instead.
CONFIG = dict(
    checkpoint=None, dataset="nq", out="results/colmlm/nq",
    vendor_src=None, annotator_model=None,  # Set both paths.
    retrieval_only=False, batch_size=32, max_new_tokens=32, temperature=0.0,
    top_p=1.0, top_k=-1, repetition_penalty=1.0, seed=42,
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


def generate_answer(generator, prompt, index):
    """Run upstream retrieval for one question, keeping injected facts out of the answer."""
    from baseline.colmlm.retrieval import get_visible_answer_tokens

    tok = generator.tokenizer
    prefix = tok.encode(prompt, add_special_tokens=True)
    if not 0 < len(prefix) <= 4096 - generator.max_content_tokens:
        raise ValueError('Co-LMLM prompt exceeds the evaluation window')

    # The upstream generator counts injected facts toward total context length.
    index.calls.clear()
    generator.index = index
    generator.generation_config.max_new_tokens = 4096 - len(prefix)
    try:
        result = generator.generate(prompt)
    finally:
        generator.index = None

    if result.token_ids[:len(prefix)] != prefix or len(result.token_ids) > 4096:
        raise ValueError('Unexpected Co-LMLM prefix or context overflow')
    raw = result.token_ids[len(prefix):]
    content = get_visible_answer_tokens(raw, tok, generator.ann_ids)
    hits = [event for event in index.calls if event]
    if len(content) > generator.max_content_tokens or len(hits) != result.num_retrievals:
        raise ValueError('Invalid answer length or retrieval count')
    if any(hit['metadata']['question_index_id'] != index.identity for event in hits for hit in event):
        raise ValueError('Cross-question retrieval')
    text = tok.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(answer=text, content_tokens=content, raw_generated_tokens=raw, retrieved=hits,
                num_retrievals=result.num_retrievals, failed_retrievals=result.failed_retrievals)


def load_official_system(checkpoint, vendor_src, annotator_model, *, budget=32, decoding=None):
    """Reuse the repository index builder and load the official Co-LMLM generator once."""
    activate_colmlm_dependency(vendor_src)
    os.environ['LIGER_KERNEL_IMPL_ROPE'] = 'nvidia-triton'
    import faiss
    import torch
    from transformers import GenerationConfig
    from lmlm.colmlm.checkpoint import load_retriever_checkpoint
    from lmlm.eval.hf_generate import _CappedRetrieverGenerator
    from lmlm.generate import RetrievalConfig
    from baseline.colmlm.retrieval import (
        OnlineAnnotator, OnlineSystem, build_golden_prompts,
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
            self.annotator = OnlineAnnotator(
                str(annotator_model), max_seq_length=4096, batch_size=32, device='cuda')
            tok = self.loaded.tokenizer
            sampling = {}
            if decoding.temperature > 0:
                sampling.update(temperature=decoding.temperature, top_p=decoding.top_p,
                                top_k=max(0, decoding.top_k))
            self.generator = _CappedRetrieverGenerator(
                model=self.loaded.model, tokenizer=tok, index=None, max_content_tokens=budget,
                generation_config=GenerationConfig(
                    do_sample=bool(sampling), repetition_penalty=decoding.repetition_penalty,
                    max_new_tokens=4096, use_cache=True, pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id, **sampling),
                retrieval_config=RetrievalConfig(
                    retrieval_top_k=1, similarity_threshold=0.7, max_retrievals=None))

        def run(self, contexts, completions, identities, retrieval_only=False):
            """Index the evidence per example, then run the official decoder on each prompt."""
            start = time.perf_counter()
            indexes, audits, times = self.prepare_indexes(contexts, identities)
            if retrieval_only:
                prompts = build_retrieval_only_prompts(completions)
                policy, usage = 'retrieval_only_query_v1', 'index_only'
            else:
                prompts = build_golden_prompts(contexts, completions)
                policy, usage = 'context_completion_context_index_v1', 'generation_and_index'
            before = time.perf_counter()
            answers = []
            for prompt, index, audit, source_id in zip(prompts, indexes, audits, identities, strict=True):
                if index.identity != source_id or audit['index_id'] != source_id:
                    raise ValueError('Co-LMLM index does not match the input')
                answers.append(generate_answer(self.generator, prompt, index))
                audit.update(prompt_policy=policy, generation_prompt_sha256=hash_prompt_text(prompt),
                             context_usage=usage)
            torch.cuda.synchronize()
            times['retrieval_injection_generation_seconds'] = time.perf_counter() - before
            times['seconds'] = time.perf_counter() - start
            return answers, audits, times

    return OfficialSystem()


def generate(args, task, rows):
    """Write visible answers, retrieval events and index provenance in dataset order."""
    if args.full_run and share.validate_prediction_resume(args, task, 'colmlm'):
        return
    system = load_official_system(args.checkpoint, args.vendor_src, args.annotator_model,
                                  budget=args.max_new_tokens, decoding=args.decoding)

    def predict(batch):
        identities = [task + ':' + r['source_id'] for r in batch]
        answers, audits, _ = system.run(
            [r['context'] for r in batch], [r['completion'] for r in batch],
            identities, retrieval_only=args.retrieval_only)
        return [dict(source_id=row['source_id'], generated_text=answer['answer'],
                     contextual=answer, index_audit=audit)
                for row, answer, audit in zip(batch, answers, audits, strict=True)]

    share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Select the upstream source, span annotator and retrieval policy."""
    parser = share.common_parser('colmlm', engines=())
    parser.set_defaults(backend='official_hf', window=4096)
    parser.add_argument('--vendor-src', type=Path, required=True)
    parser.add_argument('--annotator-model', type=Path, required=True)
    parser.add_argument('--retrieval-only', action='store_true')
    return parser


def main(argv=None):
    """Bind the generation and retrieval settings to one dataset release."""
    argv = share.configured_argv(CONFIG, argv)
    args = share.parse_generation_args(build_generation_parser(), argv)
    if args.plan:
        print(json.dumps(dict(required_gpus=1, method='colmlm')))
        return
    public, receipt = share.load_generation_data(args)
    settings = dict(retrieval_only=args.retrieval_only)
    if args.architecture or args.smoke:
        settings.update(annotator=share.get_model_identity(args.annotator_model),
                        vendor={str(p.relative_to(args.vendor_src)): share.hash_file(p)
                                for p in sorted(args.vendor_src.rglob('*.py'))})
    share.run_generation(args, argv, public, receipt, generate, settings)


if __name__ == '__main__':
    main()
