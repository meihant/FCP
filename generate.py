"""Generate freely with an FCP Hugging Face checkpoint or local model directory."""
import argparse
from pathlib import Path
from fcp_inference import FCPPipeline
from fcp_resources import model_revision


def main():
    """Load the requested checkpoint and generate from a prompt or factual evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, help='Anonymous HF model ID or local directory')
    parser.add_argument('--revision', default=None, help='Pin a Hugging Face model revision')
    parser.add_argument('--prompt', required=True)
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument('--context-file', type=Path)
    evidence.add_argument('--triples-file', type=Path)
    parser.add_argument('--reconstruct', action='store_true', help='Reconstruct evidence instead of answering a question')
    parser.add_argument('--extractor-model', default='Qwen/Qwen3-8B')
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--device-map', default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--temperature', type=float, default=0.0)
    args = parser.parse_args()
    args.revision = model_revision(args.model, args.revision)
    if args.reconstruct and not (args.context_file or args.triples_file):
        parser.error('--reconstruct requires evidence')
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error('Generation length must be positive and temperature nonnegative')
    from transformers import set_seed
    set_seed(args.seed)
    pipeline = FCPPipeline.from_pretrained(args.model, revision=args.revision,
        device_map=args.device_map, torch_dtype='auto', extractor_model=args.extractor_model)
    kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=args.temperature > 0)
    if args.temperature > 0:
        kwargs['temperature'] = args.temperature
    print(pipeline([{'role': 'user', 'content': args.prompt}],
        context=args.context_file.read_text() if args.context_file else None,
        triples=args.triples_file.read_text() if args.triples_file else None,
        completion='' if args.reconstruct else None, **kwargs))


if __name__ == '__main__':
    main()
