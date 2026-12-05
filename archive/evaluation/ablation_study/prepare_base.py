"""Download pinned anonymous architecture and tokenizer files without model weights."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eval.resources import MODEL_REVISIONS


def main():
    """Materialize the 1.7B configuration/tokenizer needed by all three trainers."""
    from huggingface_hub import snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repo = 'anonymous-review-0/FCP-1.7B'
    snapshot_download(repo, revision=MODEL_REVISIONS[repo], local_dir=args.output,
                      allow_patterns=['config.json', 'generation_config.json', 'tokenizer.json',
                                      'tokenizer_config.json', 'special_tokens_map.json',
                                      'chat_template.jinja', 'vocab.json', 'merges.txt'])
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json']:
        if not (args.output / name).is_file():
            raise FileNotFoundError(name)
    (args.output / 'base_source.json').write_text(json.dumps({
        'repo': repo, 'revision': MODEL_REVISIONS[repo],
        'weights_downloaded': False, 'initialization': 'AutoModelForCausalLM.from_config'
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
