"""FCP-RandomText entrypoint: original trainer, only facts token replacement differs."""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from fcp_random_text import RandomTextPool


def main():
    """Run train smollm2 random text using explicit command-line inputs."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--random_text_pool', type=Path, required=True)
    ap.add_argument('--audit-examples', type=int, default=32)
    own, remaining = ap.parse_known_args()
    if own.audit_examples < 1:
        raise ValueError('audit-examples must be positive')
    sys.argv = [sys.argv[0]] + remaining
    import train_smollm2_ours as base
    args = base.parse_args()
    assert args.prefix_mode == 'random', 'RandomText reuses the exact random-prefix span replacement path'
    pool_manifest = json.loads(own.random_text_pool.with_suffix('.manifest.json').read_text())
    tokenizer_path = Path(args.base_model) / 'tokenizer.json'
    assert hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() == pool_manifest['tokenizer_sha256']
    assert hashlib.sha256(own.random_text_pool.read_bytes()).hexdigest() == pool_manifest['pool_sha256']
    pool = RandomTextPool(own.random_text_pool)
    original_encoder = base.encode_facts_to_text_example

    def replace(tokenizer, facts, text, count, seed):
        """Return exactly the requested number of donor-prefix token IDs."""
        ids, _ = pool.sample(tokenizer, text, facts, count, seed)
        return ids

    def encode(*a, **kw):
        """Apply the original encoder with the donor replacement callback."""
        return original_encoder(*a, **kw, replacement_ids_fn=replace)

    # Both dataset classes resolve this module-level function when encoding.
    base.encode_facts_to_text_example = encode
    if base.is_main_process():
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        tokenizer = base.build_tokenizer(args.base_model, output)
        examples = []
        for path in base.list_jsonl_files(Path(args.data_file))[:1]:
            with base.open_jsonl(path) as f:
                for raw in f:
                    row = json.loads(raw)
                    if not row.get('facts') or not row.get('text'):
                        continue
                    audit = []
                    def audit_replace(tok, facts, text, count, seed):
                        """Collect donor provenance while replacing the original facts span."""
                        ids, info = pool.sample(tok, text, facts, count, seed)
                        audit.append(info)
                        return ids
                    old = original_encoder(row, tokenizer, args.facts_field, args.text_field,
                                           args.cutoff_len, 'random', args.random_prefix_seed)
                    new = original_encoder(row, tokenizer, args.facts_field, args.text_field,
                                           args.cutoff_len, 'random', args.random_prefix_seed,
                                           replacement_ids_fn=audit_replace)
                    assert old['labels'] == new['labels'], 'Completion or loss mask changed'
                    assert len(old['input_ids']) == len(new['input_ids'])
                    assert new['attention_mask'] == old['attention_mask']
                    assert any(t != -100 for t in new['labels']), 'All-masked example in preflight'
                    for pos, label in enumerate(new['labels']):
                        if label != -100:
                            assert old['input_ids'][pos] == new['input_ids'][pos]
                    examples.append(dict(target_text=row['text'], **audit[0]))
                    if len(examples) == own.audit_examples:
                        break
        assert len(examples) == own.audit_examples
        code_paths = [Path(__file__), Path(base.__file__), Path(__file__).parent / 'fcp_random_text.py']
        provenance = dict(method='FCP-RandomText', initialization='from_config; no pretrained weights',
                          args=vars(args), pool=str(own.random_text_pool), pool_sha256=pool_manifest['pool_sha256'],
                          code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
                          budget='9756 steps x 512 examples = 4,995,072 examples; same nominal ~2B original-text budget as previous FCP-random, not an exact count of total input tokens',
                          sampling_policy='other_document_only_with_replacement_v2: uniform donor choice from frozen training-corpus pool, excluding normalized identical target only; repeats allowed; no minimum donor length or substring/character filters; exact token-length matching',
                          invariants='Same sequence lengths, completion IDs, loss masks and wrapper; only facts positions replaced')
        (output / 'random_text_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
        (output / 'random_text_examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2) + '\n')
        print(f'RANDOM_TEXT_AUDIT_PASSED: {len(examples)} examples, completion IDs and loss masks unchanged', flush=True)
    base.main()
    if base.is_main_process():
        state = json.loads((Path(args.output_dir) / ('checkpoint-' + str(args.max_steps)) / 'trainer_state.json').read_text())
        assert state['global_step'] == args.max_steps
        losses = [r['loss'] for r in state['log_history'] if 'loss' in r]
        assert losses and all(math.isfinite(x) and x > 0 for x in losses)
        (Path(args.output_dir) / 'random_text_success.json').write_text(
            json.dumps(dict(global_step=state['global_step'], finite_logged_losses=len(losses)), indent=2) + '\n')


if __name__ == '__main__':
    main()
