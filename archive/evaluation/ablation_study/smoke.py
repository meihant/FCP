"""Run all three training entry points on tiny synthetic fixtures without downloads."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def main():
    """Build test resources, verify replacement invariants, train, and inspect checkpoints."""
    import torch
    import transformers
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import LlamaConfig, PreTrainedTokenizerFast
    import train_smollm2_ours as fcp
    from fcp_random_text import RandomTextPool
    from fcp_random_triple import RandomTriplePool
    from kllm_anonymization import EntitySpan, anonymize_text

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This smoke requires a BF16-capable GPU')
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    base = work / 'base'
    base.mkdir(exist_ok=True)
    code = Path(__file__).resolve().parent
    rows = [dict(text=f'{person} works in {city}.',
                 facts=f'[Start]{person}[Mid-SR]works in[Mid-RO]{city}[End]')
            for person, city in [('Ada', 'Paris'), ('Bob', 'Rome'), ('Cleo', 'Berlin'), ('Dave', 'Oslo')]]
    special = ['[UNK]', '[EOS]', '[PAD]'] + fcp.TRIPLE_SPECIAL_TOKENS + fcp.CHAT_SPECIAL_TOKENS
    raw = Tokenizer(BPE(unk_token='[UNK]'))
    raw.pre_tokenizer = ByteLevel(add_prefix_space=False)
    raw.decoder = ByteLevelDecoder()
    raw.train_from_iterator([fcp.build_user_content(r['facts']) + '\n' + r['text'] for r in rows],
        trainer=BpeTrainer(vocab_size=300, special_tokens=special,
                           initial_alphabet=ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]',
        eos_token='[EOS]', bos_token='[EOS]', pad_token='[PAD]',
        additional_special_tokens=fcp.TRIPLE_SPECIAL_TOKENS + fcp.CHAT_SPECIAL_TOKENS,
        model_max_length=512, chat_template=fcp.CHATML_TEMPLATE)
    tok.save_pretrained(base)
    LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=512, bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
        tie_word_embeddings=True).save_pretrained(base)
    corpus = work / 'corpus'
    corpus.mkdir(exist_ok=True)
    with gzip.open(corpus / 'train.jsonl.gz', 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')
    anonymized = work / 'anonymized.jsonl'
    with anonymized.open('w') as stream:
        for row in rows:
            person = row['text'].split()[0]
            text, _ = anonymize_text(row['text'], [EntitySpan(0, len(person), 'PERSON', person)])
            stream.write(json.dumps({'text': text}) + '\n')
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')

    def run(script, options):
        """Run a local entry point and fail immediately on an unsuccessful process."""
        subprocess.run([sys.executable, str(code / script), *map(str, options)],
                       check=True, env=env)

    run('prepare_fcp_random_text.py', ['--corpus', corpus, '--tokenizer', base,
        '--output', work / 'text.sqlite', '--min-documents', 0])
    run('prepare_fcp_random_triple.py', ['--text-pool', work / 'text.sqlite',
        '--tokenizer', base, '--output', work / 'triples.sqlite', '--min-documents', 0])
    checked = 0
    for pool_type, filename in [(RandomTextPool, 'text.sqlite'), (RandomTriplePool, 'triples.sqlite')]:
        pool = pool_type(work / filename)
        for row in rows:
            original = fcp.encode_facts_to_text_example(row, tok, 'facts', 'text', 512)

            def replacement(tokenizer, facts, text, count, seed):
                """Obtain a replacement with the same token budget from another document."""
                return pool.sample(tokenizer, text, facts, count, seed)[0]

            changed = fcp.encode_facts_to_text_example(row, tok, 'facts', 'text', 512,
                'random', 42, replacement_ids_fn=replacement)
            assert original['labels'] == changed['labels']
            assert original['attention_mask'] == changed['attention_mask']
            assert len(original['input_ids']) == len(changed['input_ids'])
            assert any(v != -100 for v in changed['labels'])
            for i, label in enumerate(changed['labels']):
                if label != -100:
                    assert changed['input_ids'][i] == original['input_ids'][i]
            checked += 1
        pool._db.close()

    results = {}
    for variant in ['random_text', 'random_triple', 'kllm']:
        output = work / variant
        options = ['--workdir', work, '--base_model', base,
                   '--data_file', anonymized if variant == 'kllm' else corpus,
                   '--output_dir', output, '--max_steps', 1, '--save_steps', 1,
                   '--logging_steps', 1, '--cutoff_len', 512,
                   '--per_device_train_batch_size', 1, '--gradient_accumulation_steps', 1,
                   '--dataloader_num_workers', 0, '--learning_rate', '5e-4', '--seed', 42]
        if variant != 'kllm':
            options += ['--prefix_mode', 'random', '--audit-examples', 2,
                        f'--{variant}_pool', work / ('text.sqlite' if variant == 'random_text' else 'triples.sqlite')]
        run(f'train_smollm2_{variant}.py', options)
        state = json.loads((output / 'checkpoint-1/trainer_state.json').read_text())
        losses = [r['loss'] for r in state['log_history'] if 'loss' in r]
        assert state['global_step'] == 1 and losses
        assert all(math.isfinite(v) and v > 0 for v in losses)
        assert (output / 'model.safetensors').is_file()
        assert (output / 'tokenizer.json').is_file()
        results[variant] = dict(global_step=1, finite_loss=True, saved_weights=True)
    report = dict(torch=torch.__version__, transformers=transformers.__version__,
                  replacement_invariant_checks=checked, variants=results,
                  full_pretraining_rerun=False, full_ner_tested=False)
    (work / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
