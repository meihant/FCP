#!/usr/bin/env python3
"""Train randomly initialized SmolLM2-360M FCP on eight GPUs, with exact resume.

Example: torchrun --standalone --nproc_per_node=8 train/train.py \
    --data-dir /data/fcp8k --output-dir /checkpoints/fcp8k
"""
import argparse
import bisect
import contextlib
import json
import math
import os
import pickle
import random
import time
from pathlib import Path

from preprocessing import read, save, sha
from _packing import step_ranges

HYPERPARAMETERS = dict(seed=42, model='SmolLM2-360M', initialization='random',
    window=8192, world_size=8, global_batch=128, per_device_batch=2,
    gradient_accumulation=8, learning_rate=5e-4, warmup_steps=2000,
    scheduler='constant_with_warmup', adam_betas=[0.9, 0.95], adam_epsilon=1e-8,
    weight_decay=0.01, max_grad_norm=1.0, parameter_dtype='bfloat16',
    adam_moment_dtype='bfloat16', save_steps=1000)


class Packs:
    """Load one 1000-document block at a time, never the entire corpus."""
    def __init__(self, root, chunks):
        self.root, self.chunks = root, chunks
        self.ends, self.cached, total = [], None, 0
        for chunk in chunks:
            total += chunk['packs']
            self.ends.append(total)

    def get(self, index):
        block = bisect.bisect_right(self.ends, index)
        if block != self.cached:
            chunk = self.chunks[block]
            with (self.root / chunk['path']).open('rb') as f:
                f.seek(chunk['offset'])
                self.rows = pickle.load(f)
            assert len(self.rows) == chunk['packs']
            self.cached = block
        return self.rows[index - (self.ends[block - 1] if block else 0)]


def collate(rows, device):
    """Flatten packs with an explicit independent attention segment per fragment.

    cu_seq_lens is passed explicitly: a single long fragment must not make the
    model treat two neighbouring packs as a single causal context.
    """
    import torch
    ids, labels, positions, cumulative = [], [], [], [0]
    for row in rows:
        assert len(row['input_ids']) == len(row['labels']) == sum(row['seq_lengths']) <= 8192
        offset = 0
        for length in row['seq_lengths']:
            assert length > 1 and row['labels'][offset] == -100
            positions.extend(range(length))
            cumulative.append(cumulative[-1] + length)
            offset += length
        ids.extend(row['input_ids'])
        labels.extend(row['labels'])
    lens = [b-a for a, b in zip(cumulative, cumulative[1:])]
    cu = torch.tensor(cumulative, dtype=torch.int32, device=device)
    return dict(input_ids=torch.tensor([ids], dtype=torch.long, device=device),
                labels=torch.tensor([labels], dtype=torch.long, device=device),
                position_ids=torch.tensor([positions], dtype=torch.long, device=device),
                cu_seq_lens_q=cu, cu_seq_lens_k=cu,
                max_length_q=max(lens), max_length_k=max(lens), use_cache=False)


def main(args):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_llama

    cfg = dict(HYPERPARAMETERS)
    if args.architecture_config:
        cfg['model'] = str(args.architecture_config.resolve())
    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    assert world == cfg['world_size'], 'Use exactly eight GPU processes'
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', device_id=torch.device('cuda', local))
    device = torch.device('cuda', local)
    set_seed(cfg['seed'])
    root, out = args.data_dir.resolve(), args.output_dir.resolve()
    manifest_path = root / ('PILOT_READY.json' if args.pilot else 'READY.json')
    manifest = read(manifest_path)
    assert manifest['passed'] and manifest['method'] == 'fcp'
    assert manifest['pilot'] == args.pilot and manifest['protocol']['window'] == cfg['window']
    identity = dict(manifest_sha256=sha(manifest_path), hyperparameters=cfg,
                    trainer_sha256=sha(Path(__file__)),
                    tokenizer_sha256={name:sha(root / manifest['tokenizer'] / name) for name in
                                      ['tokenizer.json','tokenizer_config.json']},
                    architecture_sha256=sha(args.architecture_config if args.architecture_config else root / manifest['architecture'] / 'config.json'))
    # Each rank verifies a disjoint subset; no training starts on changed blocks.
    for i, (name, digest) in enumerate(manifest['payload_sha256'].items()):
        if i % world == rank:
            assert sha(root / name) == digest, f'Packed data checksum mismatch: {name}'
    dist.barrier()
    tokenizer = AutoTokenizer.from_pretrained(root / manifest['tokenizer'], local_files_only=True)
    assert identity['tokenizer_sha256'] == manifest['tokenizer_sha256'], 'Token IDs require the exact cached tokenizer'
    apply_liger_kernel_to_llama(cross_entropy=False, fused_linear_cross_entropy=False)
    recovery = out / 'recovery'
    if (out / 'recovery.previous').exists() and not recovery.exists():
        recovery = out / 'recovery.previous'
    resume = (recovery / 'READY.json').exists()
    if resume:
        state = read(recovery / 'READY.json')
        assert state['identity'] == identity, 'Resume data/code/hyperparameters changed'
        base = AutoModelForCausalLM.from_pretrained(recovery, dtype=torch.bfloat16,
                                                   attn_implementation='flash_attention_2')
    else:
        arch = AutoConfig.from_pretrained(args.architecture_config if args.architecture_config else root / manifest['architecture'], local_files_only=True)
        assert arch.model_type == 'llama'
        arch.max_position_embeddings = cfg['window']
        arch.eos_token_id = tokenizer.eos_token_id
        arch.pad_token_id = tokenizer.pad_token_id
        arch._attn_implementation = 'flash_attention_2'
        base = AutoModelForCausalLM.from_config(arch, dtype=torch.bfloat16)
        base.resize_token_embeddings(len(tokenizer))
        state = dict(step=0, source_rows=0, source_tokens=0, training_tokens=0, identity=identity)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    base.to(device)
    if args.pilot and not resume:
        # Exercise the actual attention backend at full context and prove that
        # changing one packed document cannot affect the next document.
        base.eval()
        with torch.no_grad():
            ids = [tokenizer.encode('a', add_special_tokens=False)[0]] * 8192
            batch = collate([dict(input_ids=ids, labels=[-100]+ids[1:], seq_lengths=[8192])], device)
            batch.pop('labels')
            hidden = base.model(**batch).last_hidden_state
            assert torch.isfinite(hidden).all(), 'Full 8192-token forward failed'
            del hidden, batch
            row = dict(input_ids=ids[:64], labels=[-100]+ids[1:32]+[-100]+ids[33:64], seq_lengths=[32, 32])
            batch = collate([row], device); batch.pop('labels')
            before = base.model(**batch).last_hidden_state[:, 32:].clone()
            batch['input_ids'][:, :32] = tokenizer.encode('b', add_special_tokens=False)[0]
            after = base.model(**batch).last_hidden_state[:, 32:]
            torch.testing.assert_close(before, after, rtol=0, atol=1e-4)
            del before, after, batch
        base.train()
        state['full_context_and_attention_isolation_verified'] = True
        if rank == 0:
            print('Verified 8192-token attention and packed-document isolation', flush=True)

    class FusedFCP(torch.nn.Module):
        def __init__(self, causal_lm):
            super().__init__()
            self.causal_lm = causal_lm
            self.ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction='mean')

        def forward(self, labels, **inputs):
            hidden = self.causal_lm.model(**inputs).last_hidden_state
            # No [tokens, vocabulary] logits matrix at 8k context.
            return self.ce(self.causal_lm.lm_head.weight,
                           hidden[:, :-1].contiguous().view(-1, hidden.shape[-1]),
                           labels[:, 1:].contiguous().view(-1))

    model = DistributedDataParallel(FusedFCP(base), device_ids=[local])
    no_decay = ['bias', 'LayerNorm.weight', 'layer_norm.weight']
    named = [(n, p) for n, p in base.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        dict(params=[p for n, p in named if not any(s in n for s in no_decay)], weight_decay=cfg['weight_decay']),
        dict(params=[p for n, p in named if any(s in n for s in no_decay)], weight_decay=0.0),
    ], lr=cfg['learning_rate'], betas=tuple(cfg['adam_betas']), eps=cfg['adam_epsilon'], fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(step / cfg['warmup_steps'], 1.0))
    if resume:
        saved = torch.load(recovery / 'state.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        rng = saved['rng'][rank]
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state(rng['cuda'])
        state['resumed_from_step'] = state['step']
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        save(out / 'hyperparameters.json', cfg)
    dist.barrier()
    packs = Packs(root, manifest['chunks'])
    ranges = step_ranges(manifest['packs'], cfg['global_batch'], world)
    stop = min(args.max_steps or len(ranges), len(ranges))
    model.train()

    def checkpoint():
        import shutil
        rngs = [None] * world
        dist.all_gather_object(rngs, dict(python=random.getstate(), numpy=np.random.get_state(),
                                         torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        if rank == 0:
            temp = out / 'recovery.partial'
            temp.mkdir(exist_ok=True)
            base.save_pretrained(temp); tokenizer.save_pretrained(temp)
            torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=rngs), temp / 'state.pt')
            save(temp / 'READY.json', dict(state, final=state['step'] == len(ranges)))
            previous, current = out / 'recovery.previous', out / 'recovery'
            # Only remove this run's explicitly owned previous recovery folder.
            if current.exists():
                if previous.exists(): shutil.rmtree(previous)
                current.rename(previous)
            temp.rename(current)
            save(out / 'progress.json', state)
        dist.barrier()

    start_time = time.monotonic()
    for step, (lo, hi) in enumerate(ranges):
        if step < state['step']:
            continue
        if step >= stop:
            break
        rows = [packs.get(i) for i in range(lo + rank, hi, world)]
        # The final partial batch still covers each source row once. Balance
        # nonempty microbatches so all eight ranks synchronize the same count.
        n_micro = math.ceil(math.ceil((hi-lo) / world) / cfg['per_device_batch'])
        batches = [collate(rows[i*len(rows)//n_micro:(i+1)*len(rows)//n_micro], device) for i in range(n_micro)]
        token_counts = [int(b['labels'][:, 1:].ne(-100).sum()) for b in batches]
        denominator = torch.tensor(sum(token_counts), device=device, dtype=torch.long)
        dist.all_reduce(denominator)
        assert denominator > 0
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for i, batch in enumerate(batches):
            with (model.no_sync() if i + 1 < n_micro else contextlib.nullcontext()):
                loss = model(**batch)
                assert torch.isfinite(loss), 'Nonfinite loss'
                # DDP averages gradients; normalize over GLOBAL supervised tokens.
                (loss * token_counts[i] * world / denominator).backward()
                loss_sum += loss.detach() * token_counts[i]
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'], error_if_nonfinite=True)
        optimizer.step(); scheduler.step()
        assert {p.dtype for p in base.parameters()} == {torch.bfloat16}
        assert {v.dtype for s in optimizer.state.values() for k, v in s.items()
                if k in ('exp_avg', 'exp_avg_sq')} == {torch.bfloat16}
        counts = torch.tensor([sum(r['source_rows'] for r in rows), sum(r['source_tokens'] for r in rows),
                               sum(len(r['input_ids']) for r in rows)], device=device, dtype=torch.long)
        dist.all_reduce(counts); dist.all_reduce(loss_sum)
        state['step'] = step + 1
        for name, value in zip(['source_rows', 'source_tokens', 'training_tokens'], counts.tolist()):
            state[name] += value
        if rank == 0 and (state['step'] <= 3 or state['step'] % 50 == 0 or state['step'] == stop):
            metrics = dict(step=state['step'], loss=float(loss_sum / denominator), grad_norm=float(grad),
                           lr=optimizer.param_groups[0]['lr'], source_tokens=state['source_tokens'],
                           elapsed_seconds=time.monotonic() - start_time)
            print(json.dumps(metrics), flush=True)
            with (out / 'metrics.jsonl').open('a') as f: f.write(json.dumps(metrics) + '\n')
        if state['step'] == len(ranges):
            assert state['source_rows'] == manifest['source_rows']
            assert state['source_tokens'] == manifest['source_tokens']
        if state['step'] % cfg['save_steps'] == 0 or state['step'] == stop:
            checkpoint()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--architecture-config', type=Path, help='Optional local SmolLM2 135M/1.7B config.json; reuse the cached tokenizer and packs unchanged')
    parser.add_argument('--pilot', action='store_true', help='Explicitly allow PILOT_READY.json')
    parser.add_argument('--max-steps', type=int, help='Stop at this absolute step and save; rerunning resumes automatically')
    main(parser.parse_args())
