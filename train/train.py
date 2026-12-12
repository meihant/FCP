"""Complete FCP distributed training, checkpoint recovery and command-line workflow."""
import hashlib
import json
import os
from pathlib import Path
import sys
REPOSITORY = Path(__file__).resolve().parents[1]
if str(Path(__file__).resolve().parent) in sys.path:
    sys.path.remove(str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPOSITORY))
from train import preprocessing
import argparse
import bisect
import math
import pickle
import shutil
import time

class PackedShardReader:

    def __init__(self, chunks):
        """Init.

Inputs: chunks
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        self.chunks = chunks
        self.ends = []
        self.cached = None
        total = 0
        for c in chunks:
            total += c['packs']
            self.ends.append(total)

    def load_pack(self, index):
        """Load pack.

Inputs: index
Outputs: Return the computed result; invalid inputs raise an exception."""
        j = bisect.bisect_right(self.ends, index)
        if j != self.cached:
            c = self.chunks[j]
            with open(c['path'], 'rb') as f:
                f.seek(c['offset'])
                self.rows = pickle.load(f)
            assert len(self.rows) == c['packs']
            self.cached = j
        return self.rows[index - (self.ends[j - 1] if j else 0)]


class PackedTrainingBatches:
    """Prepare deterministic rank-local batches in the main process or a CPU worker."""

    def __init__(self, segment, start_step, rank, world_size, global_batch,
                 microbatch_size, pad_token_id, window, validator=None,
                 sample_indices=None):
        """Store immutable input selection without loading packs or consuming RNG.

        Inputs: segment manifest, next update, topology, collator settings and validator.
        Outputs: lazily initialized dataset with one item per optimizer update.
        """
        self.segment = segment
        self.first_update = max(0, start_step - segment['start_step'])
        self.ranges = preprocessing.get_distributed_step_ranges(
            segment['packs'], batch=global_batch, world=world_size)
        self.rank, self.world_size = rank, world_size
        self.microbatch_size = microbatch_size
        self.pad_token_id, self.window = pad_token_id, window
        self.validator, self.sample_indices = validator, sample_indices
        self.reader = self.collator = None

    def __len__(self):
        """Count remaining updates. Inputs: none. Outputs: number after the resume cursor."""
        return max(0, len(self.ranges) - self.first_update)

    def __getitem__(self, index):
        """Read, validate and collate one update without touching CUDA or model state.

        Inputs: relative update index, including deterministic uneven final batches.
        Outputs: CPU tensors and compact token/provenance counts in original rank order.
        """
        from lmlm.colmlm.dataset import LMLMDataCollator
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.reader is None:
            self.reader = PackedShardReader(self.segment['chunks'])
            self.collator = LMLMDataCollator(self.pad_token_id, self.window, 128,
                                           pad_to_multiple_of=128, padding_free=True)
        update = self.first_update + index
        lo, hi = self.ranges[update]
        indices = range(lo + self.rank, hi, self.world_size)
        selected = [self.reader.load_pack(self.sample_indices[i % len(self.sample_indices)]
                    if self.sample_indices is not None else i) for i in indices]
        if self.validator is not None:
            for sample in selected:
                self.validator(sample)
        n_micro = math.ceil(math.ceil((hi - lo) / self.world_size) / self.microbatch_size)
        batches = []
        for micro in range(n_micro):
            group = selected[micro * len(selected) // n_micro:(micro + 1) * len(selected) // n_micro]
            if not group:
                raise ValueError('Every rank must receive a nonempty microbatch')
            batches.append(self.collator([{k: v for k, v in sample.items()
                                          if not k.startswith('_')} for sample in group]))
        return dict(step=self.segment['start_step'] + update, batches=batches,
                    counts=[sum(sample[key] for sample in selected)
                            for key in ('_source_rows', '_source_tokens', '_training_tokens')],
                    local_input_tokens=sum(len(sample['input_ids']) for sample in selected),
                    local_question_tokens=sum(len(sample['question_input_ids']) for sample in selected),
                    min_pack_tokens=min(len(sample['input_ids']) for sample in selected),
                    max_pack_tokens=max(len(sample['input_ids']) for sample in selected))


def preserve_prepared_batch(batch):
    """Preserve worker output. Inputs: prepared CPU batch. Outputs: the unchanged batch."""
    return batch


def create_training_batch_loader(dataset, workers, seed, pin_memory):
    """Prefetch bounded CPU batches without changing model RNG or optimizer ordering.

    Inputs: deterministic dataset, zero/one worker, independent seed and pinning flag.
    Outputs: DataLoader yielding exactly the same batches in synchronous or prefetched mode.
    """
    import torch
    from torch.utils.data import DataLoader
    if workers not in (0, 1):
        raise ValueError('Use zero or one input worker per GPU')
    options = dict(batch_size=None, num_workers=workers, pin_memory=pin_memory,
                   collate_fn=preserve_prepared_batch,
                   generator=torch.Generator().manual_seed(seed))
    if workers:
        options.update(multiprocessing_context='spawn', prefetch_factor=1)
    return DataLoader(dataset, **options)


def training_requires_unused_parameter_detection(adapter):
    """Select DDP graph checks from the objective, without importing baseline code.

    Inputs: objective adapter with configure_training_objective.
    Outputs: true for contrastive training whose question pass omits the language head.
    """
    config = dict(modeling=dict(contrastive=dict(enabled=False, weight=0.0)))
    adapter.configure_training_objective(config)
    return bool(config['modeling']['contrastive']['enabled'])

def hash_training_state(model, optimizer, scheduler):
    """Hash training state.

Inputs: model, optimizer, scheduler
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    h = hashlib.sha256()

    def visit(x):
        """Visit.

Inputs: x
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        if isinstance(x, torch.Tensor):
            h.update(str((x.dtype, tuple(x.shape))).encode())
            h.update(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
        else:
            h.update(repr(x).encode())
    visit(model.state_dict())
    visit(optimizer.state_dict())
    visit(scheduler.state_dict())
    return h.hexdigest()

def build_training_configuration(method, total_steps, out, architecture=None, adapter=None):
    """Build training configuration.

Inputs: method, total_steps, out, architecture
Outputs: Return the computed result; invalid inputs raise an exception."""
    import pyrallis, yaml
    from lmlm.colmlm.config import LMLMConfig
    cfg = yaml.safe_load((preprocessing.VENDOR / 'lmlm/colmlm/configs/example_config.yaml').read_text())
    cfg['modeling']['contrastive'].update(enabled=False, weight=0.0)
    cfg['modeling']['model'].update(tokenizer_name_or_path=str(preprocessing.ROOT / 'tokenizer'), architecture_name_or_path=str(architecture or preprocessing.ROOT / 'architecture'), torch_dtype='bfloat16')
    adapter = adapter or sys.modules[__name__]
    adapter.configure_training_objective(cfg)
    cfg['data'].update(train_data_dir=str(preprocessing.ROOT / 'prepared'), val_data_dir=None, max_seq_length=preprocessing.WINDOW, num_workers=0)
    cfg['training'].update(per_device_train_batch_size=preprocessing.C['per_device_batch'], gradient_accumulation_steps=preprocessing.C['gradient_accumulation'], max_steps=total_steps, seed=preprocessing.C['seed'], save_total_limit=1, eval_strategy='no', logging_steps=50)
    cfg['optimizer'].update(learning_rate=preprocessing.C['learning_rate'], warmup_steps=preprocessing.C['warmup_steps'], weight_decay=preprocessing.C['weight_decay'], max_grad_norm=preprocessing.C['max_grad_norm'], adam_beta1=preprocessing.C['adam_betas'][0], adam_beta2=preprocessing.C['adam_betas'][1], adam_epsilon=preprocessing.C['adam_epsilon'], lr_scheduler_type='CONSTANT_WITH_WARMUP')
    cfg['training']['ddp_find_unused_parameters'] = training_requires_unused_parameter_detection(adapter)
    if not cfg['modeling']['contrastive']['enabled']:
        cfg['training']['use_q_grad_on_embeddings_only'] = False
    cfg['logging'].update(disable=True)
    cfg['output_dir'] = str(out)
    cfg['retrieval_metrics_eval'] = dict(enabled=False)
    cfg['full_eval_during_training'] = dict(enabled=False)
    return (pyrallis.decode(LMLMConfig, cfg), cfg)

def configure_capacity_probe(batch_size, steps):
    """Build benchmark-only batch settings without changing the training protocol.

    Inputs: positive per-device pack count and at least four measured updates.
    Outputs: independent batch overrides for one microbatch per optimizer update.
    """
    if batch_size < 1 or steps < 4:
        raise ValueError('Capacity probes require positive batch size and at least four updates')
    return dict(world_size=preprocessing.WORLD, per_device_batch=batch_size, gradient_accumulation=1,
                global_batch=batch_size * preprocessing.WORLD)


def configure_training_and_generation_cache(model):
    """Separate full-sequence training from autoregressive generation cache policy.

    Inputs: causal language model with model and generation configurations.
    Outputs: mutate configurations only; training disables KV caching, while
    generation enables it and retains the architecture's cache implementation.
    This also makes Gemma's inherited hybrid generation cache valid for saving.
    """
    model.config.use_cache = False
    model.generation_config.use_cache = True


def train_distributed_model(a, adapter=None):
    """Train on packed documents with exact checkpoint recovery and a smoke gate.

Inputs: a: parsed CLI settings, including method, architecture and smoke limits.
Outputs: No return value; write checkpoints and verified progress receipts from the main rank."""
    import numpy as np
    import torch
    import torch.distributed as dist
    import wandb
    from accelerate import Accelerator, DistributedDataParallelKwargs, DataLoaderConfiguration
    from accelerate.utils import set_seed, send_to_device
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
    from lmlm.colmlm.train import _build_model, _apply_liger_kernel_for_model
    from lmlm.colmlm.trainer import LMLMTrainer
    from lmlm.colmlm.dataset import LMLMDataCollator
    adapter = adapter or sys.modules[__name__]
    capacity = getattr(a, 'capacity_batch_size', None)
    if capacity:
        preprocessing.WORLD = int(os.environ.get('WORLD_SIZE', '1'))
        if preprocessing.WORLD < 1:
            raise ValueError('Capacity process count must be positive')
        preprocessing.C.update(configure_capacity_probe(capacity, a.capacity_steps))
        a.smoke = True
    acc = Accelerator(mixed_precision='bf16', dataloader_config=DataLoaderConfiguration(dispatch_batches=False), kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=training_requires_unused_parameter_detection(adapter))])
    assert acc.num_processes == preprocessing.WORLD
    architecture = Path(a.architecture_config).resolve() if a.architecture_config else None
    variant = 'architecture-' + preprocessing.hash_file(architecture)[:16] if architecture else None
    if architecture:
        preprocessing.C['model'] = str(architecture)
    smoke_root = preprocessing.ROOT / 'smoke' / variant if variant else preprocessing.ROOT / 'smoke'
    rank = acc.process_index
    wandb.init(mode='disabled')
    set_seed(preprocessing.C['seed'])
    if a.smoke:
        meta = preprocessing.read_json(preprocessing.ROOT / 'pilot' / a.method / '000/READY.json')
        assert meta['passed'] and meta['code'] == preprocessing.get_preprocessing_code_identity()
        data = dict(total_steps=3, segments=[dict(segment=0, start_step=0, end_step=3, packs=265, chunks=meta['chunks'][a.method])])
        out = smoke_root / a.method
        if capacity:
            data = dict(total_steps=a.capacity_steps, segments=[dict(segment=0, start_step=0,
                        end_step=a.capacity_steps, packs=a.capacity_steps * capacity * preprocessing.WORLD,
                        chunks=meta['chunks'][a.method])])
            out = smoke_root / 'capacity' / f'world-{preprocessing.WORLD}' / a.method / f'batch-{capacity}'
            if (out / 'CAPACITY_READY.json').exists():
                raise FileExistsError('Use a fresh capacity output or reuse its validated receipt: ' + str(out))
    else:
        gate = preprocessing.read_json(smoke_root / a.method / 'recovery/READY.json')
        assert gate['passed'] and gate['final'] and gate.get('resume_verified') and (gate['code'] == preprocessing.get_training_code_identity()) and (gate['hyperparameters'] == preprocessing.C)
        data = preprocessing.read_json(preprocessing.ROOT / a.method / 'READY.json')
        assert data['passed'] and data['code'] == preprocessing.get_preprocessing_code_identity() and (data['tokenizer'] == preprocessing.get_tokenizer_identity())
        out = preprocessing.CHECKPOINTS / variant / a.method if variant else preprocessing.CHECKPOINTS / a.method
    cfg, rawcfg = build_training_configuration(a.method, data['total_steps'], out, architecture, adapter)
    tok = AutoTokenizer.from_pretrained(preprocessing.ROOT / 'tokenizer', local_files_only=True)
    preprocessing.validate_training_special_tokens(tok)
    ck = out / 'recovery'
    resume = (ck / 'READY.json').exists()
    warm_start = (preprocessing.RUNTIME or {}).get('warm_start')
    warm_metadata = None
    if warm_start:
        from train.common.warm_start import validate_warm_start, make_warm_start_state
        warm_metadata = validate_warm_start(warm_start, preprocessing.C, data if not a.smoke else None)
    model_type = AutoConfig.from_pretrained(str(architecture or preprocessing.ROOT / 'architecture')).model_type
    _apply_liger_kernel_for_model(model_type)
    if resume:
        state = preprocessing.read_json(ck / 'READY.json')
        assert state['code'] == preprocessing.get_training_code_identity() and state['hyperparameters'] == preprocessing.C
        model = AutoModelForCausalLM.from_pretrained(ck, dtype=torch.bfloat16, attn_implementation='flash_attention_2')
    elif warm_start:
        model = AutoModelForCausalLM.from_pretrained(warm_start['path'], dtype=torch.bfloat16, attn_implementation='flash_attention_2')
        assert model.get_input_embeddings().num_embeddings == len(tok)
        state = make_warm_start_state(warm_start, warm_metadata, smoke=a.smoke)
    else:
        model = _build_model(cfg)
        model.resize_token_embeddings(len(tok))
        state = dict(step=0, records=0, source_tokens=0, training_tokens=0, completed_segments=0, seconds=0.0, jobs=[])
    model.config.eos_token_id = tok.eos_token_id
    model.config.max_position_embeddings = preprocessing.WINDOW
    configure_training_and_generation_cache(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    token_ids = adapter.training_auxiliary_token_ids(tok) if hasattr(adapter, 'training_auxiliary_token_ids') else (tok.eos_token_id,) * 3
    trainer = LMLMTrainer(cfg, model, tok, DataLoader([torch.tensor([1])] * preprocessing.WORLD, batch_size=1), None, acc, *token_ids)
    base = acc.unwrap_model(trainer.model)
    if resume:
        saved = torch.load(ck / 'state.pt', map_location='cpu', weights_only=False)
        trainer.optimizer.load_state_dict(saved['optimizer'])
        trainer.lr_scheduler.load_state_dict(saved['scheduler'])
        trainer.global_step = state['step']
        rng = saved['rng'][rank]
        torch.set_rng_state(rng['torch'])
        torch.cuda.set_rng_state(rng['cuda'])
        import random
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        if a.smoke:
            assert hash_training_state(base, trainer.optimizer, trainer.lr_scheduler) == state['state_hash']
            state['resume_verified'] = True
    elif warm_start:
        # The original constant schedule has already finished its warmup. Fresh
        # Adam moments are deliberate; do not import a later optimizer checkpoint.
        trainer.global_step = state['step']
        trainer.lr_scheduler.step(warm_metadata['step'])
        assert all(abs(group['lr'] - preprocessing.C['learning_rate']) < 1e-12
                   for group in trainer.optimizer.param_groups)
    if warm_start:
        assert state['warm_start'] == warm_start
    if not a.smoke:
        state['smoke_resume_verified'] = True
    if acc.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        preprocessing.write_json(out / 'config.json', rawcfg)
        preprocessing.write_json(out / 'hyperparameters.json', preprocessing.C)
    start_step = state['step']
    start = time.time()
    prior_seconds = state['seconds']
    job = os.environ.get('SLURM_JOB_ID', 'local')
    if job not in state['jobs']:
        state['jobs'].append(job)
    stop = a.stop_step or data['total_steps']
    allocation_deadline = float(os.environ.get('DOC8K_STOP_AT_UNIX', 'inf'))
    last_health = 0.0

    def save_training_checkpoint(permanent=False):
        """Persist model, optimizer, scheduler and all-rank random state atomically.

Inputs: permanent: whether to retain an additional token-budget checkpoint.
Outputs: No return value; synchronize ranks and update checkpoint receipts."""
        import random
        state.update(seconds=prior_seconds + time.time() - start, code=preprocessing.get_training_code_identity(), hyperparameters=preprocessing.C, final=state['step'] == data['total_steps'], passed=True, training_gpu_hours=preprocessing.WORLD * (prior_seconds + time.time() - start) / 3600)
        rng = [None] * preprocessing.WORLD
        dist.all_gather_object(rng, dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate(), numpy=np.random.get_state()))
        if a.smoke:
            state['state_hash'] = hash_training_state(base, trainer.optimizer, trainer.lr_scheduler)
        if acc.is_main_process:
            fresh = out / 'recovery.partial'
            fresh.mkdir(exist_ok=True)
            base.save_pretrained(fresh)
            tok.save_pretrained(fresh)
            torch.save(dict(optimizer=trainer.optimizer.state_dict(), scheduler=trainer.lr_scheduler.state_dict(), rng=rng), fresh / 'state.pt')
            preprocessing.write_json(fresh / 'READY.json', state)
            previous = out / 'recovery.previous'
            if previous.exists():
                shutil.rmtree(previous)
            if ck.exists():
                ck.rename(previous)
            fresh.rename(ck)
            if previous.exists():
                shutil.rmtree(previous)
            if permanent:
                dest = out / f"checkpoint-{state['completed_segments'] * 2}B"
                dest.mkdir(exist_ok=True)
                base.save_pretrained(dest)
                tok.save_pretrained(dest)
                preprocessing.write_json(dest / 'READY.json', state)
            preprocessing.write_json(out / 'progress.json', state)
        acc.wait_for_everyone()
    trainer.model.train()
    capacity_measurements = []
    if capacity:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for seg in data['segments']:
        if seg['end_step'] <= state['step']:
            continue
        packs = PackedShardReader(seg['chunks'])
        if capacity:
            # Reuse real dense packs; never substitute synthetic text or remove annotations.
            capacity_indices = sorted(range(packs.ends[-1]), key=lambda i: (
                len(packs.load_pack(i)['input_ids']) + len(packs.load_pack(i)['question_input_ids']),
                len(packs.load_pack(i)['fact_positions'])), reverse=True)[:32]
        sample_indices = capacity_indices if capacity else list(range(packs.ends[-1])) if a.smoke else None
        dataset = PackedTrainingBatches(seg, state['step'], rank, preprocessing.WORLD,
                    preprocessing.C['global_batch'], preprocessing.C['per_device_batch'],
                    tok.pad_token_id, preprocessing.WINDOW,
                    validator=getattr(adapter, 'validate_training_sample', None),
                    sample_indices=sample_indices)
        loader = create_training_batch_loader(dataset, a.input_workers,
                    preprocessing.C['seed'] + rank, pin_memory=True)
        iterator = iter(loader)
        for _ in range(len(dataset)):
            if capacity:
                torch.cuda.synchronize()
            step_started = time.monotonic()
            prepared = next(iterator)
            assert prepared['step'] == state['step']
            batches = send_to_device(prepared['batches'], acc.device, non_blocking=True)
            metrics = trainer._train_accumulation_window(batches)
            trainer.global_step += 1
            state['step'] += 1
            for k in ['ntp_loss', 'contrastive_loss', 'combined_loss', 'grad_norm']:
                assert math.isfinite(float(metrics[k])), (k, metrics[k])
            params = {str(p.dtype) for p in base.parameters() if p.requires_grad}
            moments = {str(v.dtype) for s in trainer.optimizer.state.values() for k, v in s.items() if k in ('exp_avg', 'exp_avg_sq')}
            assert params == moments == {'torch.bfloat16'}, (params, moments)
            if capacity:
                torch.cuda.synchronize()
                duration = torch.tensor(time.monotonic() - step_started, device=acc.device)
                dist.all_reduce(duration, op=dist.ReduceOp.MAX)
                capacity_measurements.append(dict(step=state['step'], seconds=float(duration),
                    local_input_tokens=prepared['local_input_tokens'],
                    local_question_tokens=prepared['local_question_tokens'],
                    min_pack_tokens=prepared['min_pack_tokens'],
                    max_pack_tokens=prepared['max_pack_tokens']))
            state['healthy_training_seconds'] = state.get('healthy_training_seconds', 0.0) + time.monotonic() - step_started
            gate_due = not a.smoke and acc.is_main_process and (state['healthy_training_seconds'] >= 7200) and (not state.get('two_hour_checkpoint_verified'))
            counts = torch.tensor(prepared['counts'] + [int(not a.smoke and time.time() >= allocation_deadline), int(gate_due)], device=acc.device, dtype=torch.long)
            dist.all_reduce(counts)
            allocation_stop = bool(counts[3].item())
            gate_checkpoint = bool(counts[4].item())
            if gate_checkpoint:
                state['two_hour_checkpoint_verified'] = True
            for k, v in zip(['records', 'source_tokens', 'training_tokens'], counts.tolist()):
                state[k] += v
            boundary = state['step'] == seg['end_step']
            if boundary:
                state['completed_segments'] = seg['segment'] + 1
                if not a.smoke:
                    for name in ['records', 'source_tokens', 'training_tokens']:
                        assert state[name] == sum((s[name] for s in data['segments'][:state['completed_segments']])), name
            if acc.is_main_process and (state['step'] <= 3 or state['step'] % 50 == 0 or boundary):
                elapsed = time.time() - start
                telemetry = dict(step=state['step'], elapsed_seconds=elapsed, estimated_remaining_seconds=elapsed * (data['total_steps'] - state['step']) / max(1, state['step'] - start_step), **{k: float(v) for k, v in metrics.items()}, learning_rate=trainer.optimizer.param_groups[0]['lr'], **{k: state[k] for k in ['records', 'source_tokens', 'training_tokens']})
                with (out / 'metrics.jsonl').open('a') as f:
                    f.write(json.dumps(telemetry) + '\n')
                print('TRAIN', a.method, telemetry, flush=True)
            if capacity and state['step'] >= stop:
                free, total_memory = torch.cuda.mem_get_info()
                local = dict(rank=rank, gpu=torch.cuda.get_device_name(),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                             free_bytes=free, total_bytes=total_memory, updates=capacity_measurements)
                all_ranks = [None] * preprocessing.WORLD
                dist.all_gather_object(all_ranks, local)
                if acc.is_main_process:
                    measured = capacity_measurements[3:]
                    seconds = sum(row['seconds'] for row in measured)
                    tokens = sum(row['local_input_tokens'] for item in all_ranks for row in item['updates'][3:])
                    preprocessing.write_json(out / 'CAPACITY_READY.json', dict(passed=True,
                        benchmark_only=True, batch_size=capacity, world_size=preprocessing.WORLD, input_workers=a.input_workers,
                        warmup_updates=3, measured_updates=len(measured), seconds=seconds,
                        input_tokens=tokens, input_tokens_per_second=tokens / seconds,
                        ranks=all_ranks, code=preprocessing.get_training_code_identity(),
                        tokenizer=preprocessing.get_tokenizer_identity(), method=a.method,
                        architecture_sha256=preprocessing.hash_file(architecture or preprocessing.ROOT / 'architecture/config.json'),
                        sample_policy='32 densest real pilot packs by input and question token count, cycled across ranks'))
                acc.wait_for_everyone()
                dist.destroy_process_group()
                return
            if not capacity and (boundary or state['step'] % preprocessing.C['save_steps'] == 0 or state['step'] >= stop or gate_checkpoint or allocation_stop):
                state['allocation_stop'] = allocation_stop
                save_training_checkpoint(permanent=boundary)
            if not a.smoke and acc.is_main_process and (time.time() - last_health >= 60 or gate_checkpoint or allocation_stop or (state['step'] >= stop)):
                preprocessing.write_json(out / 'health.json', dict(method=a.method, model=preprocessing.C['model'], job_id=job, step=state['step'], healthy_training_seconds=state['healthy_training_seconds'], updated_unix=time.time(), finite=True, smoke_resume_verified=state['smoke_resume_verified'], two_hour_checkpoint_verified=state.get('two_hour_checkpoint_verified', False), final=state.get('final', False), code=preprocessing.get_training_code_identity()))
                last_health = time.time()
            if state['step'] >= stop or allocation_stop:
                return

def train_from_command_line(method='fcp', adapter=None):
    """Configure and invoke the distributed training workflow selected by its entrypoint.

Inputs: method: registered representation whose objective and prepared corpus will be used.
Outputs: No return value; run dependency preflight or smoke-gated distributed training."""
    parser = argparse.ArgumentParser(description=f'{method}: distributed document-restored 8k training')
    parser.add_argument('--method', choices=[method], default=method)
    parser.add_argument('--runtime-config', type=Path, help='Pinned runtime for an existing prepared corpus')
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--checkpoint-root', type=Path)
    parser.add_argument('--architecture-config')
    parser.add_argument('--smoke', '--pilot', dest='smoke', action='store_true')
    parser.add_argument('--stop-step', '--max-steps', dest='stop_step', type=int)
    parser.add_argument('--check-imports', action='store_true', help='CPU dependency/config preflight, not a GPU smoke')
    parser.add_argument('--input-workers', type=int, choices=(0, 1), default=1,
                        help='CPU prefetch workers per GPU; zero gives identical synchronous batches')
    parser.add_argument('--capacity-batch-size', type=int, help='Benchmark only: packs per GPU in one forward/backward update')
    parser.add_argument('--capacity-steps', type=int, default=10, help='Benchmark updates including three warmup updates')
    args = parser.parse_args()
    if args.capacity_batch_size is not None:
        configure_capacity_probe(args.capacity_batch_size, args.capacity_steps)
        if args.stop_step or args.smoke or args.check_imports:
            parser.error('Capacity probes cannot be mixed with training, smoke, or import-check modes')
    if args.runtime_config:
        preprocessing.verify_pinned_runtime(args.runtime_config)
    else:
        if args.data_dir is None or args.checkpoint_root is None:
            parser.error('Provide --runtime-config or both --data-dir and --checkpoint-root')
        os.environ.pop('FCP_RUNTIME_CONFIG', None)
        os.environ['DOC8K_ROOT'] = str(args.data_dir.resolve())
        os.environ['FCP_CHECKPOINT_ROOT'] = str(args.checkpoint_root.resolve())
    preprocessing.configure_training_paths()
    print('PUBLIC_TRAIN_ENTRY', dict(method=method, engine=str(Path(__file__).resolve()), root=str(preprocessing.ROOT), runtime=str(args.runtime_config)), flush=True)
    if args.check_imports:
        from lmlm.colmlm.trainer import LMLMTrainer
        from lmlm.colmlm.dataset import LMLMDataCollator
        from lmlm.colmlm.train import _build_model, _apply_liger_kernel_for_model
        import lmlm.colmlm.trainer as backend
        assert Path(backend.__file__).resolve().is_relative_to(preprocessing.VENDOR)
        cfg, _ = build_training_configuration(method, 3, preprocessing.CHECKPOINTS / method, Path(args.architecture_config) if args.architecture_config else None, adapter)
        assert cfg.data.max_seq_length == 8192
        print('PUBLIC_CPU_IMPORTS_PASSED', method, flush=True)
        return
    train_distributed_model(args, adapter)


def configure_training_objective(configuration):
    """Select causal reconstruction loss for FCP's masked-prefix samples.

    Inputs: mutable backend configuration with the shared causal objective.
    Outputs: no return value; reject a configuration that changes reconstruction loss.
    """
    if configuration['modeling']['contrastive']['enabled']:
        raise ValueError('FCP requires the causal reconstruction objective')


def validate_training_sample(sample):
    """Verify FCP trains only on the reconstructed passage and document ending.

    Inputs: one packed sample containing input IDs and masked target labels.
    Outputs: no return value; raise if targets differ from text or retrieval masks appear.
    """
    ids, labels = sample['input_ids'], sample['labels']
    if len(ids) != len(labels) or not any(label != -100 for label in labels[1:]):
        raise ValueError('FCP sample has no aligned reconstruction targets')
    if any(label != -100 and label != token for token, label in zip(ids, labels)):
        raise ValueError('FCP reconstruction labels must match their passage tokens')
    if any(sample['fact_start_label_mask']) or any(sample['answer_content_mask']):
        raise ValueError('FCP reconstruction must not contain retrieval-loss targets')


def train_fcp_model():
    """Train FCP reconstruction examples through the shared distributed optimizer.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    os.environ.pop('FCP_CORPUS_ADAPTER', None)
    os.environ.pop('FCP_STRUCTURAL_TOKENS', None)
    train_from_command_line('fcp')

if __name__ == '__main__':
    train_fcp_model()
