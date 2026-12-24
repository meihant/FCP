"""Shared data loading, prompt preparation, answer engines and benchmark I/O."""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
import math
from dataclasses import dataclass, asdict
import os
import platform
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from eval.device_placement import select_cuda_device
from eval.evaluation import rescore_predictions
from train.preprocessing import build_reconstruction_prompt

EVALUATION_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = EVALUATION_ROOT.parent


def resolve_model_directory(model, *, cache_dir):
    """Use local model files or download a Hub snapshot into the selected cache.

    Inputs: local directory or Hub model ID, and an explicit download-cache path.
    Outputs: resolved local directory containing model and tokenizer files.
    """
    local = Path(model).expanduser()
    if local.is_dir():
        return local.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(model), cache_dir=cache_dir)).resolve()


def read_json(path):
    """Read json.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt', encoding='utf-8') as f:
        return json.load(f)

def write_json(path, value):
    """Write json.

Inputs: path, value
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)

def hash_file(path):
    """Hash file.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    hash_json = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 ** 2), b''):
            hash_json.update(block)
    return hash_json.hexdigest()

def hash_json(value):
    """Hash json.

Inputs: value
Outputs: Return the computed result; invalid inputs raise an exception."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def get_evaluation_code_identity():
    """Get evaluation code identity.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Return the computed result; invalid inputs raise an exception."""
    return {str(p.relative_to(SHARED_ROOT)): hash_file(p) for p in sorted(list(EVALUATION_ROOT.rglob('*.py')) + list((SHARED_ROOT / 'baseline').rglob('*.py')) + list((SHARED_ROOT / 'train').rglob('*.py')) + [SHARED_ROOT / 'inference.py', EVALUATION_ROOT / 'factoid_qa_eval/protocol.json', EVALUATION_ROOT / 'factoid_qa_eval/defaults.json'])}


def read_json_lines(path):
    """Read json lines.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt', encoding='utf-8') as f:
        return [json.loads(s) for s in f if s.strip()]


def load_runtime_records(task, path=None):
    """Load runtime records.

Inputs: task, path
Outputs: Return the computed result; invalid inputs raise an exception."""
    if path is None:
        raise ValueError('Pass a runtime input file or use load_generation_data for a pinned dataset')
    rows = read_json(path)
    assert rows and len(rows) == len({r['source_id'] for r in rows})
    assert all((r['completion'].strip() and 'The answer to the question' not in r['completion'] for r in rows))
    return rows


def encode_prompt(tokenizer, row, prompt, budget, window):
    """Encode one prompt without truncation and reserve space for the answer."""
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    if not 0 < len(ids) <= window - budget:
        raise AssertionError((row['source_id'], 'input overflow: no truncation or item dropping'))
    return dict(row, ids=ids, input_overflow_fallback=False)


# Benchmark resume checks

def validate_prediction_resume(args, task, method):
    """Validate prediction resume.

Inputs: args, task, method
Outputs: Return the computed result; invalid inputs raise an exception."""
    cp = args.checkpoint
    signature = dict(
        backend=getattr(args, 'backend', 'hf'), protocol='evidence_generation_v2', task=task,
        method=method, checkpoint=str(cp), configuration={p.name: hash_file(p) for p in cp.glob('*.json')},
        weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in cp.glob('*.safetensors')},
        data=hash_file(args.data), runtime=get_evaluation_code_identity(), batch=getattr(args, 'batch_size', 32),
        dtype='bfloat16', greedy=getattr(args, 'temperature', 0) == 0, use_cache=True, answer_tokens=getattr(args, 'answer_budget', MAX_ANSWER_TOKENS),
        frozen_plan=hash_file(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json'))
    if hasattr(args, 'decoding'):
        signature.update(decoding=asdict(args.decoding), window=args.window)
    signature.update(getattr(args, 'resume_settings', {}))
    path = args.out / 'signature.json'
    if path.exists():
        assert read_json(path) == signature, 'Resume signature changed'
    else:
        write_json(path, signature)
    done = args.out / 'completed.json'
    if done.exists():
        receipt = read_json(done)
        assert receipt['passed'] and receipt['predictions_sha256'] == hash_file(args.out / 'predictions.jsonl')
        result = rescore_predictions(task, read_json_lines(args.out / 'predictions.jsonl'), load_runtime_records(task, args.data))
        assert result['n'] == receipt['n'] and result['correct'] == receipt['correct']
        print('ALREADY_COMPLETE', task, method, flush=True)
        return True
    return False

def load_prediction_batch(out, offset, group):
    """Load prediction batch.

Inputs: out, offset, group
Outputs: Return the computed result; invalid inputs raise an exception."""
    path = out / 'chunks' / f'{offset:06d}.json'
    if not path.exists():
        return None
    record = read_json(path)
    assert record['source_ids'] == [r['source_id'] for r in group]
    assert [r['source_id'] for r in record['predictions']] == record['source_ids']
    return record

def save_prediction_batch(out, offset, group, predictions, timing):
    """Save prediction batch.

Inputs: out, offset, group, predictions, timing
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    write_json(out / 'chunks' / f'{offset:06d}.json', dict(source_ids=[r['source_id'] for r in group], predictions=predictions, timing=timing))


# HF reference path used by historical experiments

MAX_ANSWER_TOKENS = int(os.environ.get('EVAL_ANSWER_TOKENS', '32'))
if MAX_ANSWER_TOKENS not in (16, 32):
    raise ValueError('EVAL_ANSWER_TOKENS must be 16 or 32')


def get_runtime_versions(*, query_device=True):
    """Record runtime versions, optionally inspecting the current CUDA device.

    Inputs: query_device=False avoids creating a parent CUDA context when vLLM
    owns the GPU in a child process. Outputs: version and optional device metadata.
    """
    import torch
    result = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda)
    if query_device:
        result.update(gpu=torch.cuda.get_device_name(),
                      total_device_bytes=torch.cuda.get_device_properties(0).total_memory)
    for name in ['transformers', 'tokenizers', 'flash-attn', 'safetensors', 'vllm']:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result

def load_generation_model(path):
    """Load generation model.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from safetensors import safe_open
    path = Path(path)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side='left')
    if tok.pad_token_id is None:
        assert tok.eos_token_id is not None
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map={'': 'cuda'}).eval()
    pending = {n: p for n, p in model.named_parameters() if n.endswith(('A_log', 'dt_bias'))}
    restored = {}
    for weight in sorted(path.glob('*.safetensors')):
        with safe_open(weight, framework='pt', device='cpu') as tensors:
            for name in set(tensors.keys()) & set(pending):
                value = tensors.get_tensor(name)
                pending.pop(name).data = value.to(device='cuda', dtype=torch.float32)
                restored[name] = str(value.dtype)
    assert not pending, ('Missing checkpoint dynamics parameters', list(pending))
    model.config.use_cache = False
    eos_ids = set()
    for value in [tok.eos_token_id, model.config.eos_token_id, model.generation_config.eos_token_id]:
        if value is not None:
            eos_ids.update(value if isinstance(value, list) else [value])
    assert eos_ids
    return (model, tok, eos_ids, restored)

def generate_cached_answers(model, tok, eos, rows, budget=10):
    """Generate cached answers.

Inputs: model, tok, eos, rows, budget
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    if not rows:
        return []
    device = next(model.parameters()).device
    sequences = [list(r['ids']) for r in rows]
    assert all(sequences) and budget > 0
    width = max(map(len, sequences))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(s)) + s for s in sequences], device=device)
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in sequences], device=device)
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    generated = [[] for _ in rows]
    stops = ['max_new_tokens'] * len(rows)
    active = [True] * len(rows)
    cache = None
    model.config.use_cache = True
    model.generation_config.use_cache = True
    with torch.inference_mode():
        for step in range(budget):
            output = model(input_ids=ids, attention_mask=mask, position_ids=positions, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values
            assert cache is not None, 'Model did not return KV cache'
            logits = output.logits[:, -1, :].float()
            assert torch.isfinite(logits).all(), 'Nonfinite next-token logits'
            tokens = logits.argmax(-1)
            for i, t in enumerate(tokens.tolist()):
                if not active[i]:
                    continue
                generated[i].append(t)
                if t in eos:
                    active[i] = False
                    stops[i] = 'eos'
            if not any(active) or step + 1 == budget:
                break
            ids = tokens[:, None]
            positions = mask.sum(-1, keepdim=True)
            mask = torch.cat([mask, torch.ones_like(ids)], dim=-1)
    return [dict(generated_token_ids=g, generated_text=tok.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=False), stop=s) for g, s in zip(generated, stops)]

def _verify_state(model, tok, eos, rows):
    """Verify state.

Inputs: model, tok, eos, rows
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    dtype = next(model.parameters()).dtype
    assert dtype == torch.bfloat16
    backend = model.config._attn_implementation
    tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    parameter_dtypes = {n: p.dtype for n, p in model.named_parameters()}
    buffer_dtypes = {n: b.dtype for n, b in model.named_buffers()}
    forward = model.forward
    sequences = [list(r['ids']) for r in rows]
    chosen = sorted(set([0, len(rows) - 1]))
    audit = dict(passed=True, checks=0, all_finite=True, max_absolute_difference=0.0, argmax_mismatches=0, reference='FP32 math SDPA uncached, unpadded full prefixes', rtol=0.0001, atol=0.0001, checked_rows=chosen, batch=len(rows))

    def checked_forward(*args, **kwargs):
        """Checked forward.

Inputs: *args, **kwargs
Outputs: Return the computed result; invalid inputs raise an exception."""
        out = forward(*args, **kwargs)
        assert kwargs['use_cache'] and out.past_key_values is not None
        logits = out.logits[:, -1, :].float()
        assert torch.isfinite(logits).all()
        for i in chosen:
            ids = torch.tensor([sequences[i]], device=logits.device)
            ref = forward(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=torch.arange(ids.shape[1], device=ids.device)[None, :], use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            assert torch.isfinite(ref).all()
            delta = float((logits[i] - ref).abs().max())
            audit['checks'] += 1
            audit['max_absolute_difference'] = max(audit['max_absolute_difference'], delta)
            audit['argmax_mismatches'] += int(logits[i].argmax() != ref.argmax())
            assert torch.allclose(logits[i], ref, rtol=0.0001, atol=0.0001), audit
        for seq, t in zip(sequences, logits.argmax(-1).tolist()):
            seq.append(t)
        return out
    try:
        model.float()
        model.set_attn_implementation('sdpa')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model.forward = checked_forward
        with sdpa_kernel(SDPBackend.MATH):
            generate_cached_answers(model, tok, eos, rows, budget=MAX_ANSWER_TOKENS)
        assert audit['checks'] > 0
    finally:
        model.forward = forward
        for n, p in model.named_parameters():
            p.data = p.data.to(dtype=parameter_dtypes[n])
        for n, b in model.named_buffers():
            b.data = b.data.to(dtype=buffer_dtypes[n])
        model.set_attn_implementation(backend)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn
    audit.update(production_dtype=str(dtype), production_attention=backend)
    return audit

@contextmanager
def precise_linear_accumulation():
    """Precise linear accumulation.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Yield the processed records in source order."""
    import torch
    import torch.nn.functional as F
    original = F.linear

    def linear(inputs, weight, bias=None):
        """Linear.

Inputs: inputs, weight, bias
Outputs: Return the computed result; invalid inputs raise an exception."""
        if inputs.dtype == weight.dtype == torch.float32:
            return original(inputs.double(), weight.double(), None if bias is None else bias.double()).float()
        return original(inputs, weight, bias)
    F.linear = linear
    try:
        yield
    finally:
        F.linear = original

def verify_cached_generation(model, tok, eos, rows):
    """Verify cached generation.

Inputs: model, tok, eos, rows
Outputs: Return the computed result; invalid inputs raise an exception."""
    with precise_linear_accumulation(), bounded_math_attention():
        audit = _verify_state(model, tok, eos, rows)
    audit['linear_accumulation'] = 'float64 products and sums rounded to float32 outputs; audit only'
    audit['state_dtype'] = 'float32'
    audit['attention_workspace'] = 'per-row math SDPA; logical batch and KV cache unchanged'
    return audit

@contextmanager
def bounded_math_attention():
    """Bound audit workspace without splitting model forwards or KV batches.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Yield the processed records in source order.

Bound audit workspace without splitting model forwards or KV batches.

Math SDPA materializes quadratic attention scores for the entire batch.
Its rows are independent: evaluate those kernels one row at a time while
retaining every head, query, key, mask, position and the full model batch.
Only deterministic four-dimensional audit calls are supported."""
    import torch
    import torch.nn.functional as F
    original = F.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
        """Attention.

Inputs: query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
Outputs: Return the computed result; invalid inputs raise an exception."""
        if query.ndim != 4 or query.shape[0] <= 1:
            return original(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)
        assert dropout_p == 0.0, 'Audit attention must be deterministic'
        batch = query.shape[0]
        assert key.shape[0] in (1, batch) and value.shape[0] in (1, batch)
        if attn_mask is not None:
            assert attn_mask.ndim <= 4
            if attn_mask.ndim == 4:
                assert attn_mask.shape[0] in (1, batch)
        outputs = []
        for i in range(batch):
            k = key if key.shape[0] == 1 else key[i:i + 1]
            v = value if value.shape[0] == 1 else value[i:i + 1]
            mask = attn_mask
            if mask is not None and mask.ndim == 4 and (mask.shape[0] == batch):
                mask = mask[i:i + 1]
            outputs.append(original(query[i:i + 1], k, v, mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa))
        return torch.cat(outputs, dim=0)
    F.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original


@dataclass(frozen=True)
class DecodingOptions:
    """Sampling policy for answer generation. Extraction uses its own settings."""
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    seed: int = 42
    frequency_penalty: float = 0.0

    def __post_init__(self):
        """Reject invalid settings before starting a GPU worker."""
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError('temperature must be finite and nonnegative')
        if not 0 < self.top_p <= 1 or self.top_k < -1:
            raise ValueError('top_p must be in (0, 1] and top_k must be -1, 0 or positive')
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0:
            raise ValueError('repetition_penalty must be finite and positive')
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError('frequency_penalty must be between -2 and 2')
        if self.seed < 0 or self.seed >= 2**32:
            raise ValueError('seed must be in [0, 2**32)')
        if self.temperature == 0 and (self.top_p != 1 or self.top_k > 0):
            raise ValueError('Set a positive temperature to sample with top_p or top_k')

    @classmethod
    def from_args(cls, args):
        """Read the shared answer parameters from a parsed CLI namespace."""
        return cls(**{name: getattr(args, name) for name in cls.__dataclass_fields__})


def configured_argv(config, argv):
    """Use the editable script settings for a no-argument run, or explicit CLI flags."""
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        return list(argv)
    flags = []
    for key, value in config.items():
        if value is None or value is False:
            continue
        flags.append('--' + key.replace('_', '-'))
        if value is not True:
            flags.append(str(value))
    return flags


def parse_generation_args(parser, argv):
    """Validate the budget, window and model-specific policy before loading data."""
    args = parser.parse_args(argv)
    try:
        args.decoding = DecodingOptions.from_args(args)
    except ValueError as err:
        parser.error(str(err))
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if not 0 < args.max_new_tokens < args.window:
        parser.error('Require 0 < max_new_tokens < window')
    if args.backend == 'hf' and args.decoding != DecodingOptions():
        parser.error('The HF reference engine only supports default greedy decoding. Use vllm.')
    return args


class GenerationPipeline:
    """Load an answer model and decode already-tokenized prompts for any method."""

    def __init__(self, model, tokenizer, eos_ids, *, backend='vllm', async_mode=False, batch_size=32,
                 window=4096, decoding=DecodingOptions()):
        """Bind a resident engine, its tokenizer and all configured EOS IDs."""
        if backend not in {'vllm', 'hf'} or (async_mode and backend != 'vllm'):
            raise ValueError('Async decoding requires the vLLM backend')
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        self.window = window
        self.decoding = decoding
        self.model = model
        self.tokenizer = tokenizer
        self.eos_ids = set(eos_ids)
        self.backend = backend
        self.async_mode = async_mode
        self._closed = False
        self._active = set()
        self.batch_size = batch_size

    @classmethod
    def from_pretrained(cls, checkpoint, *, engine='vllm', batch_size=32, answer_device=None,
                        window=4096, decoding=DecodingOptions(), **engine_options):
        """Return a synchronous answer engine for a local checkpoint."""
        model, tokenizer, eos = cls._load_backend(checkpoint, engine, False, batch_size,
                                                   answer_device, engine_options, window, decoding)
        return cls(model, tokenizer, eos, backend=engine, batch_size=batch_size,
                   window=window, decoding=decoding)

    @staticmethod
    def _load_backend(checkpoint, backend, async_mode, batch_size, answer_device, engine_options,
                      window=4096, decoding=DecodingOptions()):
        """Load HF or vLLM once and return the model, tokenizer and stop IDs."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        if backend not in {'vllm', 'hf'} or (async_mode and backend != 'vllm'):
            raise ValueError('Choose vllm or hf; async_mode requires vllm')
        if type(window) is not int or window < 2:
            raise ValueError('Invalid context window')
        if backend == 'hf' and decoding != DecodingOptions():
            raise ValueError('Sampling requires vLLM')
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_dir():
            raise ValueError('Resolve the checkpoint to a local model directory first')
        if backend == 'hf':
            if engine_options:
                raise ValueError('Engine options apply only to vLLM')
            import torch
            torch.manual_seed(42)
            if answer_device is not None and torch.cuda.is_initialized():
                raise RuntimeError('Select the HF answer device before initializing CUDA')
            with select_cuda_device(answer_device):
                model, tokenizer, eos_ids, _ = load_generation_model(checkpoint)
            return model, tokenizer, eos_ids
        fixed = dict(model=str(checkpoint), tokenizer=str(checkpoint),
                     dtype='bfloat16', seed=decoding.seed, max_model_len=window,
                     generation_config='vllm', trust_remote_code=False)
        reserved = set(fixed) | {'tokenizer_revision', 'revision', 'skip_tokenizer_init',
                                 'hf_overrides', 'override_generation_config'}
        if reserved.intersection(engine_options):
            raise ValueError('Cannot override the checkpoint or evaluation decoding policy')
        from transformers import AutoConfig, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                                  padding_side='left')
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        generation_config = checkpoint / 'generation_config.json'
        extra_eos = read_json(generation_config).get('eos_token_id') if generation_config.exists() else None
        eos_ids = set()
        for value in (tokenizer.eos_token_id, config.eos_token_id, extra_eos):
            if value is not None:
                eos_ids.update(value if isinstance(value, list) else [value])
        if not eos_ids:
            raise ValueError('Checkpoint has no EOS token')
        # Fixed-input GPU repeats diverged with async scheduling plus CUDA graphs.
        # Keep graph acceleration and use the validated synchronous scheduler.
        options = dict(gpu_memory_utilization=0.90, max_num_seqs=batch_size,
                       enable_prefix_caching=False, async_scheduling=False,
                       enforce_eager=False)
        options.update(engine_options)
        options.update(fixed)
        with select_cuda_device(answer_device):
            if async_mode:
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM
                model = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
            else:
                from vllm import LLM
                model = LLM(**options)
        return model, tokenizer, eos_ids

    def generate_rows(self, rows, budget=32):
        """Decode prepared token IDs in input order, returning text, IDs and stop reasons."""
        if self._closed:
            raise RuntimeError('Pipeline is closed')
        if type(budget) is not int or not 0 < budget < self.window:
            raise ValueError('Invalid answer budget')
        if any(not 0 < len(row['ids']) <= self.window - budget for row in rows):
            raise ValueError('Invalid prompt length for the answer budget')
        answers = []
        for start in range(0, len(rows), self.batch_size):
            answers.extend(self._generate_rows(rows[start:start + self.batch_size], budget))
        return answers

    def _sampling_params(self, budget):
        """Return the configured vLLM sampling settings with the evaluated EOS/budget."""
        from vllm.sampling_params import SamplingParams, RequestOutputKind
        return SamplingParams(temperature=self.decoding.temperature, top_p=self.decoding.top_p,
                              top_k=self.decoding.top_k or -1, max_tokens=budget,
                              stop_token_ids=sorted(self.eos_ids),
                              frequency_penalty=self.decoding.frequency_penalty,
                              repetition_penalty=self.decoding.repetition_penalty, detokenize=False,
                              output_kind=RequestOutputKind.FINAL_ONLY)

    def _decode_output(self, output, row, budget):
        """Validate one finished vLLM response and return the shared prediction schema."""
        if not output.finished or len(output.outputs) != 1:
            raise RuntimeError('vLLM did not return one completed answer')
        if list(output.prompt_token_ids) != row['ids']:
            raise RuntimeError('vLLM changed the prepared input tokens')
        answer = output.outputs[0]
        tokens = list(answer.token_ids)
        if not 0 < len(tokens) <= budget or any(t in self.eos_ids for t in tokens[:-1]):
            raise RuntimeError('vLLM violated the answer budget or EOS boundary')
        if answer.finish_reason not in {'stop', 'length'}:
            raise RuntimeError(f'Unexpected vLLM finish reason: {answer.finish_reason}')
        return dict(generated_token_ids=tokens,
                    generated_text=self.tokenizer.decode(tokens, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False),
                    stop='eos' if tokens[-1] in self.eos_ids else 'max_new_tokens')

    def _generate_rows(self, rows, budget):
        """Decode already-prepared rows for the pipeline and batch evaluator."""
        if self.async_mode:
            raise RuntimeError('Use await pipeline.agenerate(...) with async_mode=True')
        if not rows:
            return []
        if self.backend == 'hf':
            return generate_cached_answers(self.model, self.tokenizer, self.eos_ids,
                                           rows, budget=budget)
        outputs = self.model.generate([dict(prompt_token_ids=r['ids']) for r in rows],
                                      self._sampling_params(budget), use_tqdm=False)
        if len(outputs) != len(rows):
            raise RuntimeError('vLLM returned the wrong number of answers')
        return [self._decode_output(out, row, budget) for out, row in zip(outputs, rows)]

    def close(self):
        """Release the engine after all requests finish; repeated calls do nothing."""
        if self._active:
            raise RuntimeError('Await or cancel active requests before closing the pipeline')
        if not self._closed:
            if self.backend == 'vllm':
                engine = self.model if self.async_mode else self.model.llm_engine.engine_core
                engine.shutdown()
            self.model = None
            self._closed = True

    def __enter__(self):
        """Return this pipeline for use in a synchronous context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the pipeline on context exit without suppressing exceptions."""
        self.close()

    async def __aenter__(self):
        """Return this pipeline for use in an asynchronous context manager."""
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        """Close the asynchronous engine after the caller has awaited its requests."""
        self.close()


def get_model_identity(path):
    """Get model identity.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    path = Path(path).resolve()
    if not (path / 'config.json').is_file() or not list(path.glob('*.safetensors')):
        raise ValueError('Checkpoint must contain config.json and local safetensors weights')
    return dict(path=str(path), configuration={p.name: hash_file(p) for p in path.glob('*.json')}, weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in path.glob('*.safetensors')})

def representation_receipt(folder, args, receipt):
    """Validate a prepared representation directory against the selected data release."""
    proof = read_json(folder / 'READY.json')
    if proof.get('smoke') and not args.smoke:
        raise ValueError('Smoke representations cannot serve a full run')
    if not proof['passed'] or proof['method'] != args.method or proof['dataset'] != args.dataset:
        raise ValueError('Wrong representations')
    if proof['data_sha256'] != receipt['data_sha256']:
        raise ValueError('Representations belong to other inputs')
    return proof


def representation_index(folder, proof):
    """Check file integrity and return one representation per source ID."""
    path = folder / 'rows.json'
    if hash_file(path) != proof['sha256']:
        raise ValueError('Representations changed')
    values = read_json(path)
    index = {row['source_id']: row for row in values}
    if len(values) != len(index):
        raise ValueError('Duplicate representations')
    return index


# Dataset selection, generation and scoring

def common_parser(method, *, engines=('vllm',), batch_size=32):
    """Return the CLI for one method. Baselines can omit architecture for generation only."""
    from eval.factoid_qa_eval.prepare_dataset import TASKS, add_hub_arguments

    parser = argparse.ArgumentParser(description=f'Generate {method} predictions')
    parser.add_argument('--method', choices=[method], default=method)
    parser.add_argument('--dataset', choices=TASKS, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--architecture', required=False,
                        choices=['smollm135m', 'smollm360m', 'smollm17b', 'gemma1b'],
                        help='Enable the full benchmark with smoke, resume and scoring')
    parser.add_argument('--max-new-tokens', type=int, default=32, help='Visible answer budget (default 32)')
    parser.add_argument('--temperature', type=float, default=0.0, help='Zero selects greedy decoding')
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--top-k', type=int, default=-1, help='-1 disables top-k sampling')
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    if engines:
        parser.add_argument('--window', type=int, default=4096, help='Total prompt and answer tokens')
        parser.add_argument('--engine', '--backend', dest='backend', choices=engines, default=engines[0])
    if batch_size is not None:
        parser.add_argument('--batch-size', type=int, default=batch_size)
        parser.add_argument('--plan', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Run a small scored benchmark')
    parser.set_defaults(skip_smoke=False, frequency_penalty=0.0)
    add_hub_arguments(parser)
    return parser


def load_generation_data(args):
    """Resolve one pinned release and return its public examples and receipt."""
    from eval.factoid_qa_eval.prepare_dataset import load_benchmark_arguments
    return load_benchmark_arguments(args, args.dataset)


def generation_entrypoint(method):
    """Return the same script for individual runs, matrix cells and smoke subprocesses."""
    if method == 'fcp':
        return EVALUATION_ROOT / 'generation.py'
    return SHARED_ROOT / 'baseline' / method / 'generation.py'


def _check_smoke(args, argv, receipt, identity):
    """Require a real smoke run and an unchanged resume on the pinned dataset."""
    smoke = args.out / 'smoke'
    cmd = [sys.executable, str(generation_entrypoint(args.method)), *argv,
           '--revision', receipt['revision'], '--out', str(smoke), '--smoke']
    if getattr(args, 'triple_cache', None) is not None:
        cmd += ['--triple-cache', str(args.triple_cache)]
    subprocess.run(cmd, check=True)
    before = hash_file(smoke / 'predictions.jsonl')
    subprocess.run(cmd, check=True)
    if hash_file(smoke / 'predictions.jsonl') != before:
        raise ValueError('Smoke resume changed predictions')
    gate = read_json(smoke / 'SMOKE_PASSED.json')
    if not gate['passed'] or gate['identity'] != identity:
        raise ValueError('Stale or failed GPU smoke')


def _score_run(args, rows, identity):
    """Rescore the completed file and check integrity before publishing a smoke receipt."""
    predictions = args.out / 'predictions.jsonl'
    command = [sys.executable, str(EVALUATION_ROOT / 'evaluation.py'), str(predictions),
               '--output', str(args.out / 'score.json')]
    if args.smoke:
        command.append('--allow-smoke')
    if args.cache_dir:
        command += ['--cache-dir', str(args.cache_dir)]
    if args.local_files_only:
        command.append('--local-files-only')
    subprocess.run(command, check=True)
    score = read_json(args.out / 'score.json')
    done = read_json(args.out / 'completed.json')
    if score['n'] != len(rows) or not done['passed'] or score['predictions_sha256'] != done['predictions_sha256']:
        raise ValueError('Generation/scoring integrity failure')
    if not args.skip_smoke and not read_json(args.out / 'preflight.json')['passed']:
        raise ValueError('Missing runtime preflight')
    records = read_json_lines(predictions)
    for item in records:
        tokens = item['contextual']['content_tokens'] if 'contextual' in item else item['generated_token_ids']
        if len(tokens) > args.max_new_tokens:
            raise ValueError('Answer budget exceeded')
    if args.smoke:
        if not any(p['generated_text'].strip() for p in records):
            raise ValueError('Smoke generated only empty answers')
        write_json(args.out / 'SMOKE_PASSED.json', dict(passed=True, identity=identity,
                   n=len(rows), predictions_sha256=score['predictions_sha256']))
    print('COMPLETE', args.dataset, args.method, score['alias_hit_percent'], flush=True)


def run_generation(args, argv, public, receipt, predict, settings, *, prepare=None):
    """Prepare inputs and call a method's predictor. Full benchmarks also validate and score."""
    from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
    args.out.mkdir(parents=True, exist_ok=True)
    args.full_run = bool(args.architecture or args.smoke)
    args.answer_budget = args.max_new_tokens
    args.resume_settings = dict(settings)
    with (args.out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_file = args.out / 'run_identity.json'
        if args.full_run:
            identity = dict(data=receipt, code=get_evaluation_code_identity(),
                            checkpoint=get_model_identity(args.checkpoint), method=args.method,
                            backend=args.backend, architecture=args.architecture,
                            batch=args.batch_size, max_answer_tokens=args.max_new_tokens, window=args.window,
                            decoding=asdict(args.decoding), **settings)
            if getattr(args, 'representations', None) and getattr(args, 'reuse_triples', True):
                identity['representations'] = hash_file(args.representations / 'READY.json')
            if args.skip_smoke:
                identity['smoke_policy'] = 'skipped_by_request'
            if identity_file.exists() and read_json(identity_file) != identity:
                raise ValueError('Inputs, code or model changed: use a new output directory')
            write_json(identity_file, identity)
            if args.skip_smoke:
                write_json(args.out / 'SMOKE_SKIPPED.json', dict(skipped=True, identity=identity))
            elif not args.smoke:
                _check_smoke(args, sys.argv[1:] if argv is None else argv, receipt, identity)
        elif identity_file.exists():
            raise ValueError('Use a separate output directory for generation-only predictions')

        if args.smoke:
            order = sorted(range(len(public)), key=lambda i: len(public[i]['evidence']))
            count = min(32, len(order))
            indices = sorted(order[round(i * (len(order)-1) / max(1, count-1))] for i in range(count))
            public = [public[i] for i in indices]
        rows = build_runtime_records(public, receipt['completion_version'])
        if prepare is not None:
            rows = prepare(args, rows, receipt)
        if args.full_run:
            args.data = args.out / 'runtime_input.json'
            write_json(args.data, rows)
        predict(args, args.dataset, rows)
        write_json(args.out / 'generation_config.json', dict(method=args.method, dataset=args.dataset,
                   checkpoint=str(args.checkpoint), backend=args.backend, batch_size=args.batch_size,
                   max_new_tokens=args.max_new_tokens, window=args.window, **asdict(args.decoding)))
        write_json(args.out / 'data_receipt.json', dict(receipt, smoke=args.smoke,
                   selected_ids=[r['id'] for r in public] if args.smoke else None))
        if args.full_run:
            _score_run(args, rows, identity)
        else:
            print(args.out / 'predictions.jsonl')


def _baseline_preflight(args, sample, predict):
    """Run both batch and singleton inference. Record token differences as diagnostics."""
    def tokens(group):
        """Return answer IDs after checking that every requested sample was decoded in order."""
        outputs = predict(group)
        if [out['source_id'] for out in outputs] != [row['source_id'] for row in group]:
            raise ValueError('Preflight returned missing or reordered predictions')
        return [p['contextual']['content_tokens'] if 'contextual' in p
                else p['generated_token_ids'] for p in outputs]

    batch = tokens(sample)
    single = tokens(sample[:1])
    repeated = tokens(sample)
    diagnostic = dict(singleton_parity=single[0] == batch[0], batch_tokens=batch[0],
                      singleton_tokens=single[0], source_id=sample[0]['source_id'])
    write_json(args.out / 'bf16_batch_diagnostic.json', diagnostic)
    write_json(args.out / 'preflight.json', dict(
        passed=True, backend=args.backend, batch=args.batch_size, repeat_policy='diagnostic_only',
        greedy_batch_repeat=batch == repeated, software=get_runtime_versions(query_device=False),
        **diagnostic))


def write_predictions(args, rows, predict):
    """Stream predictions in dataset order. Benchmark runs save resumable batches."""
    from eval.evaluation import score_dataset_prediction
    path = args.out / 'predictions.jsonl'
    tmp = path.with_suffix('.jsonl.tmp')
    seconds = 0.0
    if args.full_run:
        sample = sorted(rows, key=lambda r: len(r['context']), reverse=True)[:args.batch_size]
        _baseline_preflight(args, sample, predict)
    with tmp.open('w', encoding='utf-8') as stream:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            cached = load_prediction_batch(args.out, start, batch) if args.full_run else None
            if cached:
                outputs = cached['predictions']
                seconds += cached['timing']['seconds']
            else:
                before = time.perf_counter()
                outputs = predict(batch)
                elapsed = time.perf_counter() - before
                seconds += elapsed
                if [o['source_id'] for o in outputs] != [r['source_id'] for r in batch]:
                    raise ValueError('Missing or reordered generation outputs')
                if args.full_run:
                    for row, out in zip(batch, outputs, strict=True):
                        out['match'] = score_dataset_prediction(args.dataset, out['generated_text'], row)
                        if 'first_10_text' in out:
                            out['first_10_match'] = score_dataset_prediction(args.dataset, out['first_10_text'], row)
                    save_prediction_batch(args.out, start, batch, outputs, dict(seconds=elapsed))
            for prediction in outputs:
                stream.write(json.dumps(prediction, ensure_ascii=False) + '\n')
            print(args.method, start + len(batch), '/', len(rows), flush=True)
    tmp.replace(path)
    if args.full_run:
        result = read_json_lines(path)
        tokens = sum(len(p['contextual']['content_tokens'] if 'contextual' in p
                         else p['generated_token_ids']) for p in result)
        write_json(args.out / 'completed.json', dict(
            passed=True, **rescore_predictions(args.dataset, result, rows), method=args.method,
            backend=args.backend, predictions_sha256=hash_file(path), batch=args.batch_size,
            max_new_tokens=args.max_new_tokens, seconds=seconds, output_tokens=tokens,
            timing_scope='Batch preparation and generation excluding initial load and scoring'))


# Compatibility for the matrix, speed and evidence scripts. Their method-specific
# implementations live in the four generation modules, loaded only when requested.
def method_module(method):
    """Return the generation module for a supported method."""
    from importlib import import_module
    if method not in ('fcp', 'vanilla', 'kllm', 'colmlm'):
        raise ValueError(f'Unknown generation method: {method}')
    return import_module('eval.generation' if method == 'fcp' else f'baseline.{method}.generation')


def generation_parser(method):
    """Expose a method's parser to callers outside its CLI."""
    return method_module(method).build_generation_parser()


def run_baseline(method, argv=None):
    """Delegate existing Python callers to the selected method entrypoint."""
    return method_module(method).main(argv)


def build_generation_prompt(method, row, anonymous=None, force_raw=False):
    """Select the same prompt builder for external evidence experiments."""
    if method == 'raw_fact':
        return '<fact>' + row['context'] + '</fact>' + row['completion']
    if method == 'kllm':
        return method_module(method).build_prompt(anonymous)
    if method == 'fcp':
        return method_module(method).build_prompt(row, force_raw=force_raw)
    return method_module(method).build_prompt(row)


def prepare_generation_inputs(method, rows, tokenizer, anonymous=None, budget=32, window=4096):
    """Route existing pre-tokenization callers to the method's input policy."""
    module = method_module(method)
    if method == 'fcp':
        return module.prepare_inputs(rows, tokenizer, budget, window)
    return [encode_prompt(tokenizer, row, build_generation_prompt(
        method, row, (anonymous or {}).get(row['source_id'])), budget, window) for row in rows]


def decode_baseline_batch(engine, method, rows, anonymous=None, *, first_ten=False, budget=32):
    """Expose the same Vanilla and KLLM batch implementations to speed measurement."""
    options = dict(anonymous=anonymous) if method == 'kllm' else {}
    return method_module(method).generate_batch(engine, rows, budget, first_ten=first_ten, **options)


def completion_extraction_input(row):
    """Expose the FCP extraction boundary to shared preparation scripts."""
    return method_module('fcp').completion_extraction_input(row)


def anonymize_inputs(context, query, audit):
    """Expose KLLM preprocessing to the dataset and biography preparation scripts."""
    return method_module('kllm').anonymize_inputs(context, query, audit)


def restore_prediction(prediction, mapping):
    """Expose KLLM restoration to the biography and timing scripts."""
    return method_module('kllm').restore_prediction(prediction, mapping)


def activate_colmlm_dependency(vendor_src):
    """Expose Co-LMLM dependency setup to existing experiment scripts."""
    return method_module('colmlm').activate_colmlm_dependency(vendor_src)


def open_evidence_pipeline(method, checkpoint, *, window, batch_size, decoding=DecodingOptions()):
    """Load the answer engine for experiment rows with precomputed evidence and token IDs."""
    if method == 'fcp':
        from eval.generation import FCPPipeline
        pipeline = FCPPipeline
    elif method in {'vanilla', 'kllm'}:
        pipeline = GenerationPipeline
    else:
        raise ValueError(f'Unsupported vLLM method: {method}')
    return pipeline.from_pretrained(checkpoint, window=window, batch_size=batch_size,
                                    decoding=decoding)


def check_evidence_decoding(engine, rows, budget, folder, validate_outputs, *, signature=None):
    """Decode the longest inputs twice. Reject mutated prompts and invalid token boundaries."""
    stress = sorted(rows, key=lambda row: len(row['ids']), reverse=True)[:engine.batch_size]
    if not stress:
        raise ValueError('No eligible examples for the experiment')
    before = hash_json(stress)
    state = dict(backend=engine.backend, window=engine.window, max_new_tokens=budget,
                 batch=len(stress), inputs_sha256=before, decoding=asdict(engine.decoding))
    write_json(folder / 'state.json', state)
    repeats = []
    for name in ('first', 'second'):
        answers = engine.generate_rows(stress, budget)
        if len(answers) != len(stress) or hash_json(stress) != before:
            raise ValueError('Incomplete outputs or modified inputs during smoke')
        validate_outputs(answers, engine.eos_ids)
        write_json(folder / f'{name}.json', answers)
        repeats.append(answers)
    differences = sum(a['generated_token_ids'] != b['generated_token_ids'] for a, b in zip(*repeats))
    write_json(folder / 'PASSED.json', dict(passed=True, state=state, signature=signature,
               ids=[row['source_id'] for row in stress], repeat_policy='diagnostic only',
               differing_rows=differences, different_answers=differences))
