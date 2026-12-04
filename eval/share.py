from __future__ import annotations
from pathlib import Path
EVALUATION_ROOT = Path(__file__).resolve().parent
SHARED_ROOT = EVALUATION_ROOT.parent
from train.preprocessing import build_reconstruction_prompt
from eval.evaluation import rescore_predictions
import gzip
import hashlib
import json
import os
import re
import uuid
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
        raise ValueError('Use eval/generation.py to load a pinned HF dataset')
    rows = read_json(path)
    assert rows and len(rows) == len({r['source_id'] for r in rows})
    assert all((r['completion'].strip() and 'The answer to the question' not in r['completion'] for r in rows))
    return rows


def build_generation_prompt(method, row, anonymous=None, force_raw=False):
    """Build generation prompt.

Inputs: method, row, anonymous, force_raw
Outputs: Return the computed result; invalid inputs raise an exception."""
    if method == 'raw_fact':
        return '<fact>' + row['context'] + '</fact>' + row['completion']
    if method == 'vanilla':
        return row['context'] + '\n\n' + row['completion']
    if method == 'kllm':
        return anonymous['context'] + '\n\n' + anonymous['query']
    assert method == 'fcp'
    if force_raw or row.get('fallback_to_raw') or (not row.get('triples', '').strip()):
        return build_reconstruction_prompt('') + row['context'] + '\n\n' + row['completion']
    return build_reconstruction_prompt(row['triples']) + row['completion']


def prepare_generation_inputs(method, rows, tokenizer, anonymous=None, budget=32):
    """Encode generation inputs and apply the evaluated FCP raw-evidence fallback.

    Inputs: method, runtime rows, tokenizer, optional ID-keyed maps and answer budget.
    Outputs: copied rows with token IDs and fallback flags; overflow raises an error.
    """
    anonymous = anonymous or {}
    prepared = [dict(row) for row in rows]
    for row in prepared:
        row['input_overflow_fallback'] = False
        text = build_generation_prompt(method, row, anonymous.get(row['source_id']))
        ids = tokenizer.encode(text, add_special_tokens=True)
        if method == 'fcp' and len(ids) > 4096 - budget:
            row.update(fallback_to_raw=True, input_overflow_fallback=True)
            text = build_generation_prompt('fcp', row, force_raw=True)
            ids = tokenizer.encode(text, add_special_tokens=True)
        row['ids'] = ids
        assert 0 < len(row['ids']) <= 4096 - budget, (row['source_id'], 'input overflow: no truncation or item dropping')
    return prepared

def validate_prediction_resume(args, task, method):
    """Validate prediction resume.

Inputs: args, task, method
Outputs: Return the computed result; invalid inputs raise an exception."""
    cp = args.checkpoint
    signature = dict(backend=getattr(args, 'backend', 'hf'), protocol='evidence20b_32_v1', task=task, method=method, checkpoint=str(cp), configuration={p.name: hash_file(p) for p in cp.glob('*.json')}, weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in cp.glob('*.safetensors')}, data=hash_file(args.data), runtime=get_evaluation_code_identity(), batch=32, dtype='bfloat16', greedy=True, use_cache=True, answer_tokens=MAX_ANSWER_TOKENS, frozen_plan=hash_file(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json'))
    if method == 'fcp' and hasattr(args, 'batch_size'):
        signature['batch'] = args.batch_size
        signature['reuse_triples'] = args.reuse_triples
        signature['pipeline_options'] = {key: getattr(args, key) for key in ('extraction_batch_size', 'extraction_max_num_batched_tokens', 'answer_batch_wait_ms', 'extraction_memory_utilization')}
        signature['extractor'] = str(args.extractor)
    if method == 'kllm':
        signature['anonymous_data'] = hash_file(args.anonymous_data)
    if method == 'colmlm':
        signature['vendor_src'] = str(args.vendor_src)
        signature['retrieval_policy'] = read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['colmlm_retrieval']
        signature['generation_input'] = 'completion_only' if getattr(args, 'index_manifest', None) else 'context_plus_completion'
        signature['prompt_policy'] = getattr(args, 'prompt_policy', 'completion_only_global_index_v1')
    if getattr(args, 'index_manifest', None):
        signature['index_manifest_sha256'] = hash_file(args.index_manifest)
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
MAX_ANSWER_TOKENS = int(os.environ.get('EVAL_ANSWER_TOKENS', '32'))
if MAX_ANSWER_TOKENS not in (16, 32):
    raise ValueError('EVAL_ANSWER_TOKENS must be 16 or 32')
import importlib.metadata
import platform
MAX_OUTPUT = 10

def whitespace(text):
    """Whitespace.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    return bool(text) and text.isspace()

def decode(tok, ids):
    """Decode.

Inputs: tok, ids
Outputs: Return the computed result; invalid inputs raise an exception."""
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

def continue_batch(next_tokens, tok, prompts, eos_ids, window):
    """Continue batch.

Inputs: next_tokens, tok, prompts, eos_ids, window
Outputs: Return the computed result; invalid inputs raise an exception."""
    sequences = [list(ids) for ids in prompts]
    assert all((0 < len(ids) <= window - MAX_OUTPUT for ids in sequences))
    generated = [[] for _ in prompts]
    stops = [None] * len(prompts)
    active = list(range(len(prompts)))
    for _ in range(MAX_OUTPUT):
        if not active:
            break
        assert all((len(sequences[i]) < window for i in active))
        tokens = select_next_tokens([sequences[i] for i in active])
        assert len(tokens) == len(active)
        remaining = []
        for i, token in zip(active, tokens):
            token = int(token)
            generated[i].append(token)
            sequences[i].append(token)
            if token in eos_ids:
                stops[i] = 'eos'
            elif whitespace(decode(tok, [token])):
                remaining.append(i)
            else:
                stops[i] = 'non_whitespace'
        active = remaining
    for i in active:
        stops[i] = 'whitespace_budget_exhausted'
    assert all(stops)
    return [dict(generated_token_ids=g, generated_text=decode(tok, g), first_token_id=g[0], first_token=decode(tok, g[:1]), scored_token_id=g[-1], scored_token=decode(tok, g[-1:]), stop=s, skipped_whitespace_tokens=len(g) if s == 'whitespace_budget_exhausted' else len(g) - 1) for g, s in zip(generated, stops)]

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

def compute_next_token_distribution(model, tok, sequences):
    """Compute next token distribution.

Inputs: model, tok, sequences
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    width = max(map(len, sequences))
    ids = torch.tensor([[tok.pad_token_id] * (width - len(x)) + x for x in sequences], device='cuda')
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in sequences], device='cuda')
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        assert torch.isfinite(logits).all(), 'Nonfinite next-token logits'
        return logits.softmax(-1).cpu()

def is_unsupported_convolution_error(error):
    """Is unsupported convolution error.

Inputs: error
Outputs: Return the computed result; invalid inputs raise an exception."""
    text = str(error)
    return 'FIND was unable to find an engine' in text or 'GET was unable to find an engine' in text

def select_next_tokens(model, tok, sequences):
    """Select next tokens.

Inputs: model, tok, sequences
Outputs: Return the computed result; invalid inputs raise an exception."""
    return compute_next_token_distribution(model, tok, sequences).argmax(-1).tolist()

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
from contextlib import contextmanager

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
import string
KID = re.compile('<KID_[A-Z0-9]+>')
ENTITY = re.compile('(?:<[A-Z_]+>\\s*)?(<KID_[A-Z0-9]+>)')

def normalize_entity_text(text):
    """Normalize entity text.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    text = ''.join((c for c in str(text).casefold() if c not in string.punctuation))
    return ' '.join(re.sub('\\b(a|an|the)\\b', ' ', text).split())

def anonymize_inputs(context, query, audit):
    """No target/alias argument: only input NER spans can affect inputs or IDs.

Inputs: context, query, audit
Outputs: Return the computed result; invalid inputs raise an exception."""
    bundle = context + '\n\n' + query
    query_start = len(context) + 2
    spans, mapping, previous_end, crossing = ([], {}, 0, 0)
    for item in sorted(audit, key=lambda s: s['start']):
        start, end = (item['start'], item['end'])
        if not previous_end <= start < end <= len(bundle) or bundle[start:end] != item['surface']:
            raise ValueError('Invalid NER offsets/surface')
        previous_end = end
        if not (end <= len(context) or start >= query_start):
            crossing += 1
            continue
        spans.append(item)
        name = item['placeholder']
        if name not in mapping:
            mapping[name] = dict(placeholder=name, surface=item['surface'], field='context' if end <= len(context) else 'query', observed_surfaces=[])
        if item['surface'] not in mapping[name]['observed_surfaces']:
            mapping[name]['observed_surfaces'].append(item['surface'])

    def render(text, offset):
        """Render.

Inputs: text, offset
Outputs: Return the computed result; invalid inputs raise an exception."""
        parts, cursor = ([], 0)
        for s in spans:
            if offset <= s['start'] < s['end'] <= offset + len(text):
                start, end = (s['start'] - offset, s['end'] - offset)
                parts.extend((text[cursor:start], s['placeholder']))
                cursor = end
        return ''.join(parts) + text[cursor:]
    return dict(context=render(context, 0), query=render(query, query_start), reverse_mapping=list(mapping.values()), crossing_spans_skipped=crossing)

def restore_prediction(prediction, mapping):
    """Restore first-observed names; never choose a restoration using gold aliases.

Inputs: prediction, mapping
Outputs: Return the computed result; invalid inputs raise an exception."""
    typed, bare = ({}, {})
    for entry in mapping:
        typed.setdefault(entry['placeholder'], entry['surface'])
        for kid in KID.findall(entry['placeholder']):
            bare.setdefault(kid, []).append(entry['surface'])
    unknown = []

    def replace(match):
        """Replace.

Inputs: match
Outputs: Return the computed result; invalid inputs raise an exception."""
        full, kid = (match.group(), match.group(1))
        canonical = ' '.join(full.split())
        if canonical in typed:
            return typed[canonical]
        surfaces = bare.get(kid, [])
        if surfaces and len({s.casefold() for s in surfaces}) == 1:
            return surfaces[0]
        unknown.append(kid)
        return full
    return (ENTITY.sub(replace, prediction), unknown)
import sys
import importlib.util

def activate_colmlm_dependency(vendor_src):
    """Activate colmlm dependency.

Inputs: vendor_src
Outputs: Return the computed result; invalid inputs raise an exception."""
    work = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
    nltk_data = Path(os.environ.setdefault('NLTK_DATA', str(work / 'cache/nltk')))
    nltk_data.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('LMLM_PROJECT_DIR', str(work / 'runtime'))
    vendor_src = Path(vendor_src).resolve()
    if not (vendor_src / 'lmlm').is_dir():
        raise FileNotFoundError(vendor_src)
    sys.path.insert(0, str(vendor_src))
    common = sys.modules.get('common')
    if common is not None and (not hasattr(common, 'register_pyrallis_encoders')):
        spec = importlib.util.spec_from_file_location('_colmlm_dependency_common', vendor_src / 'common.py')
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        common.register_pyrallis_encoders = upstream.register_pyrallis_encoders
    return vendor_src
