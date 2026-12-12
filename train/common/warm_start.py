"""Validate an explicit weight-only warm start without fabricating recovery state."""
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    """Hash a checkpoint file. Input: filesystem path. Output: SHA256 hex digest."""
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def validate_warm_start(spec, hyperparameters, data=None):
    """Check source identity, training settings and exact segment cursor.

    Inputs: pinned source receipt, new training settings, optional full corpus.
    Output: original metadata; reject any missing source or incompatible setting.
    """
    root = Path(spec['path'])
    required = {'model.safetensors', 'config.json', 'tokenizer.json',
                'tokenizer_config.json', 'generation_config.json', 'training_metadata.json'}
    if set(spec['files']) != required or spec.get('optimizer_policy') != 'reset':
        raise ValueError('Warm start requires all source files and explicit optimizer reset')
    for name, expected in spec['files'].items():
        if file_sha256(root / name) != expected:
            raise ValueError('Warm-start source hash mismatch: ' + name)
    metadata = json.loads((root/'training_metadata.json').read_text())
    if not metadata['passed'] or metadata['step'] != spec['step']:
        raise ValueError('Invalid source checkpoint step')
    for key in ('window', 'world_size', 'global_batch', 'per_device_batch',
                'gradient_accumulation', 'learning_rate', 'warmup_steps',
                'scheduler', 'adam_betas', 'adam_epsilon', 'weight_decay',
                'max_grad_norm', 'seed', 'parameter_dtype', 'adam_moment_dtype'):
        if metadata['hyperparameters'][key] != hyperparameters[key]:
            raise ValueError('Warm-start training setting mismatch: ' + key)
    if hyperparameters['scheduler'] != 'constant_with_warmup' or metadata['step'] < hyperparameters['warmup_steps']:
        raise ValueError('Only post-warmup constant-schedule warm starts are supported')
    if data is not None:
        consumed = data['segments'][:metadata['completed_segments']]
        if not consumed or consumed[-1]['end_step'] != metadata['step']:
            raise ValueError('Warm start must use an exact original segment boundary')
        for key in ('records', 'source_tokens', 'training_tokens'):
            if sum(segment[key] for segment in consumed) != metadata[key]:
                raise ValueError('Warm-start data cursor mismatch: ' + key)
    return metadata


def make_warm_start_state(spec, metadata, smoke=False):
    """Create truthful new-run counters, preserving the formal corpus cursor only.

    Inputs: source specification and validated metadata; smoke selects pilot data.
    Output: fresh training state with explicit optimizer-reset provenance.
    """
    state = {key: 0 if smoke else metadata[key] for key in
             ('step', 'records', 'source_tokens', 'training_tokens', 'completed_segments')}
    state.update(seconds=0.0, jobs=[], warm_start=spec, optimizer_reset=True)
    return state
