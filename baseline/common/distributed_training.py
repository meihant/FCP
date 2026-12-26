"""Baseline objective selection over FCP's distributed checkpoint/resume implementation."""
import importlib
import sys
from pathlib import Path

from baseline.common.corpus_preparation import configure_baseline_environment, load_training_source
from train import preprocessing
from train.train import train_from_command_line, training_requires_unused_parameter_detection


def train_baseline_model(method):
    """Train one baseline using its own objective and FCP's distributed loop.

    Inputs: baseline name; CLI supplies runtime and architecture options.
    Outputs: no return value; run the shared smoke-gated optimizer and checkpoint workflow.
    """
    configure_baseline_environment(method)
    adapter = importlib.import_module(f'baseline.{method}.train_model')
    train_from_command_line(method, adapter=adapter, backend=sys.modules[__name__])


def check_imports():
    """Verify the pinned baseline runtime before starting a job."""
    source = load_training_source()
    import lmlm.colmlm.trainer as trainer
    from lmlm.colmlm.dataset import LMLMDataCollator
    from lmlm.colmlm.train import _build_model
    assert Path(trainer.__file__).resolve().is_relative_to(source)


def create_collator(pad_token_id, window):
    """Return the original padding-free collator for baseline annotations."""
    from lmlm.colmlm.dataset import LMLMDataCollator
    return LMLMDataCollator(pad_token_id, window, 128, pad_to_multiple_of=128, padding_free=True)


def decode_configuration(config):
    """Decode the upstream schema only for baseline runs."""
    import pyrallis
    from lmlm.colmlm.config import LMLMConfig
    return pyrallis.decode(LMLMConfig, config)


def build_model(config):
    """Construct the original baseline model from its training config."""
    from lmlm.colmlm.train import _build_model
    return _build_model(decode_configuration(config))


def create_trainer(config, model, tokenizer, accelerator, adapter):
    """Keep upstream training and contrastive updates on the baseline path."""
    import torch
    import wandb
    from torch.utils.data import DataLoader
    from lmlm.colmlm.trainer import LMLMTrainer

    wandb.init(mode='disabled')
    tokens = (adapter.training_auxiliary_token_ids(tokenizer) if hasattr(adapter, 'training_auxiliary_token_ids')
              else (tokenizer.eos_token_id,) * 3)
    loader = DataLoader([torch.tensor([1])] * preprocessing.WORLD, batch_size=1)
    class BaselineTrainer(LMLMTrainer):
        def train_step(self, batches):
            return self._train_accumulation_window(batches)

    return BaselineTrainer(decode_configuration(config), model, tokenizer, loader, None, accelerator, *tokens)


def build_training_configuration(method, total_steps, out, architecture=None, adapter=None):
    """Build training configuration.

Inputs: method, total_steps, out, architecture
Outputs: Return the computed result; invalid inputs raise an exception."""
    import yaml
    source = load_training_source()
    cfg = yaml.safe_load((source / 'lmlm/colmlm/configs/example_config.yaml').read_text())
    cfg['modeling']['contrastive'].update(enabled=False, weight=0.0)
    cfg['modeling']['model'].update(tokenizer_name_or_path=str(preprocessing.ROOT / 'tokenizer'), architecture_name_or_path=str(architecture or preprocessing.ROOT / 'architecture'), torch_dtype='bfloat16')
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
    decode_configuration(cfg)
    return cfg
