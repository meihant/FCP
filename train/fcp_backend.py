"""Padding-free FCP batches and token-weighted causal reconstruction updates."""
from contextlib import nullcontext
import math

from train import preprocessing


def create_collator(pad_token_id, window):
    """Select padding-free FCP packing for the shared data loader."""
    return ReconstructionCollator(window)


class ReconstructionCollator:
    """Flatten packs to one sequence and restart positions at each fragment."""

    def __init__(self, window):
        self.window = window

    def __call__(self, samples):
        """Return unpadded [1, tokens] tensors with the original masked labels."""
        import torch

        ids, labels, positions = [], [], []
        for sample in samples:
            tokens, targets = sample['input_ids'], sample['labels']
            lengths = sample['seq_lengths']
            if (not 0 < len(tokens) <= self.window or len(tokens) != len(targets)
                    or sum(lengths) != len(tokens) or any(n < 1 for n in lengths)):
                raise ValueError('Invalid packed fragment lengths')
            ids.extend(tokens)
            labels.extend(targets)
            for length in lengths:
                positions.extend(range(length))
        return {key: torch.tensor([values], dtype=torch.long)
                for key, values in (('input_ids', ids), ('labels', labels), ('position_ids', positions))}


def build_training_configuration(method, total_steps, out, architecture, adapter):
    """Record the exact FCP model source and optimizer settings for this run."""
    if method != 'fcp':
        raise ValueError('The reconstruction trainer only accepts FCP samples')
    return dict(method=method, objective='causal_reconstruction', max_steps=total_steps,
                architecture=str(architecture or preprocessing.ROOT / 'architecture'),
                output_dir=str(out), attention_backend='flash_attention_2',
                optimizer='adamw_torch_fused', **preprocessing.C)


def check_imports():
    """Check the FCP training dependencies without allocating a CUDA device."""
    import torch
    from accelerate import Accelerator
    from liger_kernel.transformers import _apply_liger_kernel
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from importlib.metadata import version
    version('flash-attn')


def build_model(config):
    """Initialize a BF16 language model from the local architecture without weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    architecture = AutoConfig.from_pretrained(config['architecture'], local_files_only=True)
    return AutoModelForCausalLM.from_config(architecture, dtype=torch.bfloat16,
                                            attn_implementation=config['attention_backend'])


def create_optimizer(model, config):
    """Preserve parameter order, decay exclusions and BF16 AdamW moment storage."""
    from torch.optim import AdamW

    decay, exempt = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            skip = any(key in name for key in ('bias', 'LayerNorm.weight', 'layer_norm.weight'))
            (exempt if skip else decay).append(parameter)
    return AdamW([dict(params=decay, weight_decay=config['weight_decay']),
                  dict(params=exempt, weight_decay=0.0)],
                 lr=config['learning_rate'], betas=tuple(config['adam_betas']),
                 eps=config['adam_epsilon'], fused=True)


def create_trainer(config, model, tokenizer, accelerator, adapter):
    """Connect the reconstruction trainer to the checkpoint loop."""
    return ReconstructionTrainer(config, model, tokenizer.pad_token_id, accelerator)


class ReconstructionTrainer:
    """Train a causal LM using only the unmasked text and document endings."""

    def __init__(self, config, model, pad_id, accelerator):
        from transformers import get_scheduler

        self.accelerator = accelerator
        self.pad_id = pad_id
        self.max_grad_norm = config['max_grad_norm']
        optimizer = create_optimizer(model, config)
        # Step the schedule exactly once per global update, independent of world size.
        self.lr_scheduler = get_scheduler(config['scheduler'], optimizer,
                                          num_warmup_steps=config['warmup_steps'],
                                          num_training_steps=config['max_steps'])
        self.model, self.optimizer = accelerator.prepare(model, optimizer)
        self.global_step = 0

    def train_step(self, batches):
        """Weight uneven rank and microbatch losses by the global count of targets."""
        import torch

        acc = self.accelerator
        counts = torch.stack([batch['labels'][:, 1:].ne(-100).sum() for batch in batches])
        total = acc.reduce(counts.sum(), reduction='sum')
        num_targets = total.item()
        if not num_targets:
            raise ValueError('No reconstruction targets in this update')
        loss_sum = torch.zeros((), device=acc.device)
        correct = torch.zeros_like(total)
        context = torch.zeros_like(total)
        for i, batch in enumerate(batches):
            sync = nullcontext() if i == len(batches) - 1 else acc.no_sync(self.model)
            with sync:
                # Liger computes cross entropy without materializing full vocabulary logits.
                output = self.model(**batch, return_token_accuracy=True, use_cache=False)
                weighted = output.loss * (counts[i] / total)
                # DDP averages gradients. Restore the global token-weighted sum.
                acc.backward(weighted * acc.num_processes)
            loss_sum += weighted.detach()
            accuracy = getattr(output, 'token_accuracy', None)
            if accuracy is not None:
                correct += (accuracy.detach() * counts[i]).long()
            context += batch['input_ids'].numel()
            if self.pad_id is not None:
                context -= (batch['input_ids'].eq(self.pad_id) & batch['labels'].eq(-100)).sum()
            del output

        norm = acc.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        loss = acc.reduce(loss_sum, reduction='sum').item()
        if not math.isfinite(loss) or not math.isfinite(norm.item()):
            raise FloatingPointError('Non-finite FCP loss or gradient norm')
        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        hits, tokens = acc.reduce(torch.stack([correct, context]), reduction='sum').tolist()
        return dict(ntp_loss=loss, combined_loss=loss, contrastive_loss=0.0,
                    perplexity=math.exp(min(loss, 20)), grad_norm=norm.item(),
                    token_accuracy=hits / num_targets, num_trainable_tokens=num_targets,
                    num_context_tokens=tokens)
