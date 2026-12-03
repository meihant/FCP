"""Main training script for LMLM pretraining.

Usage:
    # Single GPU
    uv run -m lmlm.colmlm.train --config_path path/to/config.yaml

    # Multi-GPU via accelerate
    uv run accelerate launch -m lmlm.colmlm.train --config_path path/to/config.yaml
"""

from pathlib import Path
from typing import Optional

import pyrallis
import wandb
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import broadcast_object_list, set_seed
from loguru import logger
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM

from annotation.training.common import init_logging
from annotation.training.dataset_utils import log_dataloader_samples_to_wandb
from lmlm.colmlm.config import LMLMConfig
from lmlm.colmlm.dataset import (
    CONTEXT_MASK_NAMES,
    LMLMDataCollator,
    LMLMRetrieverStreamingDataset,
    pack_lmlm_dataset,
)
from lmlm.colmlm.tokenizer_utils import setup_tokenizer
from lmlm.colmlm.trainer import LMLMTrainer, _get_torch_dtype
from lmlm.training_common import CheckpointMeta


def _apply_liger_kernel_for_model(model_type: str) -> None:
    """Apply Liger kernel monkey-patches for the given model type.

    Must be called *before* model instantiation so that the patched
    classes are used when building the model.
    """
    from liger_kernel.transformers import _apply_liger_kernel
    _apply_liger_kernel(model_type)


def _build_model(config: LMLMConfig) -> AutoModelForCausalLM:
    """Initialize the model according to config.model init mode."""
    torch_dtype = _get_torch_dtype(config.modeling.model.torch_dtype)

    if config.modeling.model.finetune_checkpoint is not None:
        model = AutoModelForCausalLM.from_pretrained(
            config.modeling.model.finetune_checkpoint,
            dtype=torch_dtype,
            trust_remote_code=config.modeling.model.trust_remote_code,
            attn_implementation=config.modeling.model.attn_implementation,
        )
    else:
        source = (
            config.modeling.model.architecture_name_or_path
            if config.modeling.model.architecture_name_or_path is not None
            else str(config.modeling.model.model_config_path)
        )
        arch_config = AutoConfig.from_pretrained(
            source,
            trust_remote_code=config.modeling.model.trust_remote_code,
        )
        if config.modeling.model.attn_implementation is not None:
            arch_config._attn_implementation = config.modeling.model.attn_implementation
        model = AutoModelForCausalLM.from_config(arch_config, dtype=torch_dtype)

    return model


def _init_wandb(config: LMLMConfig, resume_meta: CheckpointMeta | None = None) -> None:
    """Initialize wandb on the main process, following the project convention."""
    from lmlm.training_common import ResumeMode

    if not config.logging.disable:
        config.logging.output_parent_dir.mkdir(exist_ok=True, parents=True)

    # Determine wandb resume mode
    is_continuing = config.resume.mode == ResumeMode.CONTINUE
    if is_continuing and resume_meta is not None and not config.resume.new_wandb_run:
        wandb_resume = "must"
        wandb_id = resume_meta.wandb_run_id
        wandb_name = None  # Don't override name when resuming
    else:
        wandb_resume = "never"
        wandb_id = config.logging.wandb_run_id
        wandb_name = config.logging.wandb_run_name

    # noinspection PyTypeChecker
    wandb.init(
        project=config.logging.wandb_project_name,
        reinit=True,
        name=wandb_name,
        id=wandb_id,
        tags=config.logging.wandb_tags,
        job_type=config.logging.wandb_job_type,
        entity=config.logging.wandb_entity,
        dir=str(config.logging.output_parent_dir / config.logging.wandb_project_name),
        mode="disabled" if config.logging.disable else None,
        resume=wandb_resume,
    )

    if not is_continuing or config.resume.new_wandb_run:
        config.set_output_dir_to_wandb_run_name()
    # When continuing (same wandb run), output_dir is restored from checkpoint metadata

    wandb.config.update({"raw_config": pyrallis.encode(config)}, allow_val_change=True)
    from lmlm.training_common import log_config_artifact
    log_config_artifact(config)
    wandb.define_metric("train/global_step")
    wandb.define_metric("*", step_metric="train/global_step", step_sync=True)

    if resume_meta is not None and wandb_resume == "never":
        from lmlm.training_common import (
            copy_wandb_history_to_current_run,
            resolve_wandb_history_source,
        )
        source_run_path = resolve_wandb_history_source(config.resume, resume_meta)
        if source_run_path is not None:
            copy_wandb_history_to_current_run(
                source_run_path=source_run_path,
                max_step=resume_meta.global_step,
            )


@pyrallis.wrap()
def main(config: LMLMConfig) -> None:
    import os
    from lmlm.training_common import (
        ResumeMode, CheckpointMeta, validate_continue_mode,
        apply_cooldown_config, apply_data_resume_state,
    )

    # Opt PyTorch's CUDA allocator into expandable_segments BEFORE any CUDA
    # context is created (Accelerator() below initializes CUDA). This is an
    # allocator-policy change only -- it does not affect training dynamics --
    # and cuts reserved-but-unallocated fragmentation substantially. Respect an
    # explicit PYTORCH_CUDA_ALLOC_CONF already set in the environment.
    if config.training.cuda_alloc_conf_expandable_segments:
        existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments" not in existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
                f"{existing},expandable_segments:True".lstrip(",")
                if existing else "expandable_segments:True"
            )

    # When embeddings_only=True is used on a path that ends up in backward (e.g.
    # the Phase-2 Q-grad-on path), lm_head's params don't get gradients in that
    # call. DDP's default find_unused_parameters=False would then hang waiting
    # on them. Enabling find_unused_parameters=True at the DDP wrap pays a small
    # graph-trace cost per forward but lets the reducer skip unused params.
    from accelerate import DistributedDataParallelKwargs
    accel_kwargs = []
    if config.training.ddp_find_unused_parameters:
        accel_kwargs.append(DistributedDataParallelKwargs(find_unused_parameters=True))
    accelerator = Accelerator(
        mixed_precision="bf16" if config.training.bf16 else ("fp16" if config.training.fp16 else "no"),
        dataloader_config=DataLoaderConfiguration(dispatch_batches=False),
        kwargs_handlers=accel_kwargs,
    )
    num_gpus = accelerator.num_processes

    set_seed(config.training.seed)

    # Resolve attn_implementation for this GPU: flash_attention_4 downgrades to
    # flash_attention_2 (or sdpa) on non-Hopper/Blackwell GPUs so the same config trains
    # anywhere. Mutate the config so every downstream model-build path uses the resolved value.
    from lmlm.flash_attn_4_utils import resolve_attn_implementation
    _resolved_attn = resolve_attn_implementation(config.modeling.model.attn_implementation)
    if _resolved_attn != config.modeling.model.attn_implementation and accelerator.is_main_process:
        logger.warning(
            f"attn_implementation resolved {config.modeling.model.attn_implementation!r} "
            f"-> {_resolved_attn!r} for this GPU."
        )
    config.modeling.model.attn_implementation = _resolved_attn

    # --- Load resume metadata if resuming ---
    resume_meta: CheckpointMeta | None = None
    if config.resume.mode != ResumeMode.NONE:
        resume_meta = CheckpointMeta.load(config.resume.checkpoint_path)
        if config.resume.mode == ResumeMode.CONTINUE:
            validate_continue_mode(resume_meta)
            # Restore output dir from checkpoint so new checkpoints land alongside the
            # existing ones. When starting a new wandb run we instead leave output_dir
            # at its default so set_output_dir_to_wandb_run_name (called from _init_wandb)
            # produces .../<project>/<new-run-name> rather than nesting under the old run.
            if not config.resume.new_wandb_run:
                config.output_dir = Path(resume_meta.output_dir)
        elif config.resume.mode == ResumeMode.COOLDOWN:
            apply_cooldown_config(
                config.cooldown, config.optimizer, config.training,
                resume_meta=resume_meta,
            )

        # Auto-set finetune_checkpoint from resume checkpoint for model loading.
        # Applies to both CONTINUE and COOLDOWN: the base weights are loaded via
        # ``_build_model`` from ``finetune_checkpoint``. The
        # ``LMLMConfig.__post_init__`` cross-check guarantees all three
        # model-init fields are None on the resume path.
        config.modeling.model.finetune_checkpoint = str(config.resume.checkpoint_path)

    is_resuming = config.resume.mode == ResumeMode.CONTINUE

    # --- WandB + output dir (main process only, then broadcast) ---
    output_dir_container: list[Optional[Path]] = [None]
    if accelerator.is_main_process:
        _init_wandb(config, resume_meta)
        config.output_dir.mkdir(exist_ok=is_resuming, parents=True)
        output_dir_container[0] = config.output_dir
        init_logging(
            output_parent_dir=config.output_dir,
            logger_subdir=config.logging.logger_subdir,
        )
        logger.info(f"=== LMLM Pretraining ===")
        if is_resuming:
            logger.info(f"Resuming from checkpoint: {config.resume.checkpoint_path}")
        if config.resume.mode == ResumeMode.COOLDOWN:
            logger.info(f"Cooldown phase from checkpoint: {config.resume.checkpoint_path}")
        logger.info(f"Output directory: {config.output_dir}")
        logger.info(f"Number of processes: {num_gpus}")
    else:
        wandb.init(mode="disabled")

    broadcast_object_list(output_dir_container, from_process=0)
    config.output_dir = output_dir_container[0]

    # --- Dump config ---
    if accelerator.is_main_process:
        config_dump_path = config.output_dir / "training_config.yaml"
        with open(config_dump_path, "w") as f:
            pyrallis.dump(config, f)
        logger.info(f"Saved config to {config_dump_path}")

    # --- Tokenizer ---
    with accelerator.main_process_first():
        tokenizer, fact_start_id, fact_end_id, fact_q_id = setup_tokenizer(
            model_name_or_path=config.modeling.model.tokenizer_name_or_path,
            use_same_fact_q_token=config.modeling.model.use_same_fact_q_token,
            trust_remote_code=config.modeling.model.trust_remote_code,
        )
    if accelerator.is_main_process:
        logger.info(
            f"Special token IDs — FACT_START: {fact_start_id}, "
            f"FACT_END: {fact_end_id}, FACT_Q: {fact_q_id}"
        )

    # --- Liger Kernel (must be applied before model init) ---
    if config.training.use_liger_kernel:
        model_source = (
                config.modeling.model.finetune_checkpoint
                or config.modeling.model.architecture_name_or_path
                or str(config.modeling.model.model_config_path)
        )
        source_config = AutoConfig.from_pretrained(
            model_source, trust_remote_code=config.modeling.model.trust_remote_code,
        )
        if config.modeling.model.attn_implementation is not None:
            source_config._attn_implementation = config.modeling.model.attn_implementation
        _apply_liger_kernel_for_model(source_config.model_type)
        if accelerator.is_main_process:
            logger.info(f"Applied Liger kernel for model type: {source_config.model_type}")

    # --- Model ---
    with accelerator.main_process_first():
        model = _build_model(config)
    model.resize_token_embeddings(len(tokenizer))

    # --- FlashAttention-4: install the hybrid FA4/FA2 varlen dispatcher (FA4 for the
    # long-sequence context forward, FA2 for the short-sequence question/HN forward) and
    # pin FA4's max_seqlen so its CuTeDSL kernel compiles once and stays warm.
    if config.modeling.model.attn_implementation == "flash_attention_4":
        from lmlm.flash_attn_4_utils import setup_flash_attention_4
        setup_flash_attention_4(config.data.max_seq_length, config.data.max_question_length)
        if accelerator.is_main_process:
            logger.info(
                f"FlashAttention-4: hybrid dispatch (FA4 context / FA2 questions), "
                f"max_seqlen pinned to {config.data.max_seq_length}, on-disk compile cache enabled."
            )

    if config.modeling.model.freeze_base_model:
        model.requires_grad_(False)
        if accelerator.is_main_process:
            logger.info(
                "freeze_base_model=True: set requires_grad=False on all base-LM parameters."
            )

    if config.modeling.model.gradient_checkpointing:
        if config.modeling.model.freeze_base_model and accelerator.is_main_process:
            logger.warning(
                "gradient_checkpointing=True has no benefit when freeze_base_model=True "
                "(no backbone gradients) and PyTorch may emit a 'None of the inputs have "
                "requires_grad=True' warning. Consider setting gradient_checkpointing=false."
            )
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if accelerator.is_main_process:
        logger.info(f"Model loaded. Vocab size: {len(tokenizer)}, Parameters: {model.num_parameters():,}")

    # --- Datasets ---
    if accelerator.is_main_process:
        logger.info(f"Creating training dataset from {config.data.train_data_dir}")
    pt_train_dataset = LMLMRetrieverStreamingDataset(
        data_dir=config.data.train_data_dir,
        tokenizer=tokenizer,
        fact_start_id=fact_start_id,
        fact_end_id=fact_end_id,
        fact_q_id=fact_q_id,
        max_seq_length=config.data.max_seq_length,
        max_question_length=config.data.max_question_length,
        annotated_text_column=config.data.annotated_text_column,
        id_column=config.data.id_column,
        rank=accelerator.process_index,
        world_size=num_gpus,
        shuffle=True,
        shuffle_buffer_size=config.data.shuffle_buffer_size,
        seed=config.training.seed,
        count_num_samples=config.data.count_train_num_samples,
        max_parallel_shards=config.data.max_parallel_shards,
        mask_question_prefix=config.data.mask_question_prefix,
        question_prompt_template=config.data.question_prompt_template,
    )

    # --- Set data resume state if applicable ---
    # The returned dict is threaded into LMLMTrainer so that the
    # all-shards-exhausted branch (which advances _gen_epoch and resets
    # epoch_samples to 0) stays in sync with the trainer's counters.
    data_resume_result = apply_data_resume_state(
        resume_meta=resume_meta,
        resume_mode=config.resume.mode,
        cooldown=config.cooldown,
        resume_data=config.resume.resume_data,
        dataset=pt_train_dataset,
        is_main_process=accelerator.is_main_process,
        current_data_dir=str(config.data.train_data_dir),
    )

    # Clamp num_workers so we don't have idle workers with no shards
    num_process_shards = len(pt_train_dataset.shard_files[accelerator.process_index:: num_gpus])
    num_workers = min(config.data.num_workers, num_process_shards)
    num_train_shards = num_gpus * max(1, num_workers)

    # Convert to HF IterableDataset
    hf_train_dataset = pt_train_dataset.as_hf_iterable_dataset(num_shards=num_train_shards)
    hf_train_dataset = hf_train_dataset.shuffle(
        seed=config.training.seed, buffer_size=config.data.shuffle_buffer_size,
    )

    if config.training.padding_free_packing:
        train_dataset = pack_lmlm_dataset(hf_train_dataset, config.data.max_seq_length,
                                          batch_size=config.data.shuffle_buffer_size)
        train_dataset = train_dataset.shuffle(
            seed=config.training.seed, buffer_size=config.data.shuffle_buffer_size,
        )
        if accelerator.is_main_process:
            logger.info(f"Packed training dataset with BFD (max_seq_length={config.data.max_seq_length})")
    else:
        train_dataset = hf_train_dataset

    collator = LMLMDataCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_seq_length=config.data.max_seq_length,
        max_question_length=config.data.max_question_length,
        pad_to_multiple_of=config.data.pad_to_multiple_of,
        padding_free=config.training.padding_free_packing,
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.per_device_train_batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4 if num_workers > 0 else None,
        # persistent_workers=True: the generator cycles internally; no
        # main-process state needs to propagate to workers at epoch
        # boundaries.  Worker respawn at the boundary caused first-batch
        # latency skew > NCCL watchdog.
        persistent_workers=num_workers > 0,
    )

    eval_dataloader: Optional[DataLoader] = None
    if config.data.val_data_dir is not None:
        if accelerator.is_main_process:
            logger.info(f"Creating eval dataset from {config.data.val_data_dir}")
        pt_eval_dataset = LMLMRetrieverStreamingDataset(
            data_dir=config.data.val_data_dir,
            tokenizer=tokenizer,
            fact_start_id=fact_start_id,
            fact_end_id=fact_end_id,
            fact_q_id=fact_q_id,
            max_seq_length=config.data.max_seq_length,
            max_question_length=config.data.max_question_length,
            annotated_text_column=config.data.annotated_text_column,
            id_column=config.data.id_column,
            rank=accelerator.process_index,
            world_size=num_gpus,
            shuffle=False,
            seed=config.training.seed,
            count_num_samples=config.data.count_val_num_samples,
            mask_question_prefix=config.data.mask_question_prefix,
            question_prompt_template=config.data.question_prompt_template,
        )

        # Convert to HF IterableDataset (no shuffle for eval)
        hf_eval_dataset = pt_eval_dataset.as_hf_iterable_dataset_in_memory(
            num_shards_per_rank=max(1, config.data.num_workers),
            seed=config.training.seed,
            shuffle=False,
        )

        if config.training.eval_padding_free_packing:
            eval_dataset = pack_lmlm_dataset(hf_eval_dataset, config.data.max_seq_length)
            if accelerator.is_main_process:
                logger.info(f"Packed eval dataset with BFD (max_seq_length={config.data.max_seq_length})")
        else:
            eval_dataset = hf_eval_dataset

        eval_collator = LMLMDataCollator(
            pad_token_id=tokenizer.pad_token_id,
            max_seq_length=config.data.max_seq_length,
            max_question_length=config.data.max_question_length,
            pad_to_multiple_of=config.data.pad_to_multiple_of,
            padding_free=config.training.eval_padding_free_packing,
        )
        eval_num_workers = min(config.data.num_workers, num_process_shards)
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=config.training.per_device_eval_batch_size,
            collate_fn=eval_collator,
            num_workers=eval_num_workers,
            pin_memory=True,
            prefetch_factor=4 if eval_num_workers > 0 else None,
            persistent_workers=eval_num_workers > 0,
        )

    # --- Trainer ---
    trainer = LMLMTrainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        accelerator=accelerator,
        fact_start_id=fact_start_id,
        fact_end_id=fact_end_id,
        fact_q_id=fact_q_id,
        resume_meta=resume_meta,
        train_dataset=pt_train_dataset,
        data_resume_result=data_resume_result,
    )

    # --- Log first dataloader samples ---
    if accelerator.is_main_process:
        logger.info("Logging first dataloader samples to wandb...")
        # Always use the original PyTorch dataset with a padded collator so
        # that individual (unpacked) samples are logged readably.
        sample_collator = LMLMDataCollator(
            pad_token_id=tokenizer.pad_token_id,
            max_seq_length=config.data.max_seq_length,
            max_question_length=config.data.max_question_length,
            pad_to_multiple_of=config.data.pad_to_multiple_of,
            padding_free=False,
        )
        sample_dataloader = DataLoader(
            pt_train_dataset,
            batch_size=config.training.per_device_train_batch_size,
            collate_fn=sample_collator,
        )
        log_dataloader_samples_to_wandb(
            sample_dataloader,
            tokenizer,
            num_samples=3,
            task_type="generative",
            extra_fields=["labels"] + CONTEXT_MASK_NAMES,
        )

    # --- Train ---
    trainer.train()

    if accelerator.is_main_process:
        logger.info("Training complete!")
        if wandb.run is not None:
            wandb.finish()

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
