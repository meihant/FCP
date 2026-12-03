"""Unified evaluation script for LMLM models (steps 2–4 of eval_flow.md).

Computes static, normalized, and dynamic perplexity for a given checkpoint
and dataset in a single run. Orchestrates:
  1. Static & normalized perplexity on the target dataset.
  2. Retrieval index building from the background dataset.
  3. Dynamic replacement (question generation / retrieval) on the target dataset.
  4. Dynamic perplexity on the replaced dataset.

Supports LMLM-asker (sentence-transformer index + question generation) and
LMLM-retriever (hidden-state index + batched forward passes).

Output directories (index, dynamic dataset) are derived automatically from
``output_dir``. Use ``cleanup: true`` to delete intermediates after the report.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/full_eval.py \\
        --config_path src/lmlm/eval/configs/full_eval/lmlm_asker.yaml
"""
import gc
import json
import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import pyrallis
import torch
from loguru import logger
from transformers import AutoModelForCausalLM

from annotation.annotate.sharded_cache import ShardedAnnotationsOutput
from annotation.training.dataset_utils import load_generative_dataset
from common import register_pyrallis_encoders
from lmlm.eval.batched_retriever_dynamic_replace import (
    BatchedRetrieverDynamicReplaceConfig,
    process_all_samples_batched,
)
from lmlm.eval.compute_perplexity import (
    ModelType,
    PerplexityConfig,
    run_perplexity,
)
from lmlm.eval.vllm_asker_dynamic_replace import (
    VLLMAskerDynamicReplaceConfig,
    run_vllm_asker_dynamic_replace,
)
from lmlm.index.build_index import (
    IndexBuildSettings,
    _build_asker_index,
    _build_retriever_index,
    AskerBuildConfig,
    RetrieverBuildConfig,
    IndexBuildConfig,
)
from lmlm.index.core import IndexType
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index
from lmlm.lmlm_asker.checkpoint import load_asker_tokenizer
from lmlm.colmlm.checkpoint import (
    RetrieverCheckpoint,
    load_retriever_checkpoint,
)

register_pyrallis_encoders()
pyrallis.encode.register(IndexType, lambda x: x.name)


# ---------------------------------------------------------------------------
# Evaluation model type (asker / retriever only; baseline has no dynamic step)
# ---------------------------------------------------------------------------

class EvalModelType(str, Enum):
    LMLM_ASKER = "lmlm_asker"
    COLMLM = "colmlm"


pyrallis.encode.register(EvalModelType, lambda x: x.name)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AskerSettings:
    """Asker-specific settings for index building and dynamic replacement."""
    encoder_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    encoder_batch_size: int = 64
    encoder_device: Optional[str] = None

    # vLLM engine (used for dynamic replacement question generation)
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    seed: int = 42

    # Question generation
    max_question_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0

    # Dynamic replacement batch size
    dynamic_batch_size: int = 64


@dataclass
class RetrieverSettings:
    """Retriever-specific settings for index building and dynamic replacement."""
    index_batch_size: int = 64
    dynamic_batch_size: int = 64


@dataclass
class FullEvalConfig:
    model_path: str
    model_type: EvalModelType
    target_dataset_path: Path
    output_dir: Path
    background_dataset_path: Optional[Path] = None
    prebuilt_index_path: Optional[Path] = None

    # Common model settings
    max_seq_length: int = 4096
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    device: str = "cuda"
    annotated_text_column: str = "annotated_text"
    text_column: str = "text"

    # Perplexity computation
    ppl_batch_size: int = 4
    ppl_num_workers: int = 0

    # Index building
    index: IndexBuildSettings = field(default_factory=IndexBuildSettings)
    index_num_workers: int = 4

    # Retrieval
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    drop_below_threshold_facts: bool = False
    index_load: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    # Mode-specific sub-configs
    asker: AskerSettings = field(default_factory=AskerSettings)
    retriever: RetrieverSettings = field(default_factory=RetrieverSettings)

    # Whether to delete intermediate outputs (index, dynamic dataset) after report
    cleanup: bool = False

    @property
    def index_path(self) -> Path:
        if self.prebuilt_index_path is not None:
            return self.prebuilt_index_path
        return self.output_dir / "index"

    @property
    def dynamic_dataset_path(self) -> Path:
        return self.output_dir / "dynamic_dataset"

    @property
    def report_path(self) -> Path:
        return self.output_dir / "report.json"


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_outputs_do_not_exist(config: FullEvalConfig) -> None:
    """Raise if any derived output path already exists."""
    paths_to_check = [
        (config.dynamic_dataset_path, "Dynamic dataset output"),
        (config.report_path, "Report file"),
    ]
    if config.prebuilt_index_path is None:
        paths_to_check.insert(0, (config.index_path, "Index output"))
    for path, label in paths_to_check:
        if path.exists():
            raise FileExistsError(
                f"{label} already exists at {path}. "
                f"Remove it or choose a different output_dir."
            )


# ---------------------------------------------------------------------------
# Perplexity helper
# ---------------------------------------------------------------------------

def _make_ppl_config(
        config: FullEvalConfig,
        dataset_path: Path,
) -> PerplexityConfig:
    """Construct a PerplexityConfig from the unified config."""
    model_type = (
        ModelType.LMLM_ASKER
        if config.model_type == EvalModelType.LMLM_ASKER
        else ModelType.COLMLM
    )
    return PerplexityConfig(
        model_path=config.model_path,
        dataset_path=dataset_path,
        model_type=model_type,
        batch_size=config.ppl_batch_size,
        max_seq_length=config.max_seq_length,
        torch_dtype=config.torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
        annotated_text_column=config.annotated_text_column,
        num_workers=config.ppl_num_workers,
        device=config.device,
    )


# ---------------------------------------------------------------------------
# Retriever dynamic replacement (wraps batched_retriever_dynamic_replace.py)
# ---------------------------------------------------------------------------

def _run_retriever_dynamic_replacement(
        checkpoint: RetrieverCheckpoint,
        config: FullEvalConfig,
        device: torch.device,
) -> None:
    """Run batched dynamic replacement for the LMLM-retriever model."""
    logger.info(f"Loading index from {config.index_path}")
    index = load_index(config.index_path, config.index_load)
    logger.info(f"Index loaded: {index.total_vectors:,} vectors")

    # Build a BatchedRetrieverDynamicReplaceConfig for compatibility
    batched_config = BatchedRetrieverDynamicReplaceConfig(
        model_path=config.model_path,
        dataset_path=config.target_dataset_path,
        index_path=config.index_path,
        output_path=config.dynamic_dataset_path,
        annotated_text_column=config.annotated_text_column,
        text_column=config.text_column,
        max_seq_length=config.max_seq_length,
        torch_dtype=config.torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
        device=config.device,
        retrieval_top_k=config.retrieval_top_k,
        similarity_threshold=config.similarity_threshold,
        drop_below_threshold_facts=config.drop_below_threshold_facts,
        index=config.index_load,
        batch_size=config.retriever.dynamic_batch_size,
    )

    logger.info(f"Loading target dataset from {config.target_dataset_path}")
    df = load_generative_dataset(config.target_dataset_path)
    logger.info(f"Loaded {len(df)} samples")

    all_samples: list[dict] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        annotated_text = row[config.annotated_text_column]
        original_text = row.get(config.text_column, "")
        sample_id = str(row.get("id", idx))
        if not annotated_text:
            continue
        all_samples.append({
            "sample_id": sample_id,
            "annotated_text": annotated_text,
            "original_text": original_text,
        })
    logger.info(f"Prepared {len(all_samples)} samples")

    output = ShardedAnnotationsOutput(output_dir=config.dynamic_dataset_path)
    output.save_llm_details({
        "mode": "retriever_batched",
        "model_path": config.model_path,
        "index_path": str(config.index_path),
    })

    result_texts = process_all_samples_batched(
        checkpoint=checkpoint,
        all_sample_data=all_samples,
        index=index,
        config=batched_config,
        device=device,
    )

    new_annotations: dict[str, dict] = {}
    num_processed = 0
    num_failed = 0
    for sample_data, new_text in zip(all_samples, result_texts):
        sample_id = sample_data["sample_id"]
        original_text = sample_data["original_text"]
        if new_text is not None:
            new_annotations[sample_id] = {
                "text": original_text,
                "annotated_text": new_text,
            }
            num_processed += 1
        else:
            num_failed += 1

        if len(new_annotations) >= 100:
            output.save_annotations(new_annotations)
            new_annotations = {}

    if new_annotations:
        output.save_annotations(new_annotations)

    logger.info(f"Dynamic replacement complete: {num_processed} succeeded, {num_failed} failed")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _print_report(
        config: FullEvalConfig,
        static_results: dict,
        dynamic_results: dict,
) -> dict:
    """Print and return the unified evaluation report."""
    report = {
        "model_type": config.model_type.value,
        "model_path": config.model_path,
        "target_dataset_path": str(config.target_dataset_path),
        "background_dataset_path": str(config.background_dataset_path) if config.background_dataset_path else None,
        "prebuilt_index_path": str(config.prebuilt_index_path) if config.prebuilt_index_path else None,
        "static_perplexity": static_results["static_perplexity"],
        "static_avg_loss": static_results["static_avg_loss"],
        "normalized_perplexity": static_results["normalized_perplexity"],
        "normalized_avg_loss": static_results["normalized_avg_loss"],
        "dynamic_perplexity": dynamic_results["static_perplexity"],
        "dynamic_avg_loss": dynamic_results["static_avg_loss"],
        "dynamic_normalized_perplexity": dynamic_results["normalized_perplexity"],
        "dynamic_normalized_avg_loss": dynamic_results["normalized_avg_loss"],
        "static_tokens": static_results["static_tokens"],
        "total_samples": static_results["total_samples"],
    }

    logger.info("=" * 60)
    logger.info("EVALUATION REPORT")
    logger.info("=" * 60)
    logger.info(f"Model:   {config.model_path}")
    logger.info(f"Type:    {config.model_type.value}")
    logger.info(f"Target:  {config.target_dataset_path}")
    if config.background_dataset_path:
        logger.info(f"Background: {config.background_dataset_path}")
    if config.prebuilt_index_path:
        logger.info(f"Prebuilt index: {config.prebuilt_index_path}")
    logger.info(f"Samples: {report['total_samples']}  |  Static tokens: {report['static_tokens']}")
    logger.info("-" * 60)
    logger.info(
        f"Static perplexity:              {report['static_perplexity']:.4f}  (loss: {report['static_avg_loss']:.6f})")
    logger.info(
        f"Normalized perplexity:          {report['normalized_perplexity']:.4f}  (loss: {report['normalized_avg_loss']:.6f})")
    logger.info(
        f"Dynamic perplexity:             {report['dynamic_perplexity']:.4f}  (loss: {report['dynamic_avg_loss']:.6f})")
    logger.info(
        f"Dynamic normalized perplexity:  {report['dynamic_normalized_perplexity']:.4f}  (loss: {report['dynamic_normalized_avg_loss']:.6f})")
    logger.info("=" * 60)

    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: FullEvalConfig) -> None:
    logger.info(f"Model type: {config.model_type.value}")
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Target dataset: {config.target_dataset_path}")
    if config.background_dataset_path:
        logger.info(f"Background dataset: {config.background_dataset_path}")
    if config.prebuilt_index_path:
        logger.info(f"Prebuilt index: {config.prebuilt_index_path}")
    logger.info(f"Output dir: {config.output_dir}")
    logger.info(f"Cleanup: {config.cleanup}")

    if config.prebuilt_index_path is None and config.background_dataset_path is None:
        raise ValueError("Either background_dataset_path or prebuilt_index_path must be provided.")
    if config.prebuilt_index_path is not None and not config.prebuilt_index_path.exists():
        raise FileNotFoundError(f"prebuilt_index_path does not exist: {config.prebuilt_index_path}")

    # --- Validate outputs ---
    _validate_outputs_do_not_exist(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    torch_dtype = _get_torch_dtype(config.torch_dtype)

    # =====================================================================
    # LMLM-ASKER flow
    # =====================================================================
    if config.model_type == EvalModelType.LMLM_ASKER:
        # --- Load model for perplexity ---
        logger.info("Loading asker tokenizer and model...")
        tokenizer, ann_ids = load_asker_tokenizer(config.model_path, config.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
        )
        model.to(device)
        model.eval()
        logger.info(f"Model loaded. Parameters: {model.num_parameters():,}")

        # --- Step 1: Static & normalized perplexity ---
        logger.info("=" * 60)
        logger.info("STEP 1/4: Computing static & normalized perplexity...")
        logger.info("=" * 60)
        ppl_config = _make_ppl_config(config, config.target_dataset_path)
        static_results = run_perplexity(model, tokenizer, ann_ids, ppl_config, device)
        logger.info(f"Static PPL: {static_results['static_perplexity']:.4f}  |  "
                    f"Normalized PPL: {static_results['normalized_perplexity']:.4f}")

        # Free HF model before vLLM takes over GPU
        del model
        gc.collect()
        torch.cuda.empty_cache()

        # --- Step 2: Build asker index (skipped if prebuilt_index_path is set) ---
        if config.prebuilt_index_path is None:
            logger.info("=" * 60)
            logger.info("STEP 2/4: Building asker index...")
            logger.info("=" * 60)
            index_build_config = IndexBuildConfig(
                dataset_path=config.background_dataset_path,
                output_path=config.index_path,
                annotated_text_column=config.annotated_text_column,
                num_workers=config.index_num_workers,
                index=config.index,
                asker=AskerBuildConfig(
                    encoder_model_name=config.asker.encoder_model_name,
                    encoder_device=config.asker.encoder_device,
                    encoder_batch_size=config.asker.encoder_batch_size,
                ),
                retriever=None,
            )
            _build_asker_index(index_build_config)
        else:
            logger.info(f"Skipping index build — using prebuilt index at {config.prebuilt_index_path}")

        # --- Step 3: Dynamic replacement (vLLM) ---
        logger.info("=" * 60)
        logger.info("STEP 3/4: Running dynamic replacement (vLLM)...")
        logger.info("=" * 60)
        vllm_config = VLLMAskerDynamicReplaceConfig(
            model_path=config.model_path,
            dataset_path=config.target_dataset_path,
            index_path=config.index_path,
            output_path=config.dynamic_dataset_path,
            annotated_text_column=config.annotated_text_column,
            text_column=config.text_column,
            max_seq_length=config.max_seq_length,
            tensor_parallel_size=config.asker.tensor_parallel_size,
            gpu_memory_utilization=config.asker.gpu_memory_utilization,
            max_model_len=config.asker.max_model_len,
            seed=config.asker.seed,
            trust_remote_code=config.trust_remote_code,
            max_question_tokens=config.asker.max_question_tokens,
            temperature=config.asker.temperature,
            top_p=config.asker.top_p,
            retrieval_top_k=config.retrieval_top_k,
            similarity_threshold=config.similarity_threshold,
            index=config.index_load,
            batch_size=config.asker.dynamic_batch_size,
        )
        run_vllm_asker_dynamic_replace(vllm_config)
        gc.collect()
        torch.cuda.empty_cache()

        # --- Step 4: Dynamic perplexity (reload HF model) ---
        logger.info("=" * 60)
        logger.info("STEP 4/4: Computing dynamic perplexity...")
        logger.info("=" * 60)
        logger.info("Reloading HF model for dynamic perplexity...")
        model = AutoModelForCausalLM.from_pretrained(
            config.model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
        )
        model.to(device)
        model.eval()
        dyn_ppl_config = _make_ppl_config(config, config.dynamic_dataset_path)
        dynamic_results = run_perplexity(model, tokenizer, ann_ids, dyn_ppl_config, device)
        logger.info(f"Dynamic PPL: {dynamic_results['static_perplexity']:.4f}  |  "
                    f"Dynamic Normalized PPL: {dynamic_results['normalized_perplexity']:.4f}")

    # =====================================================================
    # LMLM-RETRIEVER flow
    # =====================================================================
    elif config.model_type == EvalModelType.COLMLM:
        # --- Load checkpoint (once) ---
        logger.info("Loading retriever checkpoint...")
        checkpoint = load_retriever_checkpoint(
            checkpoint_path=config.model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
            device=device,
        )
        logger.info(f"Model loaded. Parameters: {checkpoint.model.num_parameters():,}")

        # --- Step 2: Static & normalized perplexity ---
        logger.info("=" * 60)
        logger.info("STEP 1/4: Computing static & normalized perplexity...")
        logger.info("=" * 60)
        ppl_config = _make_ppl_config(config, config.target_dataset_path)
        static_results = run_perplexity(
            checkpoint.model, checkpoint.tokenizer, checkpoint.token_ids, ppl_config, device,
        )
        logger.info(f"Static PPL: {static_results['static_perplexity']:.4f}  |  "
                    f"Normalized PPL: {static_results['normalized_perplexity']:.4f}")
        gc.collect()
        torch.cuda.empty_cache()
        # --- Step 2b: Build retriever index (skipped if prebuilt_index_path is set) ---
        if config.prebuilt_index_path is None:
            logger.info("=" * 60)
            logger.info("STEP 2/4: Building retriever index...")
            logger.info("=" * 60)
            index_build_config = IndexBuildConfig(
                dataset_path=config.background_dataset_path,
                output_path=config.index_path,
                annotated_text_column=config.annotated_text_column,
                num_workers=config.index_num_workers,
                index=config.index,
                asker=None,
                retriever=RetrieverBuildConfig(
                    model_path=config.model_path,
                    torch_dtype=config.torch_dtype,
                    trust_remote_code=config.trust_remote_code,
                    attn_implementation=config.attn_implementation,
                    max_seq_length=config.max_seq_length,
                    device=config.device,
                    batch_size=config.retriever.index_batch_size,
                ),
            )
            _build_retriever_index(index_build_config)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            logger.info(f"Skipping index build — using prebuilt index at {config.prebuilt_index_path}")

        # --- Step 3: Dynamic replacement ---
        logger.info("=" * 60)
        logger.info("STEP 3/4: Running dynamic replacement...")
        logger.info("=" * 60)
        _run_retriever_dynamic_replacement(checkpoint, config, device)
        gc.collect()
        torch.cuda.empty_cache()

        # --- Step 4: Dynamic perplexity ---
        logger.info("=" * 60)
        logger.info("STEP 4/4: Computing dynamic perplexity...")
        logger.info("=" * 60)
        dyn_ppl_config = _make_ppl_config(config, config.dynamic_dataset_path)
        dynamic_results = run_perplexity(
            checkpoint.model, checkpoint.tokenizer, checkpoint.token_ids, dyn_ppl_config, device,
        )
        logger.info(f"Dynamic PPL: {dynamic_results['static_perplexity']:.4f}  |  "
                    f"Dynamic Normalized PPL: {dynamic_results['normalized_perplexity']:.4f}")

    # --- Report ---
    report = _print_report(config, static_results, dynamic_results)

    # Save report
    config.report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config.report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report saved to {config.report_path}")

    # --- Cleanup ---
    if config.cleanup:
        logger.info("Cleaning up intermediate outputs...")
        paths_to_clean = [config.dynamic_dataset_path]
        if config.prebuilt_index_path is None:
            paths_to_clean.insert(0, config.index_path)
        for path in paths_to_clean:
            if path.exists():
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
                logger.info(f"  Removed {path}")
        logger.info("Cleanup complete. Report preserved at {}", config.report_path)


if __name__ == "__main__":
    main()
