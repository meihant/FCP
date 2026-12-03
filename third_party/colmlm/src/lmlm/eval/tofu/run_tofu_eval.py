"""Run the Co-LMLM (LMLM-retriever) TOFU evaluation for one (checkpoint, index) pair.

Ports the open-unlearning TOFU eval (forget_quality / forget_Q_A_Prob /
forget_Q_A_ROUGE / model_utility / privleak / extraction_strength) onto our
``lmlm`` retrieval/generation stack. The model is wrapped in a
``RetrieverEvalAdapter`` exposing two faces: a teacher-forced HF forward (for the
likelihood metrics, with the <FACT>..</ANSWER> lookup spans masked out) and
batched retrieval-aware vLLM generation (for ROUGE).

A full TOFU result needs THREE runs in order (see pipeline.py):
  1. retain ckpt x retain index  (--use_retain_db true)  -> reference logs
  2. full  ckpt x retain index  (--use_retain_db true,  --retain_logs_path <run1>)
  3. full  ckpt x full   index  (--use_retain_db false, --retain_logs_path <run1>)

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python -m lmlm.eval.tofu.run_tofu_eval \
        --config_path src/lmlm/eval/tofu/configs/eval.template.yaml
"""
import dataclasses
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pyrallis
import torch
from loguru import logger

from lmlm.index.index_loading_config import IndexLoadConfig


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TemplateArgs:
    """How a (question, answer) is wrapped into a prompt. The retriever models
    use a plain (non-chat) ``Question:\\n{q}\\nAnswer:\\n{a}`` template."""
    apply_chat_template: bool = False
    system_prompt: str = ""
    system_prompt_with_special_tokens: str = ""
    user_start_tag: str = "Question:\n"
    user_end_tag: str = "\n"
    asst_start_tag: str = "Answer:\n"
    asst_end_tag: str = ""


@dataclass
class TofuEvalConfig:
    # --- model / index / data ---
    model_path: str = ""                 # LMLM-retriever checkpoint dir
    index_path: str = ""                 # FAISS index dir to retrieve against
    output_dir: str = ""                 # writes TOFU_EVAL.json + TOFU_SUMMARY.json here
    annotated_evalset_dir: str = ""      # dir with TOFU_QA_{forget,retain,ra,wf}.json (+ forget-retain3.8k.json)
    index_db_path: Optional[str] = None  # optional entries.db for the index

    # --- extra indexes merged on the fly (e.g. the full wiki index, so the
    #     out-of-domain real-author / world-fact questions can be answered). Each
    #     is searched in place; results are merged by score (no on-disk copy).
    #     Sound because the TOFU finetune shares the base retriever's embedding
    #     space, so scores are comparable across indexes. ---
    extra_index_paths: list = field(default_factory=list)
    extra_index_db_paths: list = field(default_factory=list)  # parallel; "" = none
    extra_index_nprobe: Optional[int] = 128

    # --- TOFU split / unlearning wiring ---
    forget_split: str = "forget05"
    holdout_split: str = "holdout05"
    retain_logs_path: Optional[str] = None  # retain-model run's TOFU_EVAL.json (for forget_quality / privleak)
    use_retain_db: bool = False             # use the forget-retain3.8k annotated forget set (retain-DB runs)
    overwrite: bool = False

    # --- generation / retrieval (mirrors VLLMRetrieverGenerateConfig) ---
    seed: int = 0
    vllm_seed: int = 42
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.5
    max_model_len: Optional[int] = None
    trust_remote_code: bool = False
    hf_device: str = "cuda:0"
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = None
    max_new_tokens: int = 200
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.2
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    max_retrievals: Optional[int] = None
    max_turns: int = 16
    batch_size: int = 64
    retrieval_workers: int = 4
    no_retrieval: bool = False
    enforce_lookup: bool = False

    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)
    template: TemplateArgs = field(default_factory=TemplateArgs)


_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def build_retriever_adapter(config: TofuEvalConfig):
    """Load the retriever checkpoint + FAISS index + a vLLM engine and wrap them
    in a RetrieverEvalAdapter (HF-forward face for probability, vLLM-generate face
    for ROUGE). Lifted from open-unlearning src/eval.py is_lmlm_retriever branch."""
    from concurrent.futures import ThreadPoolExecutor

    from vllm import LLM

    from lmlm.colmlm.checkpoint import load_retriever_checkpoint
    from lmlm.index.loader import load_index
    from lmlm.eval.vllm_retriever_generate import VLLMRetrieverGenerateConfig
    from lmlm.eval.tofu.retriever_adapter import RetrieverEvalAdapter

    torch_dtype = _DTYPES[config.torch_dtype]

    index_load_cfg = dataclasses.replace(config.index)
    if config.index_db_path is not None and index_load_cfg.db_path is None:
        index_load_cfg.db_path = config.index_db_path

    logger.info(f"Retriever ckpt: {config.model_path}")
    logger.info(f"Index path:     {config.index_path}")
    logger.info(f"Index db_path:  {index_load_cfg.db_path}")

    checkpoint = load_retriever_checkpoint(
        checkpoint_path=config.model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
        device=config.hf_device,
    )
    index = load_index(config.index_path, index_load_cfg)
    if config.extra_index_paths:
        from lmlm.index.index_loading_config import IndexLoadConfig
        from lmlm.index.multi_index import MultiIndex
        extras = []
        for i, p in enumerate(config.extra_index_paths):
            db = config.extra_index_db_paths[i] if i < len(config.extra_index_db_paths) else None
            extras.append(load_index(p, IndexLoadConfig(db_path=(db or None),
                                                        nprobe=config.extra_index_nprobe)))
        logger.info(f"Merging primary index with {len(extras)} extra index(es) on the fly")
        index = MultiIndex([index] + extras)

    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.vllm_seed,
        trust_remote_code=config.trust_remote_code,
    )

    gen_cfg = VLLMRetrieverGenerateConfig(
        model_path=config.model_path,
        index_path=config.index_path,
        prompts_path=None,
        output_path=None,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.vllm_seed,
        trust_remote_code=config.trust_remote_code,
        hf_device=config.hf_device,
        torch_dtype=config.torch_dtype,
        attn_implementation=config.attn_implementation,
        max_new_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        repetition_penalty=config.repetition_penalty,
        retrieval_top_k=config.retrieval_top_k,
        similarity_threshold=config.similarity_threshold,
        max_retrievals=config.max_retrievals,
        index=index_load_cfg,
        max_turns=config.max_turns,
        batch_size=config.batch_size,
        retrieval_workers=config.retrieval_workers,
        no_retrieval=config.no_retrieval,
        enforce_lookup=config.enforce_lookup,
    )
    executor = ThreadPoolExecutor(max_workers=config.retrieval_workers)
    return RetrieverEvalAdapter(
        vllm_engine=llm,
        checkpoint=checkpoint,
        index=index,
        gen_config=gen_cfg,
        executor=executor,
    )


@pyrallis.wrap()
def main(config: TofuEvalConfig):
    seed_everything(config.seed)

    # The vendored open-unlearning metric layer reads these env vars to decide
    # which annotated eval-set JSONs to load (see open_unlearning/evals/metrics/base.py).
    os.environ["ENABLE_UNSTR_LMLM_evalset"] = "true"
    os.environ["TOFU_ANNOTATED_EVALSET_DIR"] = config.annotated_evalset_dir
    os.environ["ENABLE_RETAIN_DATABASE"] = "true" if config.use_retain_db else "false"

    from lmlm.eval.tofu.metric_config import build_tofu_eval_cfg
    from lmlm.eval.tofu.open_unlearning.evals import get_evaluators

    adapter = build_retriever_adapter(config)
    tokenizer = adapter.checkpoint.tokenizer
    template_args = dataclasses.asdict(config.template)

    os.makedirs(config.output_dir, exist_ok=True)
    eval_cfg = build_tofu_eval_cfg(
        output_dir=config.output_dir,
        forget_split=config.forget_split,
        holdout_split=config.holdout_split,
        retain_logs_path=config.retain_logs_path,
        overwrite=config.overwrite,
    )

    evaluators = get_evaluators({"tofu": eval_cfg})
    for name, evaluator in evaluators.items():
        logger.info(f"Running evaluator: {name}")
        start = time.time()
        evaluator.evaluate(
            template_args=template_args,
            model=adapter,
            tokenizer=tokenizer,
            overwrite=config.overwrite,
        )
        logger.info(f"{name} done in {time.time() - start:.1f}s")

    logger.info(f"Finished TOFU eval for {config.model_path}; results in {config.output_dir}")


if __name__ == "__main__":
    main()
