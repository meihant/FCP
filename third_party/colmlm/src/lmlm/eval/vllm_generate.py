"""vLLM-based batched text generation for regular language models.

Straightforward text generation using vLLM — no retrieval, no annotation
tokens. Suitable for models trained with the LM baseline (see lmlm.lm_baseline).

Input:  JSONL file with one {"prompt": "..."} per line.
Output: JSONL file with {"prompt": "...", "text": "..."} per line,
        where "text" is the full text (prompt + generated continuation).

Usage:
    uv run python -m lmlm.eval.vllm_generate --config_path path/to/config.yaml
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis
from loguru import logger
from tqdm import tqdm
from vllm import LLM, SamplingParams

from common import register_pyrallis_encoders
from lmlm.eval._utils import load_prompts

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VLLMGenerateConfig:
    model_path: str
    prompts_path: Path
    output_path: Path

    # vLLM engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    seed: int = 42
    trust_remote_code: bool = False

    # Generation
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    # Batching
    batch_size: int = 64


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: VLLMGenerateConfig) -> None:
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Prompts: {config.prompts_path}")

    # Load prompts
    prompts = load_prompts(config.prompts_path)
    logger.info(f"Loaded {len(prompts)} prompts")

    # Initialize vLLM
    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.seed,
        trust_remote_code=config.trust_remote_code,
    )
    logger.info("vLLM engine initialized")

    params = SamplingParams(
        n=1,
        temperature=config.temperature if config.temperature > 0 else 0.0,
        top_p=config.top_p,
        repetition_penalty=config.repetition_penalty,
        max_tokens=config.max_new_tokens,
    )

    # Process in batches
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[dict] = []

    for batch_start in tqdm(range(0, len(prompts), config.batch_size), desc="Generating"):
        batch_prompts = prompts[batch_start:batch_start + config.batch_size]
        outputs = llm.generate(batch_prompts, sampling_params=params, use_tqdm=False)

        for prompt, output in zip(batch_prompts, outputs):
            generated_text = output.outputs[0].text
            all_results.append({
                "prompt": prompt,
                "text": prompt + generated_text,
            })

    # Save results
    with config.output_path.open("w") as f:
        for record in all_results:
            f.write(json.dumps(record) + "\n")

    logger.info(f"Done: {len(all_results)} prompts generated")
    logger.info(f"Output saved to {config.output_path}")


if __name__ == "__main__":
    main()
