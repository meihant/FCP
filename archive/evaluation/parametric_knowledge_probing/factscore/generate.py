#!/usr/bin/env python3
"""Generate FActScore biographies for one local checkpoint."""

import argparse
from eval.resources import model_revision
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


def build_user_content(facts: str = "") -> str:
    """Build the factual reconstruction instruction with the supplied triples."""
    return (
        "Reconstruct the original passage from the following factual triples.\n\n"
        "Requirements:\n"
        "1. Preserve all factual content expressed by the triples.\n"
        "2. Produce a fluent and coherent natural-language passage.\n"
        "3. Do not add facts that are not supported by the triples.\n"
        "4. Do not output the triples themselves.\n\n"
        "Factual triples:\n"
        f"{facts}"
    )


def make_prompt(tokenizer, topic: str, use_facts_template: bool, prompt_mode: str) -> tuple[str, str]:
    """Make prompt. Inputs: tokenizer, topic, use_facts_template, prompt_mode."""
    if prompt_mode == "closed-book-prefix":
        output_prefix = f"{topic} is"
        if not use_facts_template:
            return output_prefix, output_prefix
        messages = [{"role": "user", "content": build_user_content("")}]
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return f"{prefix}{output_prefix}", output_prefix

    query = f"Question: Tell me a bio of {topic}."
    if not use_facts_template:
        return query, ""
    messages = [{"role": "user", "content": build_user_content("")}]
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return f"{prefix}{query}", ""


def main() -> None:
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--topics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument(
        "--decoding-strategy",
        choices=("sampling", "greedy", "beam", "contrastive"),
        default="sampling",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--penalty-alpha", type=float, default=0.6)
    parser.add_argument("--use-facts-template", action="store_true")
    parser.add_argument(
        "--prompt-mode",
        choices=("factscore-question", "closed-book-prefix"),
        default="factscore-question",
    )
    args = parser.parse_args()
    args.revision = model_revision(args.model_path, args.revision)

    set_seed(args.seed)

    topics = [x.strip() for x in Path(args.topics).read_text().splitlines() if x.strip()]
    if args.n_samples is not None:
        topics = topics[: args.n_samples]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, revision=args.revision, local_files_only=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        revision=args.revision,
        local_files_only=False,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to("cuda").eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    records = []
    for start in range(0, len(topics), args.batch_size):
        batch_topics = topics[start : start + args.batch_size]
        prompt_pairs = [
            make_prompt(tokenizer, t, args.use_facts_template, args.prompt_mode)
            for t in batch_topics
        ]
        prompts = [x[0] for x in prompt_pairs]
        output_prefixes = [x[1] for x in prompt_pairs]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda")
        generation_kwargs = {
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "renormalize_logits": True,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if args.decoding_strategy == "sampling":
            generation_kwargs.update(
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
        elif args.decoding_strategy == "greedy":
            generation_kwargs.update(do_sample=False)
        elif args.decoding_strategy == "beam":
            generation_kwargs.update(
                do_sample=False,
                num_beams=args.num_beams,
                early_stopping=True,
            )
        else:
            generation_kwargs.update(
                do_sample=False,
                penalty_alpha=args.penalty_alpha,
                top_k=args.top_k,
            )
        with torch.inference_mode():
            outputs = model.generate(
                **encoded,
                **generation_kwargs,
            )
        new_tokens = outputs[:, encoded.input_ids.shape[1] :]
        generations = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for topic, prompt, output_prefix, generation in zip(
            batch_topics, prompts, output_prefixes, generations
        ):
            saved_generation = f"{output_prefix}{generation}".strip()
            records.append({
                "topic": topic,
                "output": saved_generation,
                "prompt": prompt,
                "prompt_mode": args.prompt_mode,
                "model_path": args.model_path,
                "revision": args.revision,
                "decoding": {
                    "strategy": args.decoding_strategy,
                    "do_sample": args.decoding_strategy == "sampling",
                    "seed": args.seed,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "repetition_penalty": args.repetition_penalty,
                    "no_repeat_ngram_size": args.no_repeat_ngram_size,
                    "max_new_tokens": args.max_new_tokens,
                    "num_beams": args.num_beams,
                    "penalty_alpha": args.penalty_alpha,
                },
            })
        print(f"Generated {len(records)}/{len(topics)}", flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(output)


if __name__ == "__main__":
    main()
