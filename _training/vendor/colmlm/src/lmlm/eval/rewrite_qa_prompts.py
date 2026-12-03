"""Rewrite QA questions into knowledge-completion prompts using the OpenAI API.

By default uses standard (synchronous) chat completions. Pass --use_batch to
use the Batch API instead (50% cheaper, but asynchronous with up to 24h delay).

If the output file already exists and is non-empty the script exits early,
so it is safe to call repeatedly from a shell loop.

Usage:
    OPENAI_API_KEY=... python src/lmlm/eval/rewrite_qa_prompts.py \
        --input_path output/eval/popqa/popqa_prompts.jsonl \
        --output_path output/eval/popqa/popqa_prompts_rewritten.jsonl

    # Batch API (cheaper, async):
    OPENAI_API_KEY=... python src/lmlm/eval/rewrite_qa_prompts.py \
        --input_path output/eval/popqa/popqa_prompts.jsonl \
        --output_path output/eval/popqa/popqa_prompts_rewritten.jsonl \
        --use_batch true
"""

import io
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import openai
import pyrallis

# Gemini's OpenAI-compatible endpoint (https://ai.google.dev/gemini-api/docs/openai).
_GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


_SYSTEM_INSTRUCTION = (
    "You are given a natural-language question. "
    "Rewrite it into a cloze-style knowledge completion sentence that preserves the meaning of the question. "
    "Do not answer the question.\n\n"
    "The rewritten sentence must end with a single blank \"____\".\n"
    "Do not use question form.\n"
    "Do not add extra information.\n"
    "Do not change the meaning of the original question.\n\n"
    "Examples:\n"
)

ICL_EXAMPLES = {
    "popqa": [
        "Original: What is Ufa the capital of?\n"
        "Rewritten: Ufa is the capital of ____\n\n"
        "Original: Who was the director of Black Book?\n"
        "Rewritten: Black Book was directed by ____\n\n"
        "Original: In what country is Dharapani?\n"
        "Rewritten: Dharapani is in ____\n\n"
        "Original: What sport does Noy Castillo play?\n"
        "Rewritten: Noy Castillo plays the sport of ____\n"
    ],
    "triviaqa": [
        "Original: In April 1963, Lester Bowles Pearson became Prime Minister of which country?\n"
        "Rewritten: In April 1963, Lester Bowles Pearson became Prime Minister of ____\n\n"
        "Original: Which US President was born Lesley Lynch King Jr?\n"
        "Rewritten: Lesley Lynch King Jr. was born as the future US President known as ____\n\n"
        "Original: Fort Ville-Marie was the original name of which Canadian city?\n"
        "Rewritten: Fort Ville-Marie was the original name of the Canadian city of ____\n\n"
        "Original: What is Marge Simpson's maiden name?\n"
        "Rewritten: Marge Simpson's maiden name is ____\n"
    ],
    "nq": [
        "Original: what disney movie has the song a whole new world\n"
        "Rewritten: The Disney movie that has the song A Whole New World is ____\n\n"
        "Original: when was the decimal currency system introduced in india\n"
        "Rewritten: The decimal currency system was introduced in India on ____\n\n"
        "Original: who are the hosts of australian ninja warrior\n"
        "Rewritten: The hosts of Australian Ninja Warrior are ____\n\n"
        "Original: when would the priest enter the holy of holies\n"
        "Rewritten: The priest would enter the Holy of Holies ____\n\n"
        "Original: which individual or group has the power to propose an amendment to the federal constitution\n"
        "Rewritten: An amendment to the federal constitution can be proposed by ____\n"
    ],
    "simpleqa": [
        "Original: Who received the IEEE Frank Rosenblatt Award in 2010?\n"
        "Rewritten: The IEEE Frank Rosenblatt Award in 2010 was received by ____\n\n"
        "Original: What's the name of the women's liberal arts college in Cambridge, Massachusetts?\n"
        "Rewritten: The name of the women's liberal arts college in Cambridge, Massachusetts is ____\n\n"
        "Original: In whose honor was the Leipzig 1877 tournament organized?\n"
        "Rewritten: The Leipzig 1877 tournament was organized in honor of ____\n\n"
        "Original: What day, month, and year was Carrie Underwood's album 'Cry Pretty' released?\n"
        "Rewritten: Carrie Underwood's album 'Cry Pretty' was released on ____\n\n"
        "Original: How many total lunar eclipses were there in 1982?\n"
        "Rewritten: The total number of lunar eclipses in 1982 was ____\n"
    ],
}
# SimpleQA Verified shares SimpleQA's question style -> reuse its cloze ICL examples.
ICL_EXAMPLES["simpleqa_verified"] = ICL_EXAMPLES["simpleqa"]

_POLL_INTERVAL_S = 60


@dataclass
class RewriteQAPromptsConfig:
    input_path: Path
    output_path: Path
    dataset_name: str = "popqa"  # used to select ICL examples; one of: popqa, triviaqa, nq
    # API provider: "openai" or "gemini" (native google-genai SDK).
    provider: str = "openai"
    model: str = "gpt-4o-mini"  # for gemini, pass e.g. gemini-2.5-flash / gemini-3-flash-preview
    max_tokens: int = 256
    use_batch: bool = False
    # Cost/latency knobs (forwarded to the chat-completions call).
    use_flex: bool = False  # service_tier="flex": cheaper, higher latency
    reasoning_effort: Optional[str] = None  # minimal/low/medium/high; works for both providers
    thinking_level: Optional[str] = None  # gemini-3 native thinking; gemini-2.5 → use reasoning_effort
    base_url: Optional[str] = None  # override the API base URL
    # Fixed sampling seed for reproducibility. The Gemini OpenAI-compat endpoint rejects
    # `seed`, so provider="gemini" uses the native google-genai SDK (which accepts seed +
    # service_tier + thinking_config). For provider="openai" it is the top-level `seed`.
    seed: Optional[int] = None
    max_workers: int = 1  # concurrent rewrite requests (large sets, e.g. TriviaQA 17,944)


# OpenAI-style reasoning_effort -> native Gemini thinking_budget (tokens) for gemini-2.5.
_REASONING_EFFORT_TO_BUDGET = {"minimal": 0, "low": 1024, "medium": 8192, "high": 24576}
_MAX_TRIES = 6  # per-record retry budget for transient API errors (429 / 5xx)


def _make_client(config: RewriteQAPromptsConfig):
    """Native google-genai client for gemini (so `seed` is accepted), else OpenAI client."""
    if config.provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("provider='gemini' requires the GEMINI_API_KEY environment variable.")
        from google import genai
        return genai.Client(api_key=api_key)
    return openai.OpenAI(base_url=config.base_url)


def _extra_call_kwargs(config: RewriteQAPromptsConfig) -> dict:
    """Cost/latency kwargs to splat into the OpenAI chat.completions.create call."""
    kwargs: dict = {}
    if config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = config.reasoning_effort
    if config.use_flex:
        kwargs["service_tier"] = "flex"
    if config.seed is not None:
        kwargs["seed"] = config.seed
    return kwargs


def _gemini_config(config: RewriteQAPromptsConfig, system_instruction: str):
    """Native GenerateContentConfig mirroring the OpenAI knobs (seed + flex + thinking)."""
    from google.genai import types
    kw: dict = {"max_output_tokens": config.max_tokens, "system_instruction": system_instruction}
    if config.seed is not None:
        kw["seed"] = config.seed
    if config.use_flex:
        kw["service_tier"] = "flex"
    if config.thinking_level is not None:
        kw["thinking_config"] = types.ThinkingConfig(thinking_level=config.thinking_level)
    elif config.reasoning_effort is not None:
        budget = _REASONING_EFFORT_TO_BUDGET.get(config.reasoning_effort)
        if budget is not None:
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
    return types.GenerateContentConfig(**kw)


def _make_messages(question: str, dataset: str) -> list[dict]:
    if dataset not in ICL_EXAMPLES:
        raise ValueError(f"Unknown dataset: {dataset}. Must be one of: {list(ICL_EXAMPLES)}")
    return [
        {"role": "system", "content": _SYSTEM_INSTRUCTION + "\n\n" + "\n".join(ICL_EXAMPLES[dataset])},
        {"role": "user", "content": f"Original: {question}\nRewritten:"},
    ]


def _rewrite_standard(client, records: list[dict], config: RewriteQAPromptsConfig) -> list[str]:
    if config.dataset_name not in ICL_EXAMPLES:
        raise ValueError(f"Unknown dataset: {config.dataset_name}. Must be one of: {list(ICL_EXAMPLES)}")
    extra_kwargs = _extra_call_kwargs(config)
    gemini_sys = None
    gemini_cfg = None
    if config.provider == "gemini":
        gemini_sys = _SYSTEM_INSTRUCTION + "\n\n" + "\n".join(ICL_EXAMPLES[config.dataset_name])
        gemini_cfg = _gemini_config(config, gemini_sys)

    def _raw(rec: dict) -> str:
        if config.provider == "gemini":
            resp = client.models.generate_content(
                model=config.model,
                contents=f"Original: {rec['prompt']}\nRewritten:",
                config=gemini_cfg,
            )
            try:
                return (resp.text or "").strip()
            except Exception:
                return ""
        response = client.chat.completions.create(
            model=config.model,
            max_completion_tokens=config.max_tokens,
            messages=_make_messages(rec["prompt"], config.dataset_name),
            **extra_kwargs,
        )
        return (response.choices[0].message.content or "").strip()

    def _one(rec: dict) -> str:
        # Retry transient errors (429 / 5xx incl. the flex tier's 503 "high demand")
        # with exponential backoff; an empty result on the last try falls through.
        import time as _time
        last_exc = None
        for attempt in range(1, _MAX_TRIES + 1):
            try:
                out = _raw(rec)
                if out:
                    return out
            except Exception as e:
                last_exc = e
                code = getattr(e, "status_code", None) or getattr(e, "code", None)
                non_retryable = isinstance(code, int) and 400 <= code < 500 and code != 429
                if non_retryable or attempt >= _MAX_TRIES:
                    break
            _time.sleep(min(2 ** (attempt - 1), 30))
        if last_exc is not None:
            print(f"  [WARNING] giving up after {_MAX_TRIES} tries: {last_exc}")
        return ""

    results: list[str] = [""] * len(records)
    if config.max_workers <= 1:
        for i, rec in enumerate(records):
            results[i] = _one(rec)
            if not results[i]:
                print(f"  [WARNING] empty output for record {i}: {rec['prompt']!r}")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(records)} done")
        return results

    from concurrent.futures import ThreadPoolExecutor, as_completed
    done = 0
    with ThreadPoolExecutor(max_workers=config.max_workers) as ex:
        fut_to_idx = {ex.submit(_one, rec): i for i, rec in enumerate(records)}
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                print(f"  [WARNING] record {i} failed: {e}")
                results[i] = ""
            if not results[i]:
                print(f"  [WARNING] empty output for record {i}")
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(records)} done")
    return results


def _rewrite_batch(client: openai.OpenAI, records: list[dict], config: RewriteQAPromptsConfig) -> list[str]:
    print(f"Submitting {len(records)} questions to batch API ({config.model}) ...")

    batch_lines = []
    for i, rec in enumerate(records):
        batch_lines.append(json.dumps({
            "custom_id": str(i),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": config.model,
                "max_completion_tokens": config.max_tokens,
                "messages": _make_messages(rec["prompt"], config.dataset_name),
            },
        }))

    batch_bytes = "\n".join(batch_lines).encode()
    uploaded = client.files.create(
        file=("batch_input.jsonl", io.BytesIO(batch_bytes), "application/jsonl"),
        purpose="batch",
    )
    print(f"Uploaded batch file: {uploaded.id}")

    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    print(f"Batch submitted: {batch.id}  (status: {batch.status})")

    while batch.status not in ("completed", "failed", "expired", "cancelled"):
        time.sleep(_POLL_INTERVAL_S)
        batch = client.batches.retrieve(batch.id)
        counts = batch.request_counts
        print(f"  status={batch.status}  completed={counts.completed}/{counts.total}")

    if batch.status != "completed":
        raise RuntimeError(f"Batch ended with status: {batch.status}")

    result_bytes = client.files.content(batch.output_file_id).content
    result_map: dict[str, str] = {}
    for line in result_bytes.decode().splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        custom_id = obj["custom_id"]
        if obj.get("error"):
            print(f"  [WARNING] batch error for id {custom_id}: {obj['error']}")
            result_map[custom_id] = ""
            continue
        rewritten = obj["response"]["body"]["choices"][0]["message"]["content"] or ""
        rewritten = rewritten.strip()
        if not rewritten:
            print(f"  [WARNING] empty batch output for id {custom_id}")
        result_map[custom_id] = rewritten

    return [result_map.get(str(i), "") for i in range(len(records))]


@pyrallis.wrap()
def main(config: RewriteQAPromptsConfig) -> None:
    if config.provider not in ("openai", "gemini"):
        raise ValueError(f"provider must be 'openai' or 'gemini', got {config.provider!r}")
    if config.reasoning_effort is not None and config.thinking_level is not None:
        raise ValueError(
            "Set only one of --reasoning_effort / --thinking_level (they both control "
            "thinking and the Gemini endpoint rejects requests that set both)."
        )
    if config.use_batch and config.provider == "gemini":
        raise ValueError(
            "The Gemini OpenAI-compatible endpoint does not support the Batch API. "
            "Use --use_flex true for cheaper Gemini inference instead of --use_batch."
        )

    client = _make_client(config)

    if config.output_path.exists() and config.output_path.stat().st_size > 0:
        print(f"Output already exists at {config.output_path}, skipping.")
        return

    records: list[dict] = []
    with config.input_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if config.use_batch:
        rewritten_list = _rewrite_batch(client, records, config)
    else:
        print(f"Rewriting {len(records)} questions via standard API "
              f"({config.provider}:{config.model}) ...")
        rewritten_list = _rewrite_standard(client, records, config)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out:
        for rec, rewritten in zip(records, rewritten_list):
            out_rec = dict(rec)
            out_rec["question"] = rec["prompt"]
            out_rec["prompt"] = rewritten.replace("____", "").rstrip(". ").rstrip()
            out.write(json.dumps(out_rec) + "\n")

    print(f"Done. {len(records)} records written to {config.output_path}")


if __name__ == "__main__":
    main()
