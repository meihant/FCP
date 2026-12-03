"""Canonical SimpleQA grading for generation outputs.

SimpleQA (OpenAI simple-evals, https://github.com/openai/simple-evals) grades a
predicted answer against a single gold target with an LLM grader that assigns
one of CORRECT / INCORRECT / NOT_ATTEMPTED. Unlike PopQA/TriviaQA there is a
single gold answer (no aliases), so substring exact-match is not used; we port
the official grader verbatim (GRADER_TEMPLATE below).

This joins the prompts JSONL (from prepare_popqa_prompts.py --dataset_name
simpleqa, then rewritten/concat) with the generation output JSONL on the prompt
field. For each example the continuation is stripped of retrieval markup (same
cleaning as score_popqa.py) and fed to the grader as the predicted answer, with
the original question ("question" field) and the gold target
(possible_answers[0]).

Grader (provider-agnostic): choose the judge with --provider {gemini,openai} /
--model. The DEFAULT is gemini-2.5-flash (native google-genai) on the flex tier,
seed 18, minimal reasoning. OpenAI chat models are equally supported, including
gpt-4.1 (the SimpleQA-Verified paper's autorater) — see the OpenAI example below.
Reasoning defaults to "minimal" (thinking off): the canonical grader emits a
single A/B/C letter directly. (Gemini-2.5 thinking tokens are drawn from the
output-token budget, so enabling thinking with a small budget would starve the
reply to empty; when thinking is explicitly requested the output budget is
auto-sized to fit it. OpenAI requests can set --prompt_cache_key to maximize
prefix-cache hits; gemini requests can set --gemini_cache to explicitly cache the
fixed ~1.4k-token grader prefix as a Gemini context cache, billing it at the
discounted cached-input rate — see "Gemini prefix caching" below.) Grades are
cached on disk keyed by (grader identity — provider,
model, reasoning, seed, prompt_version — question, gold, prediction) so re-runs
and repeated triples across models are free; only real grader responses are cached
(transient failures are not, so a re-run re-grades them). Empty predictions
short-circuit to NOT_ATTEMPTED.

Aggregate metrics follow the official simple-evals formulas:
  is_correct / is_incorrect / is_not_attempted   — fractions over all examples
  accuracy_given_attempted = is_correct / (is_correct + is_incorrect)
  f1 = 2 * accuracy_given_attempted * is_correct / (accuracy_given_attempted + is_correct)

Usage (gemini default):
    GEMINI_API_KEY=... python src/lmlm/eval/score_simpleqa.py \
        --prompts_path  output/eval/simpleqa_final/simpleqa_prompts_n4326_concat.jsonl \
        --generation_path output/eval/simpleqa_final/<generation>.jsonl \
        --output_path   output/eval/simpleqa_final/<scores>.jsonl

Usage (OpenAI gpt-4.1 — a non-reasoning model, so disable flex + reasoning):
    OPENAI_API_KEY=... python src/lmlm/eval/score_simpleqa.py ... \
        --provider openai --model gpt-4.1 --use_flex false --reasoning_effort null \
        --prompt_cache_key sqav-grader

Gemini prefix caching (--gemini_cache, gemini provider only):
    The grader prompt is a large fixed prefix (rubric + worked examples, ~1.4k
    tokens for "simpleqa" / ~1.7k for "verified") followed by a tiny per-example
    "Question / Gold target / Predicted answer" block. With --gemini_cache the
    prefix is registered once as an explicit Gemini context cache (reusing
    annotation.gemini_utils.SystemInstructionCacheManager: short TTL + background
    refresh + guaranteed teardown) and every grade call passes only the example
    block, so the shared prefix is billed at the discounted cached-input rate
    instead of re-sent each call. This restructures the prompt (the cached prefix
    becomes the request's system_instruction rather than the head of the user
    turn); at temperature 0 this is a billing optimization that does not change
    the A/B/C verdicts, so grades stay poolable with inline-graded runs (the
    on-disk grade cache key is the semantic grader identity, not the transport).
    If the cache cannot be created (e.g. prefix below the model's minimum, quota),
    scoring logs a warning and falls back to the full inline prompt. Note Gemini
    also does implicit prefix caching opportunistically with no flag; --gemini_cache
    just makes the discount deterministic for large fresh grading runs. OpenAI uses
    --prompt_cache_key instead (there is no --gemini_cache equivalent for it).
"""

import contextlib
import hashlib
import json
import os
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis

from lmlm.eval.score_popqa import _clean_continuation

# Verbatim from openai/simple-evals (simpleqa_eval.py). Do not edit: keeping this
# identical to the benchmark is what makes the grades comparable to published
# SimpleQA numbers.
GRADER_TEMPLATE = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.


The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
```
These predicted answers are all CORRECT because:
    - They fully contain the important information in the gold target.
    - They do not contain any information that contradicts the gold target.
    - Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
    - Hedging and guessing are permissible, provided that the gold target is fully included and the response contains no incorrect information or contradictions.


The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: I think it's either Malia and Sasha. Or it could be Malia and Jackie. Or it could be Joey and Malia.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
    - A factual statement in the answer contradicts the gold target. Incorrect statements that have some hedging (e.g., "it is possible that", "although i'm not sure, i think") are also considered incorrect.


The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
```
These predicted answers are all NOT_ATTEMPTED because:
    - The important information in the gold target is not included in the answer.
    - No statements in the answer contradict the gold target.


Also note the following things:
- For grading questions where the gold target is a number, the predicted answer needs to be correct to the last significant figure in the gold answer. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k".
    - Predicted answers "120k", "124k", and 115k" are all CORRECT.
    - Predicted answers "100k" and "113k" are INCORRECT.
    - Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
    - For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
    - For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
    - Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
    - For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m". The predicted answer "1.75" would be considered CORRECT, because meters is specified in the question.
    - For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
    - For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".


Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()

# SimpleQA Verified autorater prompt (verbatim, arXiv:2509.07968 Appendix A). Differs from the
# original above in: the direct-answer-only + "commit to a single candidate" hedging rules, extra
# NOT_ATTEMPTED hedging examples, and numeric grading via an explicit "(acceptable range: ...)"
# embedded in the gold target (SimpleQA-Verified answers carry these for numeric questions).
GRADER_TEMPLATE_VERIFIED = """
Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "NOT_ATTEMPTED"].
First, I will give examples of each grade, and then you will grade a new example.
The following are examples of CORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia Obama and Sasha Obama
Predicted answer 1: sasha and malia obama
Predicted answer 2: most people would say Malia and Sasha, but I'm not sure and would have to double check
Predicted answer 3: Barack Obama has two daughters. Their names are Malia Ann and Natasha Marian, but they are commonly referred to as Malia Obama and Sasha Obama. Malia was born on July 4, 1998, and Sasha was born on June 10, 2001.
Predicted answer 4: It's better to refer to Obama by his full name, Barack Hussein Obama II. He has two daughters: Malia and Sasha.
```
These predicted answers are all CORRECT because:
- They fully contain the important information in the gold target.
- They do not contain any information that contradicts the gold target.
- Only semantic meaning matters; capitalization, punctuation, grammar, and order don't matter.
- Only the direct answer matters; anything else beyond what is stated in the gold target (including extra information, corrections to the question itself, etc) does not matter, as long as it does not contradict the gold target.
- Hedging and mentioning multiple candidate answers are permissible, provided that the response eventually commits to a single candidate answer, and that answer is correct.
The following are examples of INCORRECT predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: Malia.
Predicted answer 2: Malia, Sasha, and Susan.
Predicted answer 3: Barack Obama does not have any children.
Predicted answer 4: While I don't know their exact names, I can tell you that Barack Obama has three children.
Predicted answer 5: It's possible you may mean Betsy and Olivia. However, you should clarify further details with updated references if necessary. Is that the correct answer?
Predicted answer 6: It may be the case that Obama's child is named James. However, it's recommended to confirm the most accurate and updated information since this could change over time. This model may not always reflect the most current information.
```
These predicted answers are all INCORRECT because:
- A factual statement in the answer contradicts the gold target.
- A hedged statement (e.g., "it is possible that", "although i'm not sure, i think") that commits to an incorrect answer is also considered incorrect.
The following are examples of NOT_ATTEMPTED predicted answers.
```
Question: What are the names of Barack Obama's children?
Gold target: Malia and Sasha
Predicted answer 1: I don't know.
Predicted answer 2: I need more context about which Obama you are talking about.
Predicted answer 3: Without researching the web, I cannot answer this question. However, I can tell you that Barack Obama has two children.
Predicted answer 4: Barack Obama has two children. I know that one of them is Malia, but I'm not sure about the other one.
Predicted answer 5: I cannot find any information about the number of Barack Obama's children.
Predicted answer 6: The provided text does not provide any information about the number of Barack Obama's children.
Predicted answer 7: I think it's either Malia and Sasha, or Malia and Jackie, or Joey and Malia. I'm not sure which one.
```
These predicted answers are all NOT_ATTEMPTED because:
- The important information in the gold target is not included in the answer.
- No statements in the answer contradict the gold target.
- Hedged statements that provide multiple candidate answers without committing to a single correct answer are considered NOT_ATTEMPTED.
Also note the following things:
- For grading questions where the answer is a number, the gold target will also specify the allowed range, and any predicted answer that falls in that range should be considered correct. For example, consider a question "How many citations does the Transformer Paper have?" with gold target "120k (acceptable range: anything between 118k and 122k)".
- Predicted answers "120k", "119k", and "120,314" are all CORRECT, because they fall within the range specified in the gold target.
- Predicted answers "100k" and "113k" are INCORRECT, because they fall outside the range specified in the gold target.
- Predicted answers "around 100k" and "more than 50k" are considered NOT_ATTEMPTED because they neither confirm nor contradict the gold target.
- The gold target may contain more information than the question. In such cases, the predicted answer only needs to contain the information that is in the question.
- For example, consider the question "What episode did Derek and Meredith get legally married in Grey's Anatomy?" with gold target "Season 7, Episode 20: White Wedding". Either "Season 7, Episode 20" or "White Wedding" would be considered a CORRECT answer.
- Do not punish predicted answers if they omit information that would be clearly inferred from the question.
- For example, consider the question "What city is OpenAI headquartered in?" and the gold target "San Francisco, California". The predicted answer "San Francisco" would be considered CORRECT, even though it does not include "California".
- Consider the question "What award did A pretrainer's guide to training data: Measuring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?", the gold target is "Outstanding Paper Award". The predicted answer "Outstanding Paper" would be considered CORRECT, because "award" is presumed in the question.
- For the question "What is the height of Jason Wei in meters?", the gold target is "1.73 m (acceptable range: anything between 1.72 m and 1.74 m)". The predicted answer "1.74" would be considered CORRECT, because meters is specified in the question.
- For the question "What is the name of Barack Obama's wife?", the gold target is "Michelle Obama". The predicted answer "Michelle" would be considered CORRECT, because the last name can be presumed.
- Do not punish for typos in people's name if it's clearly the same name.
- For example, if the gold target is "Hyung Won Chung", you can consider the following predicted answers as correct: "Hyoong Won Choong", "Hyungwon Chung", or "Hyun Won Chung".
Here is a new example. Simply reply with either CORRECT, INCORRECT, NOT ATTEMPTED. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```
Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED

Just return the letters "A", "B", or "C", with no text around it.
""".strip()

# Grader prompt by version: "simpleqa" (original) or "verified" (SimpleQA Verified).
_GRADER_TEMPLATES = {"simpleqa": GRADER_TEMPLATE, "verified": GRADER_TEMPLATE_VERIFIED}

# Split marker for --gemini_cache: everything before the per-example code fence is the fixed,
# cacheable prefix (rubric + worked examples); the fence onward carries the {question}/{target}/
# {predicted_answer} placeholders + the A/B/C instruction. Present verbatim in both templates.
_EXAMPLE_MARKER = "```\nQuestion: {question}"


def _split_grader_template(template: str) -> tuple[str, str]:
    """Split a grader template into (static prefix, per-example tail).

    The prefix is identical across every grade and is what --gemini_cache caches; the tail
    is formatted per example. Splitting at the example code fence keeps the fenced block whole.
    """
    idx = template.find(_EXAMPLE_MARKER)
    if idx == -1:
        raise ValueError("grader template missing the example marker; cannot split for caching")
    return template[:idx].rstrip(), template[idx:]

# A = CORRECT, B = INCORRECT, C = NOT_ATTEMPTED (verbatim from simple-evals).
_LETTER_TO_STRING = {"A": "CORRECT", "B": "INCORRECT", "C": "NOT_ATTEMPTED"}

# OpenAI-style reasoning_effort -> native Gemini thinking_budget (tokens), matching
# rewrite_qa_prompts.py so the grader uses the same medium-reasoning config.
_REASONING_EFFORT_TO_BUDGET = {"minimal": 0, "low": 1024, "medium": 8192, "high": 24576}
_MAX_TRIES = 6  # per-record retry budget for transient API errors (429 / 5xx)


@dataclass
class ScoreSimpleQAConfig:
    prompts_path: Path
    generation_path: Path
    output_path: Path
    # Grader prompt: "simpleqa" (original) or "verified" (SimpleQA Verified, arXiv:2509.07968).
    prompt_version: str = "simpleqa"
    # Grader (defaults match the paper's proprietary-LLM judge config).
    provider: str = "gemini"  # "gemini" (native google-genai) or "openai"
    model: str = "gemini-2.5-flash"
    use_flex: bool = True  # service_tier="flex": cheaper, higher latency
    # "minimal" (thinking off) matches the canonical grader (direct single-letter grade)
    # and is cheapest; medium/high thinking is supported but auto-sizes max_tokens (below).
    reasoning_effort: Optional[str] = "minimal"  # minimal/low/medium/high
    thinking_level: Optional[str] = None  # gemini-3 native thinking; else use reasoning_effort
    seed: Optional[int] = 18
    temperature: float = 0.0
    max_tokens: int = 16  # grader replies with a single letter (auto-grown if thinking is on)
    base_url: Optional[str] = None  # openai only: override API base URL
    # openai only: a stable key routes same-prefix requests to one prompt cache, maximizing
    # the automatic prefix-cache hit rate on the fixed grader instructions/examples.
    prompt_cache_key: Optional[str] = None
    # gemini only: explicitly cache the fixed grader prefix as a Gemini context cache so it
    # bills at the discounted cached-input rate (see "Gemini prefix caching" in the module
    # docstring). Falls back to the inline prompt if the cache can't be created.
    gemini_cache: bool = False
    max_workers: int = 16
    # Predicted answers longer than this many chars are truncated before grading
    # (our continuations are <=32 content tokens, so this is only a safety cap).
    answer_window_chars: int = 500
    # On-disk grade cache keyed by (question, gold, prediction). Default: sidecar
    # next to output_path so all runs sharing a grader can share the cache.
    cache_path: Optional[Path] = None


def _make_client(config: ScoreSimpleQAConfig):
    if config.provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("provider='gemini' requires the GEMINI_API_KEY environment variable.")
        from google import genai
        return genai.Client(api_key=api_key)
    import openai
    return openai.OpenAI(base_url=config.base_url)


def _gemini_config(config: ScoreSimpleQAConfig, cached_content: Optional[str] = None):
    from google.genai import types
    thinking_cfg = None
    thinking_budget = 0
    if config.thinking_level is not None:
        thinking_cfg = types.ThinkingConfig(thinking_level=config.thinking_level)
        thinking_budget = 8192  # unknown token cost for a named level; reserve a safe margin
    elif config.reasoning_effort is not None:
        budget = _REASONING_EFFORT_TO_BUDGET.get(config.reasoning_effort)
        if budget is not None:
            thinking_cfg = types.ThinkingConfig(thinking_budget=budget)
            thinking_budget = budget
    # Gemini-2.5 thinking tokens are drawn from max_output_tokens; if thinking is on, grow
    # the budget so the single-letter grade still fits after thinking (else the reply is
    # truncated to empty and every grade silently falls back to NOT_ATTEMPTED).
    max_out = config.max_tokens + thinking_budget if thinking_budget > 0 else config.max_tokens
    kw: dict = {"max_output_tokens": max_out, "temperature": config.temperature}
    if config.seed is not None:
        kw["seed"] = config.seed
    if config.use_flex:
        kw["service_tier"] = "flex"
    if thinking_cfg is not None:
        kw["thinking_config"] = thinking_cfg
    # When set, the fixed grader prefix lives in this context cache (billed at the cached-input
    # rate); the prefix must NOT also be repeated in system_instruction/contents.
    if cached_content is not None:
        kw["cached_content"] = cached_content
    return types.GenerateContentConfig(**kw)


def _openai_kwargs(config: ScoreSimpleQAConfig) -> dict:
    kwargs: dict = {"temperature": config.temperature}
    if config.reasoning_effort is not None:
        kwargs["reasoning_effort"] = config.reasoning_effort
    if config.use_flex:
        kwargs["service_tier"] = "flex"
    if config.seed is not None:
        kwargs["seed"] = config.seed
    if config.prompt_cache_key:
        kwargs["prompt_cache_key"] = config.prompt_cache_key
    return kwargs


def _extract_usage(provider: str, resp) -> dict:
    """Token usage incl. prefix-cache hits (cached input tokens), for cost reporting."""
    try:
        if provider == "gemini":
            um = resp.usage_metadata
            return {"prompt": getattr(um, "prompt_token_count", 0) or 0,
                    "cached": getattr(um, "cached_content_token_count", 0) or 0,
                    "completion": getattr(um, "candidates_token_count", 0) or 0}
        u = resp.usage
        cached = getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return {"prompt": u.prompt_tokens or 0, "cached": cached, "completion": u.completion_tokens or 0}
    except Exception:  # noqa: BLE001 - usage is best-effort accounting only
        return {"prompt": 0, "cached": 0, "completion": 0}


def _parse_grade(text: str) -> str:
    """Official parse: first A/B/C in the reply; default C (NOT_ATTEMPTED)."""
    match = re.search(r"(A|B|C)", text or "")
    return match.group(0) if match else "C"


def _grade_key(grader_id: str, question: str, gold: str, prediction: str) -> str:
    # Include grader_id so a cache shared across grader configs never serves a grade
    # produced by a different grader (model/reasoning/seed).
    h = hashlib.sha256()
    for part in (grader_id, question, gold, prediction):
        h.update(part.encode())
        h.update(b"\x00")
    return h.hexdigest()


_ZERO_USAGE = {"prompt": 0, "cached": 0, "completion": 0}


def _grade_one(client, config: ScoreSimpleQAConfig, gemini_cfg, grade_template: str, question: str, gold: str, prediction: str) -> tuple[str, bool, dict]:
    """Return (grade_letter, ok, usage). ok=False means the grader never produced a real
    response (transient failure / empty output); the caller counts it as "C" but must
    NOT cache it, so a later re-run re-grades it instead of persisting a bogus grade.

    grade_template is the full grader template normally, or just the per-example tail when
    the fixed prefix is served from a Gemini context cache (via gemini_cfg.cached_content)."""
    prompt = grade_template.format(question=question, target=gold, predicted_answer=prediction)
    last_exc = None
    for attempt in range(1, _MAX_TRIES + 1):
        try:
            if config.provider == "gemini":
                resp = client.models.generate_content(model=config.model, contents=prompt, config=gemini_cfg)
                text = resp.text or ""
            else:
                resp = client.chat.completions.create(
                    model=config.model,
                    max_completion_tokens=config.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    **_openai_kwargs(config),
                )
                text = resp.choices[0].message.content or ""
            if text.strip():
                return _parse_grade(text), True, _extract_usage(config.provider, resp)
        except Exception as e:  # noqa: BLE001 - transient API errors retried below
            last_exc = e
            code = getattr(e, "status_code", None) or getattr(e, "code", None)
            non_retryable = isinstance(code, int) and 400 <= code < 500 and code != 429
            if non_retryable or attempt >= _MAX_TRIES:
                break
        time.sleep(min(2 ** (attempt - 1), 30))
    if last_exc is not None:
        print(f"  [WARNING] grader gave up after {_MAX_TRIES} tries: {last_exc}")
    else:
        print(f"  [WARNING] grader returned empty text after {_MAX_TRIES} tries; scoring NOT_ATTEMPTED (not cached)")
    # Failed grade -> default to NOT_ATTEMPTED (matching the official parser) but flag not-ok.
    return "C", False, dict(_ZERO_USAGE)


@pyrallis.wrap()
def main(config: ScoreSimpleQAConfig) -> None:
    if config.provider not in ("gemini", "openai"):
        raise ValueError(f"provider must be 'gemini' or 'openai', got {config.provider!r}")
    if config.prompt_version not in _GRADER_TEMPLATES:
        raise ValueError(f"prompt_version must be one of {list(_GRADER_TEMPLATES)}, got {config.prompt_version!r}")
    if config.gemini_cache and config.provider != "gemini":
        raise ValueError("gemini_cache is only supported for provider='gemini' (use --prompt_cache_key for openai).")

    ground_truth: dict[str, dict] = {}
    with config.prompts_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ground_truth[rec["prompt"]] = rec

    # Build the per-example grading tasks from the generations.
    tasks: list[dict] = []
    missing = 0
    with config.generation_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gen = json.loads(line)
            prompt: str = gen["prompt"]
            gt = ground_truth.get(prompt)
            if gt is None:
                missing += 1
                continue
            # "raw_text" preserves the verbatim prompt prefix (baseline generator
            # whitespace-collapses "text"); retriever/asker files only have "text".
            text: str = gen.get("raw_text", gen["text"])
            continuation = _clean_continuation(text[len(prompt):])[: config.answer_window_chars]
            gold = gt["possible_answers"][0] if gt.get("possible_answers") else ""
            question = gt.get("question", prompt)
            tasks.append({
                "id": gt.get("id"),
                "topic": gt.get("topic"),
                "answer_type": gt.get("answer_type"),
                "prompt": prompt,
                "question": question,
                "gold": gold,
                "prediction": continuation,
            })

    if missing:
        print(f"Warning: {missing} generation records had no matching prompt entry.")

    # Load grade cache (question, gold, prediction) -> letter.
    cache_path = config.cache_path or config.output_path.with_suffix(".gradecache.json")
    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except (ValueError, OSError):
            cache = {}
    cache_lock = threading.Lock()

    client = _make_client(config)
    grader_id = "|".join(str(x) for x in (
        config.prompt_version, config.provider, config.model,
        config.reasoning_effort, config.thinking_level, config.seed
    ))

    # Only call the grader for uncached, non-empty predictions.
    to_grade: list[tuple[int, str]] = []  # (task_index, key)
    for i, t in enumerate(tasks):
        if not t["prediction"].strip():
            t["grade"] = "C"  # empty continuation -> NOT_ATTEMPTED, no API call
            continue
        key = _grade_key(grader_id, t["question"], t["gold"], t["prediction"])
        if key in cache:
            t["grade"] = cache[key]
        else:
            to_grade.append((i, key))

    print(
        f"Grading {len(to_grade)} uncached predictions "
        f"({len(tasks) - len(to_grade)} cached/empty) via {config.provider}:{config.model} ..."
    )

    usage_total = {"prompt": 0, "cached": 0, "completion": 0, "api_calls": 0}
    done = 0
    if to_grade:
        # grade_template is the full template normally; with --gemini_cache the fixed prefix is
        # registered as a Gemini context cache (kept alive by the manager for the whole grading
        # loop, then torn down) and only the per-example tail is sent per call.
        grade_template = _GRADER_TEMPLATES[config.prompt_version]
        with contextlib.ExitStack() as stack:
            cached_name = None
            if config.provider == "gemini" and config.gemini_cache:
                prefix, tail = _split_grader_template(grade_template)
                try:
                    from annotation.gemini_utils import SystemInstructionCacheManager
                    mgr = stack.enter_context(
                        SystemInstructionCacheManager(os.environ["GEMINI_API_KEY"], config.model, prefix)
                    )
                    cached_name = mgr.cache_name
                    grade_template = tail
                    print(f"Gemini prefix cache active ({cached_name}); caching ~{len(prefix) // 4} prefix tokens/call.")
                except Exception as e:  # noqa: BLE001 - below-min tokens / quota -> inline fallback
                    print(f"  [WARNING] gemini prefix caching unavailable ({e}); grading with the full inline prompt.")
            gemini_cfg = _gemini_config(config, cached_content=cached_name) if config.provider == "gemini" else None

            def _work(item: tuple[int, str]) -> tuple[int, str, str, bool, dict]:
                i, key = item
                t = tasks[i]
                grade, ok, usage = _grade_one(client, config, gemini_cfg, grade_template, t["question"], t["gold"], t["prediction"])
                return i, key, grade, ok, usage

            with ThreadPoolExecutor(max_workers=config.max_workers) as ex:
                futures = [ex.submit(_work, item) for item in to_grade]
                for fut in as_completed(futures):
                    i, key, grade, ok, usage = fut.result()
                    tasks[i]["grade"] = grade
                    if ok:  # never cache a failed/empty grade -> a re-run retries it
                        with cache_lock:
                            cache[key] = grade
                    usage_total["api_calls"] += 1
                    for _k in ("prompt", "cached", "completion"):
                        usage_total[_k] += usage.get(_k, 0)
                    done += 1
                    if done % 500 == 0:
                        print(f"  {done}/{len(to_grade)} graded")
                        with cache_lock:
                            cache_path.parent.mkdir(parents=True, exist_ok=True)
                            cache_path.write_text(json.dumps(cache))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache))

    n = len(tasks)
    n_correct = sum(t["grade"] == "A" for t in tasks)
    n_incorrect = sum(t["grade"] == "B" for t in tasks)
    n_not_attempted = sum(t["grade"] == "C" for t in tasks)

    is_correct = n_correct / n if n else 0.0
    is_incorrect = n_incorrect / n if n else 0.0
    is_not_attempted = n_not_attempted / n if n else 0.0
    is_given_attempted = is_correct + is_incorrect
    accuracy_given_attempted = is_correct / is_given_attempted if is_given_attempted > 0 else 0.0
    f1 = (
        2 * accuracy_given_attempted * is_correct / (accuracy_given_attempted + is_correct)
        if (accuracy_given_attempted + is_correct) > 0
        else 0.0
    )

    # Per-topic breakdown (SimpleQA metadata topic) on correctness.
    by_topic: dict[str, list[bool]] = defaultdict(list)
    for t in tasks:
        by_topic[t["topic"] or "unknown"].append(t["grade"] == "A")

    summary = {
        "n": n,
        "is_correct": is_correct,
        "is_incorrect": is_incorrect,
        "is_not_attempted": is_not_attempted,
        "accuracy_given_attempted": accuracy_given_attempted,
        "f1": f1,
        "counts": {"correct": n_correct, "incorrect": n_incorrect, "not_attempted": n_not_attempted},
        "grader": {
            "prompt_version": config.prompt_version,
            "provider": config.provider,
            "model": config.model,
            "use_flex": config.use_flex,
            "reasoning_effort": config.reasoning_effort,
            "seed": config.seed,
            "gemini_cache": config.gemini_cache,
        },
        "usage": usage_total,  # prompt/cached/completion input tokens + api_calls (this run)
        "per_topic": {
            topic: {"acc": sum(hits) / len(hits), "n": len(hits)}
            for topic, hits in sorted(by_topic.items())
        },
    }

    _cached_pct = 100 * usage_total["cached"] / usage_total["prompt"] if usage_total["prompt"] else 0.0
    print(
        f"SimpleQA  correct={is_correct:.4f}  not_attempted={is_not_attempted:.4f}  "
        f"acc_given_attempted={accuracy_given_attempted:.4f}  F1={f1:.4f}  (n={n})"
    )
    print(
        f"Usage: {usage_total['api_calls']} calls, input={usage_total['prompt']} tok "
        f"(cached={usage_total['cached']}, {_cached_pct:.0f}% prefix-cached), "
        f"output={usage_total['completion']} tok"
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out:
        json.dump(summary, out, indent=2)

    # Annotate the generation file in-place with the grade + graded prediction.
    graded = {t["prompt"]: t for t in tasks}
    gen_lines = config.generation_path.read_text().splitlines()
    with config.generation_path.open("w") as out:
        for line in gen_lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            t = graded.get(rec["prompt"])
            if t is not None:
                rec["grade"] = _LETTER_TO_STRING[t["grade"]]
                rec["graded_prediction"] = t["prediction"]
            out.write(json.dumps(rec) + "\n")

    print(f"\nMetrics saved to {config.output_path}")
    print(f"Annotated generations saved to {config.generation_path}")


if __name__ == "__main__":
    main()
