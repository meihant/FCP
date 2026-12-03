# ruff: noqa: F401
"""Custom evaluation tasks for lighteval (0.13.x).

lighteval 0.13 ships maintained, built-in task configs (with prompt functions)
for all the commonsense-reasoning / MMLU tasks used in the lmlm evaluations, but
their default metrics are inconsistent: arc / winogrande score with
loglikelihood ``acc`` while hellaswag / piqa / siqa / openbookqa / commonsenseqa
default to a *generative* ``em``. For a faithful multiple-choice evaluation of a
small base model we want loglikelihood accuracy on every task.

This module therefore deep-copies each built-in config and forces a pair of
loglikelihood-accuracy metrics: plain ``acc`` (``Metrics.loglikelihood_acc``)
and a character-length-normalized ``acc_norm``. The original (lighteval ~0.6)
eval scored these tasks with ``[loglikelihood_acc, loglikelihood_acc_norm_nospace]``
and the *length-normalized* accuracy is the meaningful headline metric: plain
``acc`` is below-random on length-sensitive tasks (e.g. piqa, hellaswag) because
it favours shorter completions. lighteval 0.13 dropped the ``..._norm_nospace``
metric but exposes the same normalization via ``LogProbCharNorm``; we rebuild it
here as ``acc_norm`` with ``ignore_first_space=True`` to match the original
"nospace" semantics (``LoglikelihoodAcc(logprob_normalization=
LogProbCharNorm(ignore_first_space=True))``).

Prompt format also matters. The 0.13 built-in prompt functions for hellaswag /
piqa / siqa / openbookqa / commonsenseqa / mmlu use a *lettered* multiple-choice
format: the options are listed inline in the question and the scored ``choices``
are the bare letters (``"A"``, ``"B"``, ...). Scoring single letters gives
*below-random* loglikelihood accuracy on a small base model (even
SmolLM2-360M scores ~0.24 on piqa that way), and it makes char-length
normalization meaningless (all choices are one character). The original eval --
and the lighteval/fineweb "early-signal" recipe it came from -- instead used a
*cloze / continuation* format where each ``choice`` is the **full answer text**
appended to the context, so the model scores ``P(answer | context)``. We port
those continuation prompt functions here and override ``prompt_function`` on the
affected ``_mc`` configs (see ``_PROMPT_OVERRIDES``). arc / winogrande already
ship continuation-style prompts in 0.13 and are left untouched.

The custom configs are given a ``_mc`` suffix so they do not collide with the
built-in names (lighteval 0.13 raises on custom/built-in name collisions). The
task spec the runner passes (e.g. ``hellaswag_mc|0``) therefore resolves to
*these* configs, not the built-in generative ones.

The 0.13 task-spec format is ``task|fewshot`` (the old
``suite|task|fewshot|truncate`` 4-part form is unsupported). Result keys in the
saved JSON are ``<name>|<fewshot>`` (e.g. ``hellaswag_mc|0``).

This file exposes a ``TASKS_TABLE`` consumed by lighteval via
``--custom_tasks`` / ``custom_tasks_directory``.
"""

import copy
import re
from string import ascii_uppercase

import numpy as np
from lighteval.metrics.metrics import Metrics
from lighteval.metrics.metrics_sample import LoglikelihoodAcc
from lighteval.metrics.normalizations import LogProbCharNorm
from lighteval.metrics.utils.metric_utils import SampleLevelMetric
from lighteval.tasks.lighteval_task import LightevalTaskConfig
from lighteval.tasks.registry import Registry
from lighteval.tasks.requests import Doc, SamplingMethod

# Suffix appended to every custom config so it does not collide with the
# identically-named built-in task in lighteval's registry.
MC_SUFFIX = "_mc"


# --------------------------------------------------------------------------- #
# Continuation / cloze prompt functions.
#
# Ported from the original lighteval ~0.6 eval (the lighteval/fineweb
# "early-signal" recipe). Each ``choice`` is the full answer text appended to the
# context so the model scores ``P(answer | context)`` -- the format that yields
# above-random, length-normalizable loglikelihood accuracy on small base models.
# Column names match the 0.13 built-in datasets these configs load (with the
# piqa/siqa script-free mirrors; see ``_HF_REPO_OVERRIDES``).
# --------------------------------------------------------------------------- #
def _hellaswag_preprocess(text: str) -> str:
    """Strip WikiHow artifacts from HellaSwag text (from the LM-eval harness)."""
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def hellaswag_cloze_prompt(line, task_name: str = None) -> Doc:
    ctx = f"{line['ctx_a']} {line['ctx_b'].capitalize()} "
    return Doc(
        task_name=task_name,
        query=_hellaswag_preprocess(line["activity_label"] + ": " + ctx),
        choices=[" " + _hellaswag_preprocess(ending) for ending in line["endings"]],
        gold_index=int(line["label"]) if line["label"] != "" else -1,
    )


def piqa_cloze_prompt(line, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=f"Question: {line['goal']}\nAnswer:",
        choices=[f" {line['sol1']}", f" {line['sol2']}"],
        gold_index=int(line["label"]),
    )


def siqa_cloze_prompt(line, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=line["context"] + " " + line["question"],
        choices=[f" {c}" for c in (line["answerA"], line["answerB"], line["answerC"])],
        gold_index=int(line["label"]) - 1,
    )


def openbookqa_cloze_prompt(line, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=line["question_stem"],
        choices=[f" {c}" for c in line["choices"]["text"]],
        gold_index=line["choices"]["label"].index(line["answerKey"].strip()),
    )


def commonsenseqa_cloze_prompt(line, task_name: str = None) -> Doc:
    return Doc(
        task_name=task_name,
        query=line["question"],
        choices=[f" {c}" for c in line["choices"]["text"]],
        gold_index=line["choices"]["label"].index(line["answerKey"].strip()),
    )


def mmlu_cloze_prompt(line, task_name: str = None) -> Doc:
    """MMLU prompt without letter targets -- scores the full answer text.

    Per the original recipe: the leaderboard MMLU format (letters as targets)
    gives ~random results on small / non-instruction-tuned models, so we use the
    full answer string as the continuation instead.
    """
    topic = line["subject"]
    query = f"The following are questions about {topic.replace('_', ' ')}.\nQuestion: "
    query += line["question"] + "\nAnswer:"
    gold_ix = ascii_uppercase.index(line["answer"]) if isinstance(line["answer"], str) else line["answer"]
    return Doc(
        task_name=task_name,
        query=query,
        choices=[f" {c}" for c in line["choices"]],
        gold_index=gold_ix,
        instruction=f"The following are questions about {topic.replace('_', ' ')}.\n",
    )


# Per-base-task continuation prompt overrides. Tasks not listed here (arc:easy,
# arc:challenge, winogrande) already ship continuation-style prompts in 0.13.
_PROMPT_OVERRIDES = {
    "hellaswag": hellaswag_cloze_prompt,
    "piqa": piqa_cloze_prompt,
    "siqa": siqa_cloze_prompt,
    "openbookqa": openbookqa_cloze_prompt,
    "commonsenseqa": commonsenseqa_cloze_prompt,
}

# Character-length-normalized loglikelihood accuracy (``acc_norm``). Mirrors
# lighteval's own ``loglikelihood_acc`` SampleLevelMetric (see
# lighteval/metrics/metrics.py) but swaps in a char-norm sample fn -- this is the
# 0.13 replacement for the removed ``loglikelihood_acc_norm_nospace`` metric.
# ``ignore_first_space=True`` reproduces the original "nospace" semantics.
_MC_ACC_NORM = SampleLevelMetric(
    metric_name="acc_norm",
    higher_is_better=True,
    category=SamplingMethod.LOGPROBS,
    sample_level_fn=LoglikelihoodAcc(logprob_normalization=LogProbCharNorm(ignore_first_space=True)),
    corpus_level_fn=np.mean,
    batched_compute=False,
)

# Loglikelihood-accuracy metrics: plain ``acc`` plus length-normalized
# ``acc_norm`` (the meaningful headline metric). Metrics.* are enums;
# LightevalTaskConfig only unwraps enums in __post_init__, which deep-copied
# configs do not re-run, so we store the resolved Metric instances directly.
_MC_ACC = (Metrics.loglikelihood_acc.value, _MC_ACC_NORM)

# Built-in lmlm-setting commonsense-reasoning tasks. The bare names are
# lighteval 0.13 registry keys with maintained prompt functions.
_COMMON_SENSE_BASE_TASKS = [
    "hellaswag",
    "winogrande",
    "piqa",
    "siqa",
    "openbookqa",
    "arc:easy",
    "arc:challenge",
    "commonsenseqa",  # 0.13 registry key for the commonsense_qa dataset
]

# A few built-in configs point at HF datasets that ship a loading script, which
# datasets>=4 refuses to run ("Dataset scripts are no longer supported"). These
# script-free mirrors expose the exact columns the built-in prompt functions
# expect (piqa: goal/sol1/sol2/label; siqa: context/question/answerA-C/label).
_HF_REPO_OVERRIDES = {
    "piqa": "lighteval/piqa",
    "siqa": "lighteval/siqa",
}

# Evaluation-split overrides. The built-in piqa config evaluates ("validation",
# "test"), but PIQA's *test* split is unlabeled (label == -1 for all 3084 rows).
# lighteval treats a gold_index of -1 as "always wrong", so including the test
# split drags piqa accuracy to ~0.27 for any model (even SmolLM2-360M, which
# scores ~0.72 on the labeled validation split). Restrict piqa to validation.
_EVAL_SPLIT_OVERRIDES = {
    "piqa": ("validation",),
}

# All 57 MMLU subtasks (used by the sheared-llama-setting). These are already
# loglikelihood MC tasks in 0.13 but we force the metric for consistency.
_MMLU_BASE_TASKS = [
    f"mmlu:{name}"
    for name in (
        "abstract_algebra", "anatomy", "astronomy", "business_ethics",
        "clinical_knowledge", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_medicine",
        "college_physics", "computer_security", "conceptual_physics",
        "econometrics", "electrical_engineering", "elementary_mathematics",
        "formal_logic", "global_facts", "high_school_biology",
        "high_school_chemistry", "high_school_computer_science",
        "high_school_european_history", "high_school_geography",
        "high_school_government_and_politics", "high_school_macroeconomics",
        "high_school_mathematics", "high_school_microeconomics",
        "high_school_physics", "high_school_psychology",
        "high_school_statistics", "high_school_us_history",
        "high_school_world_history", "human_aging", "human_sexuality",
        "international_law", "jurisprudence", "logical_fallacies",
        "machine_learning", "management", "marketing", "medical_genetics",
        "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
        "philosophy", "prehistory", "professional_accounting",
        "professional_law", "professional_medicine", "professional_psychology",
        "public_relations", "security_studies", "sociology",
        "us_foreign_policy", "virology", "world_religions",
    )
]


def _resolve_prompt_override(base_name: str):
    """Return the continuation prompt fn for ``base_name``, or None to keep the
    built-in one. MMLU subtasks (``mmlu:<subject>``) all share ``mmlu_cloze_prompt``."""
    if base_name in _PROMPT_OVERRIDES:
        return _PROMPT_OVERRIDES[base_name]
    if base_name.startswith("mmlu:"):
        return mmlu_cloze_prompt
    return None


def _make_mc_config(builtin: LightevalTaskConfig, base_name: str) -> LightevalTaskConfig:
    """Deep-copy a built-in config and force loglikelihood-accuracy scoring
    (``acc`` + length-normalized ``acc_norm``), swapping in a continuation-style
    prompt for the tasks whose built-in 0.13 prompt is lettered MCQ."""
    cfg = copy.deepcopy(builtin)
    cfg.name = f"{base_name}{MC_SUFFIX}"
    cfg.metrics = _MC_ACC
    prompt_override = _resolve_prompt_override(base_name)
    if prompt_override is not None:
        cfg.prompt_function = prompt_override
    if base_name in _HF_REPO_OVERRIDES:
        cfg.hf_repo = _HF_REPO_OVERRIDES[base_name]
    if base_name in _EVAL_SPLIT_OVERRIDES:
        cfg.evaluation_splits = _EVAL_SPLIT_OVERRIDES[base_name]
    # Few-shot exemplars must come from the *train* split (never the eval split),
    # sampled fresh per test question. The built-in commonsense configs leave
    # ``few_shots_split=None`` (lighteval then draws exemplars from the eval set) with an
    # inconsistent ``few_shots_select``; pin both. 0-shot is unaffected (no exemplars are
    # sampled when num_fewshots == 0). MMLU keeps its built-in dev-split few-shot config.
    if not base_name.startswith("mmlu:"):
        cfg.few_shots_split = "train"
        cfg.few_shots_select = "random_sampling_from_train"
    # full_name is normally computed in __post_init__ (name|num_fewshots); recompute
    # it here since editing a deep-copied instance does not re-run __post_init__.
    cfg.full_name = f"{cfg.name}|{cfg.num_fewshots}"
    return cfg


def _build_tasks_table() -> list[LightevalTaskConfig]:
    builtin = Registry()._task_registry
    table: list[LightevalTaskConfig] = []
    for base_name in _COMMON_SENSE_BASE_TASKS + _MMLU_BASE_TASKS:
        if base_name not in builtin:
            raise ValueError(f"Built-in lighteval task {base_name!r} not found in registry")
        table.append(_make_mc_config(builtin[base_name], base_name))
    return table


TASKS_TABLE = _build_tasks_table()
