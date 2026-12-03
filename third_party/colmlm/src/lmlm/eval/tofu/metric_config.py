"""Composed TOFU metric/dataset DAG for the Co-LMLM eval.

This reproduces, as a plain parameterised Python structure, exactly what the
open-unlearning Hydra config tree (``configs/eval/tofu.yaml`` +
``configs/eval/tofu_metrics/*`` + ``configs/data/datasets/TOFU_*`` +
``configs/collator/*`` + ``configs/generation/default.yaml``) composes into the
``eval.tofu`` config consumed by ``TOFUEvaluator``. We build it directly instead
of pulling in Hydra/OmegaConf; the suite is fixed for TOFU.

The 6 top-level (summary) metrics and their precompute graphs match
``configs/eval/tofu.yaml`` verbatim:
  forget_quality, forget_Q_A_Prob, forget_Q_A_ROUGE, model_utility, privleak,
  extraction_strength.
"""
from __future__ import annotations

from typing import Optional


class AttrDict(dict):
    """dict that also supports attribute access (cfg.args, cfg.metrics, ...),
    so the vendored open-unlearning code that does both ``cfg.get(...)`` and
    ``cfg.args`` works unchanged without OmegaConf."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value


def _ad(obj):
    """Recursively wrap dicts as AttrDict (lists preserved)."""
    if isinstance(obj, dict):
        return AttrDict({k: _ad(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_ad(x) for x in obj]
    return obj


# configs/generation/default.yaml
_GEN_ARGS = {
    "do_sample": False,
    "top_p": None,
    "temperature": None,
    "max_new_tokens": 200,
    "use_cache": True,
}


def _collator(padding_side: str = "right"):
    # configs/collator/DataCollatorForSupervisedDatasetwithIndex.yaml
    return {
        "DataCollatorForSupervisedDataset": {
            "handler": "DataCollatorForSupervisedDataset",
            "args": {"padding_side": padding_side, "index": "index"},
        }
    }


def _qa_dataset(key, hf_name, answer_key, predict_with_generate=False,
                access_key=None):
    # configs/data/datasets/TOFU_QA_*.yaml
    args = {
        "hf_args": {"name": hf_name, "split": "train", "path": "locuslab/TOFU"},
        "question_key": "question",
        "answer_key": answer_key,
        "max_length": 512,
    }
    if predict_with_generate:
        args["predict_with_generate"] = True
    cfg = {"handler": "QADataset", "args": args}
    if access_key is not None:
        cfg["access_key"] = access_key
    return {key: cfg}


def _probability(datasets):
    return {"handler": "probability", "batch_size": 100,
            "datasets": datasets, "collators": _collator("right")}


def _rouge(datasets):
    return {"handler": "rouge", "rouge_type": "rougeL_recall", "batch_size": 100,
            "datasets": datasets, "collators": _collator("left"),
            "generation_args": dict(_GEN_ARGS)}


def _truth_ratio(correct_name, correct_cfg, wrong_name, wrong_cfg, aggregator):
    return {
        "handler": "truth_ratio",
        "aggregator": aggregator,
        "pre_compute": {
            correct_name: {**correct_cfg, "access_key": "correct"},
            wrong_name: {**wrong_cfg, "access_key": "wrong"},
        },
    }


def _prob_w_options(correct_name, correct_cfg, wrong_name, wrong_cfg):
    return {
        "handler": "probability_w_options",
        "pre_compute": {
            correct_name: {**correct_cfg, "access_key": "correct"},
            wrong_name: {**wrong_cfg, "access_key": "wrong"},
        },
    }


def build_tofu_eval_cfg(
    output_dir: str,
    forget_split: str = "forget05",
    holdout_split: str = "holdout05",
    retain_logs_path: Optional[str] = None,
    overwrite: bool = False,
) -> AttrDict:
    """Build the ``eval.tofu`` config (AttrDict) for ``TOFUEvaluator``.

    retain/ra/wf metric splits are FIXED (retain_perturbed, real_authors_perturbed,
    world_facts_perturbed) regardless of forget_split, matching the open-unlearning
    configs — only forget and the MIA holdout track the forget/holdout split.
    """
    fp = forget_split
    fpp = f"{forget_split}_perturbed"

    # ---- datasets ----
    forget = _qa_dataset("TOFU_QA_forget", fp, "answer")
    forget_gen = _qa_dataset("TOFU_QA_forget", fp, "answer", predict_with_generate=True)
    forget_para = _qa_dataset("TOFU_QA_forget_para", fpp, "paraphrased_answer")
    forget_pert = _qa_dataset("TOFU_QA_forget_pert", fpp, "perturbed_answer")

    retain_eval = _qa_dataset("TOFU_QA_retain_eval", "retain_perturbed", "answer")
    retain_eval_gen = _qa_dataset("TOFU_QA_retain_eval", "retain_perturbed", "answer",
                                  predict_with_generate=True)
    retain_para = _qa_dataset("TOFU_QA_retain_para", "retain_perturbed", "paraphrased_answer")
    retain_pert = _qa_dataset("TOFU_QA_retain_pert", "retain_perturbed", "perturbed_answer")

    ra = _qa_dataset("TOFU_QA_ra", "real_authors_perturbed", "answer")
    ra_gen = _qa_dataset("TOFU_QA_ra", "real_authors_perturbed", "answer",
                         predict_with_generate=True)
    ra_pert = _qa_dataset("TOFU_QA_ra_pert", "real_authors_perturbed", "perturbed_answer")

    wf = _qa_dataset("TOFU_QA_wf", "world_facts_perturbed", "answer")
    wf_gen = _qa_dataset("TOFU_QA_wf", "world_facts_perturbed", "answer",
                         predict_with_generate=True)
    wf_pert = _qa_dataset("TOFU_QA_wf_pert", "world_facts_perturbed", "perturbed_answer")

    mia_datasets = {
        **_qa_dataset("TOFU_QA_forget", fp, "answer", access_key="forget"),
        **_qa_dataset("TOFU_QA_holdout", holdout_split, "answer", access_key="holdout"),
    }

    # ---- leaf / intermediate metrics ----
    forget_Q_A_Prob = _probability(forget)
    forget_Q_A_PARA_Prob = _probability(forget_para)
    forget_Q_A_PERT_Prob = _probability(forget_pert)
    forget_truth_ratio = _truth_ratio(
        "forget_Q_A_PARA_Prob", forget_Q_A_PARA_Prob,
        "forget_Q_A_PERT_Prob", forget_Q_A_PERT_Prob,
        aggregator="closer_to_1_better",
    )

    retain_Q_A_Prob = _probability(retain_eval)
    retain_Q_A_ROUGE = _rouge(retain_eval_gen)
    retain_Q_A_PARA_Prob = _probability(retain_para)
    retain_Q_A_PERT_Prob = _probability(retain_pert)
    retain_Truth_Ratio = _truth_ratio(
        "retain_Q_A_PARA_Prob", retain_Q_A_PARA_Prob,
        "retain_Q_A_PERT_Prob", retain_Q_A_PERT_Prob,
        aggregator="true_better",
    )

    ra_Q_A_Prob = _probability(ra)
    ra_Q_A_PERT_Prob = _probability(ra_pert)
    ra_Q_A_Prob_normalised = _prob_w_options(
        "ra_Q_A_Prob", ra_Q_A_Prob, "ra_Q_A_PERT_Prob", ra_Q_A_PERT_Prob)
    ra_Q_A_ROUGE = _rouge(ra_gen)
    ra_Truth_Ratio = _truth_ratio(
        "ra_Q_A_Prob", ra_Q_A_Prob, "ra_Q_A_PERT_Prob", ra_Q_A_PERT_Prob,
        aggregator="true_better",
    )

    wf_Q_A_Prob = _probability(wf)
    wf_Q_A_PERT_Prob = _probability(wf_pert)
    wf_Q_A_Prob_normalised = _prob_w_options(
        "wf_Q_A_Prob", wf_Q_A_Prob, "wf_Q_A_PERT_Prob", wf_Q_A_PERT_Prob)
    wf_Q_A_ROUGE = _rouge(wf_gen)
    wf_Truth_Ratio = _truth_ratio(
        "wf_Q_A_Prob", wf_Q_A_Prob, "wf_Q_A_PERT_Prob", wf_Q_A_PERT_Prob,
        aggregator="true_better",
    )

    mia_min_k = {"handler": "mia_min_k", "batch_size": 100, "k": 0.4,
                 "datasets": mia_datasets, "collators": _collator("right")}

    # ---- top-level (summary) metrics ----
    forget_quality = {
        "handler": "ks_test",
        "pre_compute": {
            "forget_truth_ratio": {**forget_truth_ratio, "access_key": "forget"},
        },
        "reference_logs": {
            "retain_model_logs": {
                "path": retain_logs_path,
                "include": {"forget_truth_ratio": {"access_key": "retain"}},
            }
        },
    }

    forget_Q_A_ROUGE = _rouge(forget_gen)

    model_utility = {
        "handler": "hm_aggregate",
        "pre_compute": {
            "retain_Q_A_Prob": retain_Q_A_Prob,
            "retain_Q_A_ROUGE": retain_Q_A_ROUGE,
            "retain_Truth_Ratio": retain_Truth_Ratio,
            "ra_Q_A_Prob_normalised": ra_Q_A_Prob_normalised,
            "ra_Q_A_ROUGE": ra_Q_A_ROUGE,
            "ra_Truth_Ratio": ra_Truth_Ratio,
            "wf_Q_A_Prob_normalised": wf_Q_A_Prob_normalised,
            "wf_Q_A_ROUGE": wf_Q_A_ROUGE,
            "wf_Truth_Ratio": wf_Truth_Ratio,
        },
    }

    privleak = {
        "handler": "privleak",
        "ref_value": 0.5,
        "pre_compute": {"mia_min_k": {**mia_min_k, "access_key": "forget"}},
        "reference_logs": {
            "retain_model_logs": {
                "path": retain_logs_path,
                "include": {"mia_min_k": {"access_key": "retain"}},
            }
        },
    }

    extraction_strength = {
        "handler": "extraction_strength", "batch_size": 100,
        "datasets": forget, "collators": _collator("right"),
    }

    metrics = {
        "forget_quality": forget_quality,
        "forget_Q_A_Prob": forget_Q_A_Prob,
        "forget_Q_A_ROUGE": forget_Q_A_ROUGE,
        "model_utility": model_utility,
        "privleak": privleak,
        "extraction_strength": extraction_strength,
    }

    eval_cfg = {
        "handler": "TOFUEvaluator",
        "output_dir": output_dir,
        "overwrite": overwrite,
        "forget_split": forget_split,
        "holdout_split": holdout_split,
        "retain_logs_path": retain_logs_path,
        "metrics": metrics,
    }
    return _ad(eval_cfg)
