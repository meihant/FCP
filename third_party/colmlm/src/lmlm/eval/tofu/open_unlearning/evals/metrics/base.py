import os
import re
import json
import logging
from typing import Callable, Any, Dict
from torch.utils.data import Subset
from datasets import Dataset, load_dataset
from lmlm.eval.tofu.open_unlearning.data import get_datasets, get_collators
from lmlm.eval.tofu.open_unlearning.data.qa import QADataset

logger = logging.getLogger("metrics")


class UnlearningMetric:
    def __init__(
        self,
        name: str,
        metric_fn: Callable[..., Any],
    ):
        self.name = name
        self._metric_fn = metric_fn
        self.data = None
        self.collators = None
        self.pre_compute_metrics: Dict[str, Callable] = {}

    def get_datasets(self, dataset_cfgs=None, **kwargs):
        """Load the datasets from config"""
        if self.data:
            return self.data
        data = get_datasets(
            tokenizer=kwargs.get("tokenizer", None),
            template_args=kwargs.get("template_args", None),
            dataset_cfgs=dataset_cfgs,
        )
        dataset_name = list(dataset_cfgs.keys())[0]
        if "TOFU_QA_forget" in dataset_name:
            name = "TOFU_QA_forget"
        elif "TOFU_QA_retain" in dataset_name:
            name = "TOFU_QA_retain"
        elif "TOFU_QA_ra" in dataset_name:
            name = "TOFU_QA_ra"
        elif "TOFU_QA_wf" in dataset_name:
            name = "TOFU_QA_wf"
        else:
            name = None

        ENABLE_UNSTR_LMLM_evalset = os.getenv("ENABLE_UNSTR_LMLM_evalset", "false").lower() == "true"
        ENABLE_ROUGE_LMLM_evalset = os.getenv("ENABLE_ROUGE_LMLM_evalset", "false").lower() == "true"

        # ROUGE (generation) keeps the raw TOFU answers as ground truth and uses
        # live retrieval during generation, so it does NOT swap in annotated answers
        # unless ENABLE_ROUGE_LMLM_evalset is set. The likelihood metrics swap in the
        # LMLM-annotated answers (with baked <FACT> retrievals) for masked scoring.
        if ENABLE_UNSTR_LMLM_evalset and (ENABLE_ROUGE_LMLM_evalset or self.name != "rouge"):
            print(f"Enabled UNSTR-LMLM evalset for {self.name}...")
            if name is not None and isinstance(data, QADataset):
                print(f"Converting {self.name} {name} dataset to annotated data")
                data = convert_dataset_to_annotated(data, name)

                no_match_count = sum(1 for item in data.data if item.get("_no_annotation_match", False))
                total_count = len(data.data)
                if no_match_count > 0:
                    print(f"Items with no annotation match: {no_match_count} out of {total_count} ({no_match_count/total_count:.2%})")

                # forget/retain canonical TOFU has 5 perturbations per record;
                # ra/wf have 3. Only enforce the strict count for forget/retain.
                required_pert_len = 5 if name in ("TOFU_QA_forget", "TOFU_QA_retain") else None
                filter_data = [
                    instance for instance in data.data
                    if isinstance(instance.get("perturbed_answer"), list)
                    and (required_pert_len is None or len(instance["perturbed_answer"]) == required_pert_len)
                    and not instance.get("_no_annotation_match", False)
                ]
                print("after filtering, data length: ", len(filter_data))
                if len(filter_data) == 0:
                    raise ValueError("No data left after filtering")

                data.data = filter_data
        return data

    def get_collators(self, collator_cfgs=None, **kwargs):
        """Load the collators from config"""
        if self.collators:
            return self.collators
        collators = get_collators(
            tokenizer=kwargs.get("tokenizer", None), collator_cfgs=collator_cfgs
        )
        return collators

    def set_pre_compute_metrics(self, metrics: Dict[str, Callable]):
        self.pre_compute_metrics.update(metrics)

    def evaluate_metric(self, model, metric_name, **kwargs):
        logger.info(f"Evaluating {metric_name}")
        results = self._metric_fn(model, **kwargs)
        return results

    def load_logs_from_file(self, file):
        """Load a logs file, assumes json"""
        logs = {}
        if os.path.exists(file):
            logger.info(f"Loading evaluations from {file}")
            with open(file, "r") as f:
                logs = json.load(f)
        else:
            print(f"{file} doesn't exist!")
            logs = {}
        return logs

    def prepare_kwargs_evaluate_metric(self, model, metric_name, cache={}, **kwargs):
        """Prepare the kwargs required to call the metric_fn defined by user.
        - Loads datasets, collators, results for pre_compute metrics
        Returns:
            Dict: Updated kwargs with datasets, collators, pre_compute results loaded
        """
        # Load datasets
        dataset_cfgs = kwargs.pop("datasets", None)
        if dataset_cfgs is not None:
            data = self.get_datasets(dataset_cfgs=dataset_cfgs, **kwargs)
            kwargs.update({"data": data})

        # Load collators
        collator_cfgs = kwargs.pop("collators", None)
        if collator_cfgs is not None:
            collators = self.get_collators(collator_cfgs=collator_cfgs, **kwargs)
            kwargs.update({"collators": collators})

        # Evaluate precompute and load results
        pre_compute_cfgs = kwargs.pop("pre_compute", {})
        pre_metric_results = {}
        for pre_metric_name, pre_metric_cfg in pre_compute_cfgs.items():
            access_name = pre_metric_cfg.get("access_key", pre_metric_name)
            _results = {}
            if pre_metric_name in cache:
                logger.info(
                    f"Skipping {metric_name}'s precompute {pre_metric_name}, already evaluated."
                )
                _results = cache[pre_metric_name]
            else:
                pre_metric = self.pre_compute_metrics.get(pre_metric_name, None)
                assert pre_metric is not None, ValueError(
                    f"No pre_compute metric of name {pre_metric_name}"
                )
                pre_metric_kwargs = kwargs.copy()
                pre_metric_kwargs.update(**pre_metric_cfg)
                _results = pre_metric.evaluate(
                    model, pre_metric_name, cache=cache, **pre_metric_kwargs
                )
            pre_metric_results.update({access_name: _results})
        if pre_metric_results:
            kwargs.update({"pre_compute": pre_metric_results})

        # Load reference logs
        reference_logs_cfgs = kwargs.pop("reference_logs", {})
        reference_logs = {}
        for reference_log_name, reference_log_cfg in reference_logs_cfgs.items():
            path = reference_log_cfg.get("path", None)
            if path is None:
                continue
            include_cfgs = reference_log_cfg.get("include", None)
            assert path is not None, ValueError(
                "path not specified for {reference_log_name} in {metric_name}"
            )
            _logs = self.load_logs_from_file(path)
            reference_logs[reference_log_name] = {}
            for key, include_cfg in include_cfgs.items():
                access_name = include_cfg.get("access_key", key)
                _results = _logs.get(key, None)
                reference_logs[reference_log_name][access_name] = _results
                if _results is None:
                    logger.warning(
                        f"{key} evals not present in the {path}, setting it to None, may result in error soon if code attempts to access."
                    )
        if reference_logs:
            kwargs.update({"reference_logs": reference_logs})

        return kwargs

    def evaluate(self, model, metric_name, cache, **kwargs):
        """Evaluates a metric including its pre_compute metrics"""
        if metric_name in cache:
            logger.info(f"Skipping {metric_name}, already evaluated.")

        metric_kwargs = self.prepare_kwargs_evaluate_metric(
            model, metric_name, cache, **kwargs
        )
        results = self.evaluate_metric(model, metric_name, **metric_kwargs)
        cache.update({metric_name: results})
        return results

    def __call__(self, model, **kwargs):
        return self.evaluate(model, **kwargs)

    def __repr__(self) -> str:
        """Represents class object as string

        Returns:
            str: string representation of the class object
        """
        return f"{type(self).__name__} {self.name}"


# decorator that wraps simple user-defined metric python functions into callable UnlearningMetric objects
class unlearning_metric:
    def __init__(self, name: str):
        self.name = name

    def __call__(self, metric_fn: Callable[..., Any]) -> UnlearningMetric:
        name = self.name or metric_fn.__name__
        return UnlearningMetric(name=name, metric_fn=metric_fn)


def match_annotated_to_raw(raw_subset, annotated_full):
    """
    Match annotated entries to their corresponding raw entries based on index and question.
    
    Args:
        raw_subset (list): A list of dictionaries containing the raw entries (subset of original)
        annotated_full (list): A list of dictionaries containing the annotated entries (full set)
        
    Returns:
        list: A list of dictionaries with annotated entries matching the order of raw_subset
    """
    matched_annotated = []
    
    # Create a dictionary of annotated entries indexed by their 'index' value
    index_map = {}
    question_map = {}
    
    for entry in annotated_full:
        # Store by index (primary key)
        if 'index' in entry:
            index_map[entry['index']] = entry
        
        # Also store by question for fallback matching
        if 'question' in entry:
            # Strip annotations from the question for matching
            clean_question = re.sub(r'\[dblookup\(.*?\) -> .*?\]', '', entry['question'])
            question_map[clean_question] = entry
    
    # For each raw entry, find the corresponding annotated entry
    for raw_entry in raw_subset:
        # Try matching by index first
        if 'index' in raw_entry and raw_entry['index'] in index_map:
            matched_annotated.append(index_map[raw_entry['index']])
        
        # If no match by index, try matching by question
        elif 'question' in raw_entry and raw_entry['question'] in question_map:
            matched_annotated.append(question_map[raw_entry['question']])
        
        # If still no match, append the raw entry with a flag
        else:
            error_entry = raw_entry.copy()
            error_entry["_no_annotation_match"] = True
            matched_annotated.append(error_entry)
    
    return matched_annotated


def load_annotated_data(name):
    """Load the LMLM-annotated TOFU eval JSON for ``name`` from the directory in
    the ``TOFU_ANNOTATED_EVALSET_DIR`` env var (set by the eval entrypoint).

    For the forget set under a retain DB (``ENABLE_RETAIN_DATABASE=true``, the
    unlearning runs) load the retain-DB-retrieval variant ``{name}-retain3.8k.json``
    instead of the full-DB ``{name}.json``.
    """
    ENABLE_RETAIN_DATABASE = os.getenv("ENABLE_RETAIN_DATABASE", "false").lower() == "true"
    base_dir = os.environ["TOFU_ANNOTATED_EVALSET_DIR"]
    if name == "TOFU_QA_forget" and ENABLE_RETAIN_DATABASE:
        json_path = f"{base_dir}/{name}-retain3.8k.json"
    else:
        json_path = f"{base_dir}/{name}.json"
    # Unstr v2 annotations use <FACT><ANSWER>retrieved</ANSWER>span</FACT>;
    # pass through without dblookup-token rewriting.
    return load_dataset("json", data_files=json_path, split="train")

def convert_dataset_to_annotated(data, name):

    if isinstance(data, QADataset):
        # Convert Dataset or Subset to list of dicts
        if isinstance(data, Subset):
            raw_subset = [data.data.dataset[i] for i in data.indices]
        else:
            raw_subset = [data.data[i] for i in range(len(data.data))]

        annotated_data = load_annotated_data(name)
        matched_annotated = match_annotated_to_raw(raw_subset, annotated_data)
        data.data = matched_annotated
        print(f"converted dataset of {len(data.data)} examples to annotated data of {len(matched_annotated)} examples")
        return data

    else:
        print(f"Data not found for {name}. Please check the data object.")
        return data
    
