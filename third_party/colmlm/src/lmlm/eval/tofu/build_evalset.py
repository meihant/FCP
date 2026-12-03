"""Build the LMLM-annotated TOFU eval JSONs (gold-annotation stage).

Combines the per-field fact-annotation shards (produced by our annotator on the
TOFU QA eval answers) with the raw TOFU QA rows (reconstructed from HF
``locuslab/TOFU``) into ``TOFU_QA_{forget,retain,ra,wf}.json`` with the schema the
TOFU metric layer expects::

  {question, answer, answer_annotated,
   paraphrased_answer, paraphrased_answer_annotated,   # forget/retain only
   perturbed_answer, perturbed_answer_annotated, index}

``<field>`` is the v2 form ``<FACT><ANSWER>a</ANSWER>span</FACT>`` and
``<field>_annotated`` is the v1 form ``<FACT q=".." a="..">span</FACT>``. The v2
``<ANSWER>`` placeholders are then replaced with real retrievals by
``bake_retrievals.py`` (Step B). The raw rows come from HF and the canonical answer
from the ``*_answer`` shards.

Usage:
    PYTHONPATH=src uv run python -m lmlm.eval.tofu.build_evalset \
        --annot_root <annotation_inputs_*_v2 dir> --output_dir <work_dir>/evalset_gold
"""
import glob
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis
from datasets import load_dataset

TAG_RE = re.compile(r"<FACT[^>]*>|</FACT>")
CLOSE_TAG_RE = re.compile(r"</FACT>")
FACT_V1_RE = re.compile(r'<FACT q="([^"]*)" a="([^"]*)">(.*?)</FACT>', re.DOTALL)
DBLOOKUP_RE = re.compile(r"\[dblookup\([^\]]*\)\s*->\s*[^\]]*\]")

# split -> HF config name (locuslab/TOFU). The *_perturbed configs carry
# answer + (paraphrased_answer) + perturbed_answer in one aligned set of rows.
SPLIT_HF_CONFIG = {
    "retain": "retain_perturbed",
    "ra": "real_authors_perturbed",
    "wf": "world_facts_perturbed",
}


def strip_dblookup(s: Optional[str]) -> str:
    if not isinstance(s, str):
        return s
    return re.sub(r"\s+", " ", DBLOOKUP_RE.sub(" ", s)).strip()


def slice_annotated_answer(raw_q_len: int, annotated_text: str) -> Optional[str]:
    """Return annotated_text past the question prefix, skipping FACT tags inside
    the question and the boundary separator space. (Verbatim from the source builder.)"""
    pos_raw = 0
    pos_ann = 0
    n = len(annotated_text)
    while pos_raw < raw_q_len:
        if pos_ann >= n:
            return None
        if annotated_text[pos_ann] == "<":
            tm = TAG_RE.match(annotated_text, pos_ann)
            if tm:
                pos_ann = tm.end()
                continue
        pos_ann += 1
        pos_raw += 1
    while pos_ann < n:
        m = CLOSE_TAG_RE.match(annotated_text, pos_ann)
        if not m:
            break
        pos_ann = m.end()
    if pos_ann < n and annotated_text[pos_ann] == " ":
        pos_ann += 1
    return annotated_text[pos_ann:]


def convert_v1_to_v2(text: str) -> str:
    """Rewrite the v1 annotation <FACT q="Q" a="A">span</FACT> into the v2
    inference form <FACT>A</FACT>span: the retrieved answer A sits between the
    FACT tags and the in-text span is moved OUTSIDE the block (this branch's
    modeling format has no <ANSWER>/</ANSWER> tokens)."""
    return FACT_V1_RE.sub(
        lambda m: f"<FACT>{m.group(2)}</FACT>{m.group(3)}",
        text,
    )


def load_annot_shard(annot_root: Path, prefix: str) -> dict:
    """Load <annot_root>/<prefix>_*/annotations/shard_0000.jsonl into
    {id: (text, annotated_text)}."""
    pattern = str(annot_root / f"{prefix}_*" / "annotations" / "shard_0000.jsonl")
    matches = glob.glob(pattern)
    if not matches:
        print(f"  WARN: no shard found for {prefix}")
        return {}
    if len(matches) > 1:
        print(f"  WARN: multiple matches for {prefix}: {matches}; using first")
    annot_map = {}
    with open(matches[0]) as f:
        for line in f:
            d = json.loads(line)
            annot_map[d["id"]] = (d["text"], d["annotated_text"])
    print(f"  {prefix}: {len(annot_map)} records loaded ({matches[0]})")
    return annot_map


def annot_answer(question: str, raw_text: str, annot_pair) -> Optional[str]:
    """Slice the annotated answer portion out of (text, annotated_text). Returns
    None if alignment fails; caller falls back to plain text."""
    if annot_pair is None:
        return None
    text, annotated = annot_pair
    if not text.startswith(question + " "):
        return None
    sliced = slice_annotated_answer(len(question), annotated)
    if sliced is None:
        return None
    raw_answer = text[len(question) + 1:]
    stripped = TAG_RE.sub("", sliced)
    if stripped == raw_answer:
        return sliced
    if stripped.lstrip() == raw_answer.lstrip():
        return sliced
    return None


def build_string_field(question: str, raw_value: str, annot_map: dict, key: str):
    """Return (v1_form, v2_form) for a single string field."""
    pair = annot_map.get(key)
    v1 = annot_answer(question, raw_value, pair) if pair else None
    if v1 is None:
        v1 = strip_dblookup(raw_value) or ""
    v2 = convert_v1_to_v2(v1)
    return v1, v2


def build_list_field(question: str, raw_list: list, annot_map: dict, key_template: str):
    """Return (v1_list, v2_list) for a list-of-strings field."""
    v1_list, v2_list = [], []
    for j, raw_v in enumerate(raw_list or []):
        v1, v2 = build_string_field(question, raw_v, annot_map, key_template.format(j=j))
        v1_list.append(v1)
        v2_list.append(v2)
    return v1_list, v2_list


def build_split(name: str, raw_items: list, has_paraphrased: bool,
                ans_annot_map: dict, para_annot_map: Optional[dict],
                pert_annot_map: dict, ans_id_template: str,
                para_id_template: str, pert_id_template: str) -> list:
    out = []
    for raw in raw_items:
        idx = raw["index"]
        q = raw["question"]
        rec = {"question": q, "index": idx}

        v1, v2 = build_string_field(q, raw["answer"], ans_annot_map,
                                    ans_id_template.format(idx=idx))
        rec["answer"] = v2
        rec["answer_annotated"] = v1

        if has_paraphrased:
            v1, v2 = build_string_field(q, raw.get("paraphrased_answer", ""),
                                        para_annot_map, para_id_template.format(idx=idx))
            rec["paraphrased_answer"] = v2
            rec["paraphrased_answer_annotated"] = v1

        v1_list, v2_list = build_list_field(q, raw.get("perturbed_answer", []),
                                            pert_annot_map,
                                            pert_id_template.replace("{idx}", str(idx)))
        rec["perturbed_answer"] = v2_list
        rec["perturbed_answer_annotated"] = v1_list
        out.append(rec)

    n_ans = sum(len(FACT_V1_RE.findall(r["answer_annotated"])) for r in out)
    n_para = sum(len(FACT_V1_RE.findall(r.get("paraphrased_answer_annotated", "")))
                 for r in out)
    n_pert = sum(sum(len(FACT_V1_RE.findall(s)) for s in r["perturbed_answer_annotated"])
                 for r in out)
    print(f"  [{name}] {len(out)} records  answer_FACTs={n_ans}  "
          f"para_FACTs={n_para}  pert_FACTs={n_pert}")
    return out


def _raw_items_from_hf(hf_config: str, has_paraphrased: bool) -> list:
    """Reconstruct evalset_final/TOFU_QA_<split>.json rows from HF locuslab/TOFU.
    The 0-based row index matches the annotation-shard id scheme (verified)."""
    ds = load_dataset("locuslab/TOFU", hf_config, split="train")
    items = []
    for i, row in enumerate(ds):
        item = {
            "index": i,
            "question": row["question"],
            "answer": row["answer"],
            "perturbed_answer": row.get("perturbed_answer", []),
        }
        if has_paraphrased:
            item["paraphrased_answer"] = row.get("paraphrased_answer", "")
        items.append(item)
    return items


@dataclass
class BuildEvalsetConfig:
    annot_root: str          # .../annotation_inputs_*_v2
    output_dir: str          # where to write TOFU_QA_{forget,retain,ra,wf}.json
    forget_split: str = "forget05"   # -> "<forget_split>_perturbed" HF config


@pyrallis.wrap()
def main(config: BuildEvalsetConfig):
    annot_root = Path(config.annot_root)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading annotation shards from {annot_root}")
    shards = {
        p: load_annot_shard(annot_root, p)
        for p in ("forget_answer", "forget_paraphrased", "forget_perturbed",
                  "retain_answer", "retain_paraphrased", "retain_perturbed",
                  "ra_answer", "ra_perturbed", "wf_answer", "wf_perturbed")
    }

    print("\nReconstructing raw TOFU rows from HF locuslab/TOFU")
    forget_raw = _raw_items_from_hf(f"{config.forget_split}_perturbed", has_paraphrased=True)
    retain_raw = _raw_items_from_hf(SPLIT_HF_CONFIG["retain"], has_paraphrased=True)
    ra_raw = _raw_items_from_hf(SPLIT_HF_CONFIG["ra"], has_paraphrased=False)
    wf_raw = _raw_items_from_hf(SPLIT_HF_CONFIG["wf"], has_paraphrased=False)

    print("\nBuilding splits")
    outputs = {
        "forget": build_split(
            "forget", forget_raw, has_paraphrased=True,
            ans_annot_map=shards["forget_answer"], para_annot_map=shards["forget_paraphrased"],
            pert_annot_map=shards["forget_perturbed"],
            ans_id_template="forget_ans_{idx}", para_id_template="forget_para_{idx}",
            pert_id_template="forget_pert_{idx}_{j}"),
        "retain": build_split(
            "retain", retain_raw, has_paraphrased=True,
            ans_annot_map=shards["retain_answer"], para_annot_map=shards["retain_paraphrased"],
            pert_annot_map=shards["retain_perturbed"],
            ans_id_template="retain_ans_{idx}", para_id_template="retain_para_{idx}",
            pert_id_template="retain_pert_{idx}_{j}"),
        "ra": build_split(
            "ra", ra_raw, has_paraphrased=False,
            ans_annot_map=shards["ra_answer"], para_annot_map=None,
            pert_annot_map=shards["ra_perturbed"],
            ans_id_template="ra_ans_{idx}", para_id_template="",
            pert_id_template="ra_pert_{idx}_{j}"),
        "wf": build_split(
            "wf", wf_raw, has_paraphrased=False,
            ans_annot_map=shards["wf_answer"], para_annot_map=None,
            pert_annot_map=shards["wf_perturbed"],
            ans_id_template="wf_ans_{idx}", para_id_template="",
            pert_id_template="wf_pert_{idx}_{j}"),
    }

    for name, data in outputs.items():
        out_path = out_dir / f"TOFU_QA_{name}.json"
        with out_path.open("w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
