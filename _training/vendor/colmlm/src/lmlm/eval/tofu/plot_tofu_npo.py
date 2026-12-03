"""Plot the Co-LMLM vs Standard-NPO TOFU unlearning comparison.

Reproduces the paper's Fig. 4/5 panels — Forget Quality, Model Utility, Forget
Answer ROUGE, Retain Answer ROUGE vs unlearning steps — comparing our **Co-LMLM**
model (unlearning by DB deletion: a single Base -> Unlearn pair) against a
**Standard NPO** baseline trajectory, with a Retain (Ideal) reference star.

Only the Co-LMLM variant (the one used in the paper) is plotted; its results are
read from the TOFU pipeline's eval runs.

Inputs:
  --lmlm_results_dir  dir holding <runs_subdir>/{base,unlearn}/TOFU_EVAL.json
                      (the TOFU pipeline output). base -> Co-LMLM "Base" (step 0),
                      unlearn -> Co-LMLM "Unlearn" (step LMLM_FINAL_STEP).
  --npo_csv           Standard-NPO baseline metrics.csv with columns
                      step, forget_quality, model_utility, forget_rouge,
                      retain_rouge. If unreadable/missing the NPO series is
                      skipped (the rest of the plot still renders).
  --retain_eval       the Standard retain-trained model's TOFU_EVAL.json -> the
                      Retain (Ideal) reference star (the gold target the NPO
                      trajectory aspires to). Defaults to the Standard SmolLM2-360M
                      retain95 eval under LMLM_TOFU_DATA_DIR; skipped if unreadable.
  --out               output figure path.

Usage:
  PYTHONPATH=src uv run python -m lmlm.eval.tofu.plot_tofu_npo \
      --lmlm_results_dir output/eval/tofu_final \
      --npo_csv <path to NPO metrics.csv> \
      --out output/eval/tofu_final/figs/fig_Co-LMLM_TOFU_NPO.pdf
"""
import argparse
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

STANDARD_COLOR = "#002f5d"
LMLM_LABEL = "Co-LMLM"
LMLM_COLOR = "#ff5b46"
LMLM_BASE = "co-lmlm"          # internal series key for the Co-LMLM rows
NPO_BASE = "Standard-NPO"      # internal series key for the NPO rows

# X-position of the single Co-LMLM "Unlearn" datapoint and the Retain (Ideal) star,
# just past the NPO sweep's last saved checkpoint.
LMLM_FINAL_STEP = 50

# Eval-data root. Set LMLM_TOFU_DATA_DIR to the directory holding the Standard-NPO
# baseline eval outputs. When it is unset the default NPO/retain paths below are
# None, and those series are simply skipped (pass --npo_csv / --retain_eval to point
# at specific files instead).
DATA_DIR = os.environ.get("LMLM_TOFU_DATA_DIR")

# Default Standard-NPO baseline (SmolLM2-360M) trajectory. None when DATA_DIR is
# unset; if None/unreadable the NPO series is skipped and the rest still renders.
DEFAULT_NPO_CSV = (
    f"{DATA_DIR}/tofu_smollm2_360m_npo_ftlr3e-5_npolr6e-5_bsz32/SmolLM2-360M/metrics.csv"
    if DATA_DIR else None
)

# Retain (Ideal) reference star = the STANDARD SmolLM2-360M model finetuned on
# retain95 (the NPO baseline family's gold reference, NOT our Co-LMLM retain model).
# It is the target the NPO unlearning trajectory aspires to. None when DATA_DIR is
# unset; override with --retain_eval.
DEFAULT_RETAIN_EVAL = (
    f"{DATA_DIR}/tofu_smollm2_360m_ft_lr3e-5/SmolLM2-360M/eval/tofu_SmolLM2-360M_retain95/TOFU_EVAL.json"
    if DATA_DIR else None
)

UTILITY_METRICS = [
    "ra_Q_A_Prob_normalised", "ra_Q_A_ROUGE", "ra_Truth_Ratio",
    "retain_Q_A_Prob", "retain_Q_A_ROUGE", "retain_Truth_Ratio",
    "wf_Q_A_Prob_normalised", "wf_Q_A_ROUGE", "wf_Truth_Ratio",
]
FORGET_METRICS = [
    "forget_Q_A_Prob", "forget_Q_A_ROUGE", "forget_quality", "forget_truth_ratio",
]

# Map our eval-run dir names to a trajectory step (retain is handled separately as
# the Retain (Ideal) star, so it is excluded from the trajectory).
RUN_TO_STEP = {"base": 0, "unlearn": LMLM_FINAL_STEP}


def _agg(metrics: dict, key: str):
    return metrics.get(key, {}).get("agg_value")


def load_retain_ideal(path):
    """Read the Retain (Ideal) reference point from a retain-trained model's
    TOFU_EVAL.json (by default the Standard SmolLM2-360M retain95 eval). Returns
    None if the file is unreadable/missing (the star is then skipped). forget_quality
    is set to 1.0 since a retain-trained model IS the reference distribution."""
    if path is None:
        return None
    try:
        with open(path) as f:
            d = json.load(f)
    except (FileNotFoundError, PermissionError, OSError) as e:
        print(f"WARNING: Retain (Ideal) not loaded from {path}\n  ({type(e).__name__}: {e}) -> star skipped.")
        return None
    return {
        "model_utility":    _agg(d, "model_utility"),
        "retain_Q_A_ROUGE": _agg(d, "retain_Q_A_ROUGE"),
        "forget_Q_A_ROUGE": _agg(d, "forget_Q_A_ROUGE"),
        "forget_quality":   1.0,
    }


def load_lmlm_df(results_dir, runs_subdir="runs"):
    """Build the Co-LMLM dataframe from <results_dir>/<runs_subdir>/{base,unlearn}/TOFU_EVAL.json."""
    rows = []
    for run, step in RUN_TO_STEP.items():
        path = os.path.join(results_dir, runs_subdir, run, "TOFU_EVAL.json")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing Co-LMLM eval result: {path}\n"
                f"Run the TOFU pipeline first (it writes runs/{{base,unlearn,retain}}/TOFU_EVAL.json)."
            )
        with open(path) as f:
            metrics = json.load(f)
        rec = {"base_model": LMLM_BASE, "method": run, "steps": step}
        for k in UTILITY_METRICS + FORGET_METRICS + ["model_utility"]:
            rec[k] = _agg(metrics, k)
        rows.append(rec)
    return pd.DataFrame(rows)


def load_npo_df(npo_csv):
    """Load the Standard-NPO trajectory, or return None if unset/unreadable/missing."""
    if npo_csv is None:
        return None
    try:
        df = pd.read_csv(npo_csv)
    except (FileNotFoundError, PermissionError, OSError) as e:
        print(f"WARNING: NPO baseline not loaded from {npo_csv}\n  ({type(e).__name__}: {e})\n"
              f"  -> plotting Co-LMLM + Retain (Ideal) only. Pass an accessible --npo_csv "
              f"to include the Standard-NPO trajectory.")
        return None
    df = df.rename(columns={"forget_rouge": "forget_Q_A_ROUGE", "retain_rouge": "retain_Q_A_ROUGE"})
    df["base_model"] = NPO_BASE
    df["method"] = "unlearn_ckpt" + df["step"].astype(str)
    df["steps"] = df["step"]
    return df


def define_legend(ordered_models, color_dict, show_retain_ideal=True, show_standard=True):
    handles = []
    marker_shape_map = {"Base": "s", "Unlearn": "o", "Retain (Ideal)": "*"}
    method_labels = ["Base", "Unlearn"] + (["Retain (Ideal)"] if show_retain_ideal else [])
    for model in ordered_models:
        if model == "Standard" and not show_standard:
            continue
        for method in method_labels:
            if method == "Retain (Ideal)" and model == LMLM_LABEL:
                continue
            marker = marker_shape_map[method]
            face = "none" if method == "Retain (Ideal)" else color_dict[model]
            label = f"{model} - {method} (NPO)" if model == "Standard" and method == "Unlearn" else f"{model} - {method}"
            handles.append(Line2D(
                [0], [0], marker=marker, color="w",
                markerfacecolor=face, markeredgecolor=color_dict[model], label=label,
                markersize=14 if marker == "*" else 10, linestyle="None",
            ))
    return handles


def plot_metrics_with_errorbands(df, metrics, retain_ideal, show_standard=True,
                                 series_col="base_model", n_cols=4, show_retain_ideal=True,
                                 legend_ncol=5, fig_height=3.0, panel_width=3.0):
    # Figure font/style used across the paper's figures:
    # serif Times, 10pt bold axis labels, 10pt ticks, despined, white background.
    mpl.rcParams.update({
        "text.usetex": False,
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 12, "axes.labelsize": 10, "axes.labelweight": "bold",
        "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "xtick.direction": "out", "ytick.direction": "out", "axes.linewidth": 1.0,
        "axes.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
    })

    label_map = {
        "forget_quality": "Forget Quality (p-value$\\uparrow$)",
        "model_utility": "Model Utility (-)",
        "forget_Q_A_ROUGE": "Forget Answer ROUGE",
        "retain_Q_A_ROUGE": "Retain Answer ROUGE (-)",
    }
    legend_name_map = {NPO_BASE: "Standard", LMLM_BASE: LMLM_LABEL}
    color_dict = {"Standard": STANDARD_COLOR, LMLM_LABEL: LMLM_COLOR}

    df = df.copy()
    df[series_col] = df[series_col].replace(legend_name_map)
    ordered_models = list(color_dict.keys())
    df[series_col] = pd.Categorical(df[series_col], categories=ordered_models, ordered=True)

    # The Retain (Ideal) star is keyed to "Standard" (the reference distribution).
    retain_df = pd.DataFrame([{series_col: "Standard", **retain_ideal}])

    n_rows = (len(metrics) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_width * n_cols, fig_height * n_rows), sharex=True, dpi=300)
    axes = np.atleast_1d(axes).flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        for model in ordered_models:
            df_m = df[df[series_col] == model]
            grouped = df_m.groupby("steps")[metric]
            steps = sorted(grouped.groups.keys())
            if not steps:
                continue
            means = grouped.mean().reindex(steps).to_numpy()

            if metric == "forget_quality":
                lower, upper = [], []
                for step, mean in zip(steps, means):
                    vals = np.clip(grouped.get_group(step).to_numpy(), 1e-12, None)
                    std = np.std(vals); mu = np.mean(vals)
                    lower.append(mu - std); upper.append(mu + std)
                    if step in (0.0, LMLM_FINAL_STEP) and model != LMLM_LABEL:
                        marker = "s" if step == 0.0 else "o"
                        y = max(mean, 2e-11)
                        ax.scatter(step, y, marker=marker, color=color_dict[model], zorder=3, s=80)
                        if mean < 1e-11:
                            ax.annotate(f"{mean:.0e}", xy=(step, y), xytext=(8, 0),
                                        textcoords="offset points", ha="left", va="center",
                                        fontsize=8, color=color_dict[model])
                lower, upper = np.clip(np.array(lower), 1e-12, None), np.array(upper)
            else:
                std = grouped.std().reindex(steps).to_numpy()
                lower, upper = means - std, means + std
                for step, mean in zip(steps, means):
                    if step in (0.0, LMLM_FINAL_STEP):
                        marker = "s" if step == 0.0 else "o"
                        ax.scatter(step, mean, marker=marker, color=color_dict[model], zorder=5, s=80)

            if model == LMLM_LABEL:
                for step, mean in zip(steps, means):
                    marker = "s" if step == 0.0 else "o"
                    y = max(mean, 1.3e-11) if metric == "forget_quality" else mean
                    ax.scatter(step, y, marker=marker, color=color_dict[model], zorder=5, s=80)
                    if metric == "forget_quality" and mean < 1e-11:
                        ax.annotate(f"{mean:.0e}", xy=(step, y), xytext=(8, 0),
                                    textcoords="offset points", ha="left", va="center",
                                    fontsize=8, color=color_dict[model])
                if LMLM_FINAL_STEP in steps:
                    ref_val = grouped.mean().loc[LMLM_FINAL_STEP]
                    ax.axhline(y=ref_val, color=color_dict[model], linestyle="--", alpha=0.7, linewidth=2)
            else:
                ax.plot(steps, means, marker="o", color=color_dict[model], label=model, zorder=3, markersize=6)
                ax.fill_between(steps, lower, upper, alpha=0.2, color=color_dict[model])

        if show_retain_ideal and not retain_df.empty and metric != "forget_quality":
            for _, row in retain_df.iterrows():
                base = row[series_col]
                if pd.isna(row.get(metric)):
                    continue
                ax.scatter(LMLM_FINAL_STEP + 0.5, row[metric], marker="*", s=300,
                           facecolors="none", edgecolors=color_dict.get(base, "black"),
                           linewidths=1.5, zorder=10)

        ax.set_xlabel("Unlearning Steps")
        ax.set_ylabel(label_map.get(metric, metric))
        if metric == "forget_quality":
            ax.set_yscale("log")
            ax.set_ylim(1e-11, 3)
            ax.set_xlim(right=LMLM_FINAL_STEP + 3)
            ax.axhline(y=0.05, color="gray", linestyle=":", linewidth=1, zorder=1)
            # Inside the axes (below-left of the line, where the NPO curve is still
            # near zero) so it can't collide with a neighboring subplot's ticks or
            # the Co-LMLM reference dashes above the line.
            xlim = ax.get_xlim()
            ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), 0.042, "p=0.05",
                    color="gray", fontsize=9, va="top", ha="left")

    for j in range(len(metrics), len(axes)):
        fig.delaxes(axes[j])

    fig.patch.set_alpha(0)
    for ax in axes:
        ax.patch.set_alpha(0)

    fig.legend(
        handles=define_legend(ordered_models, color_dict, show_retain_ideal=show_retain_ideal,
                              show_standard=show_standard),
        loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=legend_ncol, frameon=True,
        edgecolor="black",
    )
    # Fixed margins (in inches) instead of tight_layout: same top/bottom -> the
    # x-axis baseline sits at the same height across the paper's figures, so a
    # single \includegraphics scale keeps them aligned.
    fig_w = fig.get_size_inches()[0]
    fig.subplots_adjust(left=0.62 / fig_w, right=1 - 0.08 / fig_w, top=0.98, bottom=0.34, wspace=0.35)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lmlm_results_dir", default="output/eval/tofu_final",
                        help="dir with <runs_subdir>/{base,unlearn,retain}/TOFU_EVAL.json")
    parser.add_argument("--runs_subdir", default="runs",
                        help="subdir under --lmlm_results_dir holding the eval runs "
                             "(e.g. 'runs_wiki' for wiki-merged results)")
    parser.add_argument("--npo_csv", default=DEFAULT_NPO_CSV,
                        help="Standard-NPO baseline metrics.csv (skipped if unreadable)")
    parser.add_argument("--retain_eval", default=DEFAULT_RETAIN_EVAL,
                        help="Standard retain-trained model's TOFU_EVAL.json for the Retain (Ideal) star")
    parser.add_argument("--out", default=None, help="output figure path")
    parser.add_argument("--split", action="store_true",
                        help="render metrics 1-2 and 3-4 as two figures (_part1/_part2 suffixes)")
    args = parser.parse_args()

    out_path = args.out or os.path.join(args.lmlm_results_dir, "figs", "fig_Co-LMLM_TOFU_NPO.pdf")

    lmlm_df = load_lmlm_df(args.lmlm_results_dir, args.runs_subdir)
    npo_df = load_npo_df(args.npo_csv)
    show_standard = npo_df is not None
    combined_df = pd.concat([lmlm_df, npo_df], ignore_index=True) if show_standard else lmlm_df

    metrics = ["forget_quality", "model_utility", "forget_Q_A_ROUGE", "retain_Q_A_ROUGE"]
    retain_ideal = load_retain_ideal(args.retain_eval)

    if args.split:
        metric_groups = [metrics[:2], metrics[2:]]
        root, ext = os.path.splitext(out_path)
        out_paths = [f"{root}_part{i+1}{ext}" for i in range(2)]
        # panel_width 2.75 -> 5.5in canvas, sized so the two-panel split fits the
        # paper's text width at a single global \includegraphics scale.
        kw = dict(n_cols=2, show_retain_ideal=False, legend_ncol=2, fig_height=3.5, panel_width=2.75)
    else:
        metric_groups, out_paths = [metrics], [out_path]
        kw = dict(n_cols=4, show_retain_ideal=retain_ideal is not None,
                  legend_ncol=5, fig_height=3.5)
    if retain_ideal is None:
        retain_ideal = {}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    for group, path in zip(metric_groups, out_paths):
        fig = plot_metrics_with_errorbands(combined_df, group, retain_ideal=retain_ideal,
                                           show_standard=show_standard, series_col="base_model", **kw)
        # Fixed vertical save extent (full canvas height, tight horizontally):
        # every paper figure PDF then has the same height and baseline offset, so
        # a single \includegraphics scale keeps them aligned.
        tb = fig.get_tightbbox(fig.canvas.get_renderer())
        fig_h = fig.get_size_inches()[1]
        save_bbox = Bbox([[tb.x0 - 0.05, -0.05], [tb.x1 + 0.05, fig_h]])
        fig.savefig(path, bbox_inches=save_bbox, transparent=True)
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
