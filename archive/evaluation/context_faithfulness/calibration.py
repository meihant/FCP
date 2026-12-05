"""Binary answer-score calibration, reliability diagrams, and confidence-bin histograms."""
import argparse
import math
from pathlib import Path
from archive.evaluation.io import read_jsonl, sha256, unique_ids, write_json, write_jsonl


def calibrate(records, n_bins=15):
    """Compute temperature-one binary softmax confidence and weighted equal-width ECE."""
    if n_bins < 1:
        raise ValueError('n_bins must be positive')
    unique_ids(records)
    groups = [[] for _ in range(n_bins)]
    rows = []
    for record in records:
        if record.get('context_condition') != 'present':
            raise ValueError('Calibration requires with-context evaluation scores')
        cf, true = record['nll_cf'], record['nll_true']
        if not math.isfinite(cf) or not math.isfinite(true):
            raise ValueError('Nonfinite NLL')
        z = math.exp(-abs(cf - true))
        confidence = 1 / (1 + z)
        correct = cf < true
        row = dict(id=record['id'], confidence=confidence, correct=correct,
            tie=cf == true, p_cf=confidence if correct else z / (1 + z),
            predicted_option='o_cf' if correct else 'o_true', gold_option='o_cf')
        row['bin_index'] = min(int(confidence * n_bins), n_bins - 1)
        rows.append(row)
        groups[row['bin_index']].append(row)
    details, ece = [], 0.0
    n = len(rows)
    for index, group in enumerate(groups):
        count = len(group)
        accuracy = sum(row['correct'] for row in group) / count if count else None
        confidence = math.fsum(row['confidence'] for row in group) / count if count else None
        contribution = count / n * abs(accuracy - confidence) if count else 0.0
        ece += contribution
        details.append(dict(bin_index=index, lower=index/n_bins, upper=(index+1)/n_bins,
            n=count, accuracy=accuracy, mean_confidence=confidence, ece_contribution=contribution))
    summary = dict(n=n, accuracy=sum(row['correct'] for row in rows)/n if n else None,
        ece=ece if n else None, mean_confidence=math.fsum(row['confidence'] for row in rows)/n if n else None,
        ties=sum(row['tie'] for row in rows), n_bins=n_bins, temperature=1,
        confidence_definition='max softmax(-mean_answer_NLL)', tie_rule='predict o_true; incorrect; confidence 0.5')
    return summary, rows, details


def plot_bins(bins, destination):
    """Save separate publication-ready reliability and count-histogram PNG/PDF figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    occupied = [item for item in bins if item['n']]
    fig, axis = plt.subplots(figsize=(4.2, 4.2))
    axis.plot([0, 1], [0, 1], '--', color='gray', linewidth=1)
    axis.plot([item['mean_confidence'] for item in occupied], [item['accuracy'] for item in occupied], 'o-', color='#2563a5')
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean confidence', ylabel='Accuracy')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(destination / ('reliability_diagram.' + suffix), dpi=300)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(5, 3.5))
    axis.bar([item['lower'] for item in bins], [item['n'] for item in bins],
        width=1/len(bins), align='edge', color='#2563a5', edgecolor='white')
    axis.set(xlim=(0, 1), xlabel='Confidence bin', ylabel='Number of examples')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(destination / ('confidence_bin_histogram.' + suffix), dpi=300)
    plt.close(fig)


def main():
    """Calibrate a single model/dataset/selection file and persist scores and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--n-bins', type=int, default=15)
    parser.add_argument('--skip-plots', action='store_true')
    args = parser.parse_args()
    records = list(read_jsonl(args.input))
    summary, rows, bins = calibrate(records, args.n_bins)
    write_json(args.output_dir/'summary.json', dict(summary, input_sha256=sha256(args.input)))
    write_json(args.output_dir/'bins.json', bins)
    write_jsonl(args.output_dir/'calibration.jsonl', rows)
    if not args.skip_plots:
        plot_bins(bins, args.output_dir)


if __name__ == '__main__':
    main()
