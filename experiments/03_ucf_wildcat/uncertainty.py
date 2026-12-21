"""Paired cluster bootstrap for frame AUC, including ties and repeated videos."""
import json

import numpy as np
from scipy.special import expit

from evaluate import EXTERNAL, HEADS, HERE, load


def rank_plan(labels, groups, logits):
    """Precompute how many negatives fall below/at each positive score."""
    positive = labels == 1
    score = expit(logits.astype(np.float64))
    order = np.argsort(score[~positive])
    negatives = score[~positive][order]
    left = np.searchsorted(negatives, score[positive], side="left")
    right = np.searchsorted(negatives, score[positive], side="right")
    return groups[~positive][order], groups[positive], left, right


def weighted_auc(plan, weights):
    negative, positive, left, right = plan
    cumulative = np.empty(len(negative) + 1, dtype=np.float64)
    cumulative[0] = 0
    np.cumsum(weights[negative], out=cumulative[1:])
    pos_weight = weights[positive]
    numerator = np.sum((cumulative[left] + cumulative[right]) * pos_weight)
    return numerator / (2 * cumulative[-1] * pos_weight.sum())


def distribution(name, folders, rng, repeats):
    records = [load(HERE / folder, name) for folder in folders]
    ref = records[0]
    y, g = ref["labels"], ref["groups"]
    for other in records[1:]:
        for key in ("labels", "groups", "manifest"):
            np.testing.assert_array_equal(ref[key], other[key])
    plans = [rank_plan(y, g, a[h]) for a in records for h in HEADS]
    real = np.unique(g[y == 0])
    fake = np.unique(g[y == 1])
    if np.intersect1d(real, fake).size:
        raise ValueError("Mixed labels in a video")
    result = np.empty((repeats, len(plans)))
    for i in range(repeats):
        sample = np.concatenate([rng.choice(ids, len(ids)) for ids in [real, fake]])
        weights = np.bincount(sample, minlength=g.max() + 1)
        result[i] = [weighted_auc(p, weights) for p in plans]
    return result


def main():
    repeats = 1000
    rng = np.random.default_rng(1024)
    folders = ("runs", "replicate/runs", "ensemble/runs")
    names = ["original", "replicate", "ensemble"]
    draws = {}
    for name in EXTERNAL:
        draws[name] = distribution(name, folders, rng, repeats)
        print(name, flush=True)
    draws["macro"] = np.mean(list(draws.values()), axis=0)
    report = {"repeats": repeats, "delta_auc_ci95_pp": {}}
    for dataset, samples in draws.items():
        intervals = {}
        for i, prefix in enumerate(names):
            base = i * len(HEADS)
            for j, head in enumerate(HEADS):
                for label, ref in [("single_ucf", 0), ("same_ucf", base)]:
                    if base + j == ref or (base == 0 and label == "same_ucf"):
                        continue
                    delta = 100 * (samples[:, base + j] - samples[:, ref])
                    intervals[f"{prefix}_{head}_vs_{label}"] = np.quantile(delta, [.025, .975]).tolist()
        report["delta_auc_ci95_pp"][dataset] = intervals
    (HERE / "auc_intervals.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
