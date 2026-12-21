"""Evaluate aligned frame scores. Never choose a threshold on external labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
EXTERNAL = ("Celeb-DF-v2", "DeepFakeDetection", "DFDC")
HEADS = ("ucf", "local_mean", "wildcat", "hybrid")
VAL = "FF-validation"


def validation_thresholds(validation, *, balanced=True):
    thresholds = {}
    prior = 0.5 if balanced else validation["labels"].mean()
    for head in HEADS:
        fpr, tpr, cut = roc_curve(validation["labels"], validation[head])
        thresholds[head] = float(cut[np.argmax(prior * tpr - (1 - prior) * fpr)])
    return thresholds


def measure(y, g, logits, threshold):
    prob = expit(logits.astype(np.float64))
    pred = logits > 0
    fake = y == 1
    recall = pred[fake].mean()
    specificity = 1 - pred[~fake].mean()
    counts = np.bincount(g)
    video_prob = np.bincount(g, weights=prob) / counts
    video_y = np.bincount(g, weights=y) / counts
    if not np.isin(video_y, [0, 1]).all():
        raise ValueError("Inconsistent labels within a video")
    calibrated = logits >= threshold
    return dict(
        acc=float(np.mean(pred == y)), auc=float(roc_auc_score(y, prob)),
        balanced_acc=float((recall + specificity) / 2),
        recall_fake=float(recall), recall_real=float(specificity),
        video_auc=float(roc_auc_score(video_y, video_prob)),
        video_acc=float(np.mean((video_prob > 0.5) == video_y)),
        val_threshold_acc=float(np.mean(calibrated == y)),
        val_threshold_balanced_acc=float((calibrated[fake].mean() + 1 - calibrated[~fake].mean()) / 2),
    )


def paired_bootstrap(data, repeats, rng):
    """Resample whole videos, keeping all methods paired and video class counts fixed."""
    y, g = data["labels"], data["groups"]
    counts = np.bincount(g)
    fake = np.bincount(g, weights=y) > 0
    correct = np.stack([np.bincount(g, weights=(data[h] > 0) == y) for h in HEADS])
    gains = correct[1:] - correct[0]
    by_class = []
    totals = []
    for label in [False, True]:
        ids = np.flatnonzero(fake == label)
        sample = rng.choice(ids, (repeats, len(ids)))
        totals.append(counts[sample].sum(1))
        by_class.append(np.stack([x[sample].sum(1) for x in gains]))
    acc = sum(by_class) / sum(totals)
    balanced = (by_class[0] / totals[0] + by_class[1] / totals[1]) / 2
    return np.stack([acc, balanced])


def intervals(deltas):
    return {h: {k: (100 * np.quantile(deltas[m, i], [0.025, 0.975])).tolist()
                for m, k in enumerate(["acc", "balanced_acc"])}
            for i, h in enumerate(HEADS[1:])}


def load(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as raw:
        return dict(raw)


def evaluate(folder, repeats=2000):
    validation = load(folder, VAL)
    thresholds = validation_thresholds(validation)
    accuracy_cutoffs = validation_thresholds(validation, balanced=False)
    sha = str(validation["checkpoint"])
    rng = np.random.default_rng(1024)
    results, info, bootstrap, ci = {}, {}, [], {}
    for name in (VAL, *EXTERNAL):
        data = validation if name == VAL else load(folder, name)
        if str(data["checkpoint"]) != sha:
            raise ValueError(f"Mixed checkpoints in {folder}")
        y, g = data["labels"], data["groups"]
        info[name] = dict(frames=len(y), fake_frames=int(y.sum()), videos=len(np.unique(g)),
                          manifest_sha256=str(data["manifest"]))
        results[name] = {h: measure(y, g, data[h], thresholds[h]) for h in HEADS}
        for h in HEADS:
            pred = data[h] >= accuracy_cutoffs[h]
            results[name][h]["val_acc_optimal_acc"] = float(np.mean(pred == y))
            results[name][h]["val_acc_optimal_balanced_acc"] = float(
                (pred[y == 1].mean() + 1 - pred[y == 0].mean()) / 2)
        if name != VAL:
            bootstrap.append(paired_bootstrap(data, repeats, rng))
            ci[name] = intervals(bootstrap[-1])
    macro = {h: {metric: float(np.mean([results[d][h][metric] for d in EXTERNAL]))
                 for metric in results[VAL][h]} for h in HEADS}
    ci["macro"] = intervals(np.mean(bootstrap, axis=0))
    delta = {h: {k: 100 * (v - macro["ucf"][k]) for k, v in macro[h].items()}
             for h in HEADS[1:]}
    return dict(checkpoint_sha256=sha, data=info, validation_logit_thresholds=thresholds,
                validation_acc_optimal_thresholds=accuracy_cutoffs,
                datasets=results, macro=macro, delta_pp=delta, bootstrap_repeats=repeats,
                paired_video_ci95_pp=ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=HERE / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    options = parser.parse_args()
    report = evaluate(options.input)
    options.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["macro"], indent=2))
