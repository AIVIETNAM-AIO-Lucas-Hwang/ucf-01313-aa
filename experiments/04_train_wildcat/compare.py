"""Paired comparison against Experiment 1 with thresholds fixed before testing."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "03_ucf_wildcat"
sys.path.insert(0, str(EXP3))
from evaluate import EXTERNAL, VAL, load, measure, validation_thresholds
from uncertainty import rank_plan, weighted_auc

REPEATS = 1000
ESTIMATES = ("acc", "balanced_acc", "auc")


def bootstrap(y, g, old, new, rng, pairs=None):
    """Paired bootstrap preserves frames within a video and UADFV real/fake pairs."""
    unit = g if pairs is None else pairs
    sets = ([np.unique(unit[y == i]) for i in (0, 1)] if pairs is None else [np.unique(unit)])
    counts = np.bincount(unit)
    plans = [rank_plan(y, unit, scores) for scores in (old, new)]
    gain = ((new > 0) == y).astype(float) - ((old > 0) == y).astype(float)
    totals = np.stack([np.bincount(unit, weights=(y == i)) for i in (0, 1)])
    correct = np.stack([np.bincount(unit, weights=gain * (y == i)) for i in (0, 1)])
    draws = np.empty((REPEATS, 3))
    for i in range(REPEATS):
        sample = np.concatenate([rng.choice(ids, len(ids)) for ids in sets])
        weights = np.bincount(sample, minlength=len(counts))
        n = totals @ weights
        d = correct @ weights
        draws[i] = (d.sum() / n.sum(), (d / n).mean(),
                    weighted_auc(plans[1], weights) - weighted_auc(plans[0], weights))
    return draws


def summarize(old, new, draws):
    return dict(ucf=old, trained_hybrid=new,
                delta_pp={key: 100 * (new[key] - old[key]) for key in old},
                ci95_pp={name: (100 * np.quantile(draws[:, i], [.025, .975])).tolist()
                         for i, name in enumerate(ESTIMATES)})


def compare(output, preview_enabled=True):
    receipt = json.loads((output / "trained.json").read_text())
    original = EXP3 / "runs"
    retrained = output / "runs"
    base_val, new_val = [load(folder, VAL) for folder in [original, retrained]]
    base_sha = str(base_val["checkpoint"])
    new_sha = receipt["checkpoint_sha256"]
    if new_sha == base_sha or new_sha != str(new_val["checkpoint"]):
        raise ValueError("Wrong training checkpoint")
    np.testing.assert_array_equal(base_val["manifest"], new_val["manifest"])
    cutoffs = [validation_thresholds(base_val)["ucf"], validation_thresholds(new_val)["hybrid"]]
    report = dict(baseline_sha256=base_sha, trained_sha256=new_sha,
                  primary="hybrid, logit > 0", selected_validation_auc=receipt["validation_auc"],
                  bootstrap_repeats=REPEATS, external_mean_sets=EXTERNAL, datasets={})
    rng = np.random.default_rng(1024)
    resamples = []
    for ds in (*EXTERNAL, "UADFV"):
        base, current = load(original, ds), load(retrained, ds)
        for key in ("labels", "groups", "pairs" if ds == "UADFV" else "manifest"):
            np.testing.assert_array_equal(base[key], current[key])
        if str(current["checkpoint"]) != new_sha or str(base["checkpoint"]) != base_sha:
            raise ValueError(ds)
        if ds == "UADFV":
            archives = [json.loads((p / "holdout.json").read_text())["archive_sha256"]
                        for p in (EXP3, output)]
            if archives[0] != archives[1]:
                raise ValueError("Different UADFV archives")
        y, g, a, b = base["labels"], base["groups"], base["ucf"], current["hybrid"]
        draws = bootstrap(y, g, a, b, rng, base.get("pairs"))
        if ds in EXTERNAL:
            resamples.append(draws)
        result = summarize(measure(y, g, a, cutoffs[0]), measure(y, g, b, cutoffs[1]), draws)
        report["datasets"][ds] = dict(result, frames=len(y), videos=len(np.unique(g)))
    def average(model):
        return {key: float(np.mean([report["datasets"][ds][model][key] for ds in EXTERNAL]))
                for key in report["datasets"][EXTERNAL[0]][model]}
    report["macro"] = summarize(average("ucf"), average("trained_hybrid"), np.mean(resamples, axis=0))
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if preview_enabled:
        if not (output / "preview.npz").exists():
            from preview import preview
            preview(Path(os.environ.get("UCF_DATA", Path.home() / "datasets")), output)
        p = load(output, "preview")
        if str(p["checkpoint"]) != new_sha or str(p["original"]) != base_sha:
            raise ValueError("Stale DFDCP predictions")
        y, g, a, b = p["labels"], p["groups"], p["baseline"], p["trained"]
        result = summarize(measure(y, g, a, cutoffs[0]), measure(y, g, b, cutoffs[1]),
                           bootstrap(y, g, a, b, rng))
        report["datasets"]["DFDCP"] = dict(result, frames=len(y), videos=len(np.unique(g)),
                                             listed_videos=int(p["listed_videos"]))
        (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    report = compare(Path(sys.argv[1]))
    print(json.dumps(report["macro"], indent=2))
