"""Exploratory equal-logit ensemble. Compare it to each checkpoint separately."""
import json

import numpy as np

from evaluate import (EXTERNAL, HEADS, HERE, VAL, evaluate, intervals, load, measure,
                      paired_bootstrap, validation_thresholds)


def combine(a, b):
    for field in ("labels", "groups", "manifest", "pairs"):
        if field in a or field in b:
            np.testing.assert_array_equal(a[field], b[field], err_msg=field)
    if a["checkpoint"] == b["checkpoint"]:
        raise ValueError("Expected two distinct checkpoint files")
    scores = dict(a)
    scores["checkpoint"] = str(a["checkpoint"]) + "+" + str(b["checkpoint"])
    for head in HEADS:
        scores[head] = (a[head] + b[head]) / 2
    return scores


def main():
    original, rerun = HERE / "runs", HERE / "replicate/runs"
    output = HERE / "ensemble/runs"
    output.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(1024)
    draws = []
    first = json.loads((original.parent / "holdout.json").read_text())
    second = json.loads((rerun.parent / "holdout.json").read_text())
    if first["archive_sha256"] != second["archive_sha256"]:
        raise ValueError("Different UADFV archives")
    for name in (VAL, *EXTERNAL, "UADFV"):
        a, b = load(original, name), load(rerun, name)
        if (str(a["checkpoint"]), str(b["checkpoint"])) != (
                first["checkpoint_sha256"], second["checkpoint_sha256"]):
            raise ValueError(f"Inconsistent checkpoint pair on {name}")
        avg = combine(a, b)
        np.savez_compressed(output / f"{name}.npz", **avg)
        if name in EXTERNAL:
            # Compare the new ensemble heads to the original single UCF, too.
            draws.append(paired_bootstrap({**avg, "ucf": a["ucf"]}, 2000, rng))
    report = evaluate(output)
    report["member_sha256"] = report.pop("checkpoint_sha256").split("+")
    report["ci95_vs_single_ucf_pp"] = intervals(np.mean(draws, axis=0))
    thresholds = validation_thresholds(load(output, VAL))
    holdout = load(output, "UADFV")
    report["extra_UADFV"] = {h: measure(holdout["labels"], holdout["groups"], holdout[h], thresholds[h])
                             for h in HEADS}
    (output.parent / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["macro"], indent=2))


if __name__ == "__main__":
    main()
