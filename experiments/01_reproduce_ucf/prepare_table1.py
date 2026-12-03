"""Prepare the four FF-wo training configurations and validation manifests."""

from pathlib import Path
import json

import yaml


ROOT = Path(__file__).resolve().parent
DEEPFAKEBENCH = ROOT / "DeepfakeBench"
MANIFESTS = ROOT / "data" / "manifests"
CONFIGS = ROOT / "config" / "table1"
VARIANTS = ("DF", "F2F", "FS", "NT")


def prepare():
    template = DEEPFAKEBENCH / "training" / "config" / "detector" / "ucf.yaml"
    validation = json.loads((MANIFESTS / "FF-validation.json").read_text())["FF-validation"]
    summary = {}
    CONFIGS.mkdir(parents=True, exist_ok=True)
    for omitted in VARIANTS:
        name = f"FF-wo-{omitted}"
        config = yaml.safe_load(template.read_text())
        config["train_dataset"].remove(f"FF-{omitted}")
        assert set(config["train_dataset"]) == {f"FF-{part}" for part in VARIANTS if part != omitted}

        # The method head has one output per active forgery plus one for real.
        config["label_dict"].update(
            {label: index for index, label in enumerate(config["train_dataset"], start=1)}
        )
        validation_name = f"{name}-validation"
        eligible_labels = ["FF-real", *config["train_dataset"]]
        config["test_dataset"] = [validation_name]
        config["early_stop_dataset"] = validation_name
        retained_validation = {label: validation[label] for label in eligible_labels}
        (MANIFESTS / f"{validation_name}.json").write_text(
            json.dumps({validation_name: retained_validation}, separators=(",", ":")) + "\n"
        )

        train_frames = {}
        for label in config["train_dataset"]:
            manifest = json.loads((MANIFESTS / f"{label}.json").read_text())[label]
            assert set(manifest) == {"FF-real", label}
            groups = manifest[label]["train"]["c23"]
            train_frames[label] = sum(len(video["frames"]) for video in groups.values())
            assert not set(groups) & set(validation[label]["test"]), (name, label)
        summary[name] = {
            "training_manipulations": config["train_dataset"],
            "training_fake_crops": train_frames,
            "validation": validation_name,
            "validation_crops": sum(
                len(video["frames"])
                for group in retained_validation.values()
                for video in group["test"].values()
            ),
        }
        (CONFIGS / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (CONFIGS / "splits.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    prepare()
