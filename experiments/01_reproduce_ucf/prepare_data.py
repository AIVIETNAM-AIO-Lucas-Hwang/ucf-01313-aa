"""Build the UCF DeepfakeBench manifests from the face crops on disk."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

EXPERIMENT = Path(__file__).resolve().parent
DATA = EXPERIMENT / "data"
FF = "FaceForensics++"
FF_GROUPS = {
    "FF-real": "original_sequences/youtube",
    "FF-DF": "manipulated_sequences/Deepfakes",
    "FF-F2F": "manipulated_sequences/Face2Face",
    "FF-FS": "manipulated_sequences/FaceSwap",
    "FF-NT": "manipulated_sequences/NeuralTextures",
}
# The released Dlib pipeline found no face on any of the 32 sampled frames
# in these training videos. Keep FF++ membership tied to the official split.
FF_KNOWN_EMPTY_TRAIN = {
    ("FF-real", "281"),
    ("FF-DF", "281_474"),
    ("FF-F2F", "281_474"),
    ("FF-NT", "281_474"),
}


def link_dataset(name, source):
    source = source.resolve(strict=True)
    link = DATA / "rgb" / name
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() and link.resolve() == source:
        return link
    link.symlink_to(source, target_is_directory=True)
    return link


def sorted_crops(directory):
    return sorted(directory.glob("*.png"), key=lambda path: int(path.stem))


def video_record(label, crops):
    if not 1 <= len(crops) <= 32:
        raise ValueError(f"Expected 1–32 crops, got {len(crops)} for {label}")
    for frame in crops:
        if not frame.is_file():
            raise FileNotFoundError(frame)
    return {
        "label": label,
        "frames": ["./../" + path.relative_to(EXPERIMENT).as_posix() for path in crops],
    }


def ff_manifests(root):
    datasets = {label: {} for label in FF_GROUPS}
    missing_crops = []
    seen = set()
    for split, expected in (("train", 720), ("val", 140), ("test", 140)):
        pairs = json.loads((root / f"{split}.json").read_text())
        real_ids = {video for pair in pairs for video in pair}
        fake_ids = {f"{first}_{second}" for pair in pairs for first, second in (pair, pair[::-1])}
        if len(real_ids) != expected or len(fake_ids) != expected or real_ids & seen:
            raise ValueError(f"Unexpected official FF++ IDs in {split}")
        seen.update(real_ids)
        for label, path in FF_GROUPS.items():
            videos = {}
            for video in sorted(real_ids if label == "FF-real" else fake_ids):
                crops = sorted_crops(root / path / "c23" / "frames" / video)
                if not crops:
                    if split != "train" or (label, video) not in FF_KNOWN_EMPTY_TRAIN:
                        raise FileNotFoundError(f"No crops for {split} {label} {video}")
                    missing_crops.append({"split": split, "label": label, "video": video})
                    continue
                videos[video] = video_record(label, crops)
            datasets[label][split] = {"c23": videos}
    return datasets, missing_crops


def test_manifest_from_existing(source, dataset, original, staged, compression=None):
    existing = json.loads(source.read_text())[dataset]
    manifest = {}
    for label, splits in existing.items():
        videos = splits["test"]
        if compression:
            videos = videos[compression]
        records = {
            video: video_record(label, [staged / Path(p).relative_to(original) for p in item["frames"]])
            for video, item in videos.items()
        }
        manifest[label] = {"test": {compression: records} if compression else records}
    return manifest


def dfdc_manifest(archive, root):
    with ZipFile(archive) as source:
        labels = json.loads(source.read("DFDC/test/metadata.json"))
    records = {"DFDC_Real": {"test": {}}, "DFDC_Fake": {"test": {}}}
    for name, metadata in sorted(labels.items()):
        video = Path(name).stem
        crops = sorted_crops(root / "frames" / video)
        if not crops:
            continue
        label = "DFDC_Fake" if metadata["is_fake"] else "DFDC_Real"
        records[label]["test"][video] = video_record(label, crops)
    return records, len(labels)


def count(videos):
    return {"videos": len(videos), "frames": sum(len(item["frames"]) for item in videos.values())}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Directory containing the original dataset archives and rgb crops")
    parser.add_argument("dfdc_crops", type=Path, help="Directory containing DFDC test frames/")
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    ff_source = source / "rgb" / FF
    cdf_source = source / "rgb" / "Celeb-DF-v2"
    ff_root = link_dataset(FF, ff_source)
    cdf_root = link_dataset("Celeb-DF-v2", cdf_source)
    dfdc_root = link_dataset("DFDC-test", args.dfdc_crops)
    output = DATA / "manifests"
    output.mkdir(parents=True, exist_ok=True)

    ff, missing_crops = ff_manifests(ff_root)
    write_json(output / f"{FF}.json", {FF: ff})
    for label in FF_GROUPS.keys() - {"FF-real"}:
        write_json(output / f"{label}.json", {label: {"FF-real": ff["FF-real"], label: ff[label]}})
    # The released trainer uses the loader's test mode for periodic validation.
    ff_val = {label: {"test": splits["val"]["c23"]} for label, splits in ff.items()}
    write_json(output / "FF-validation.json", {"FF-validation": ff_val})

    original_manifests = source / "prepared" / "dataset_json"
    cdf = test_manifest_from_existing(
        original_manifests / "Celeb-DF-v2.json", "Celeb-DF-v2", cdf_source, cdf_root
    )
    dfd = test_manifest_from_existing(
        original_manifests / "DeepFakeDetection.json", "DeepFakeDetection", ff_source, ff_root, "c23"
    )
    dfdc, dfdc_listed = dfdc_manifest(source / "DFDC.zip", dfdc_root)
    evaluation = {"Celeb-DF-v2": cdf, "DeepFakeDetection": dfd, "DFDC": dfdc}
    for name, labels in evaluation.items():
        write_json(output / f"{name}.json", {name: labels})

    summary = {
        "ff_c23": {
            split: {label: count(splits[split]["c23"]) for label, splits in ff.items()}
            for split in ("train", "val", "test")
        },
        "ff_missing_crops": missing_crops,
        "evaluation": {
            name: {
                label: count(splits["test"]["c23"] if name == "DeepFakeDetection" else splits["test"])
                for label, splits in labels.items()
            }
            for name, labels in evaluation.items()
        },
        "dfdc_listed_videos": dfdc_listed,
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Prepared {len(list(output.glob('*.json')))} manifests in {output}")


if __name__ == "__main__":
    main()
