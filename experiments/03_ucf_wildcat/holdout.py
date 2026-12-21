"""Additional UADFV check. Keep these 49 pairs out of the three-set mean."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from evaluate import HEADS, VAL, load, measure, validation_thresholds
from extract import CHECKPOINT, DATA, HERE, UCFWildcat, digest, load_detector


def check_duplicates(source, archive, names):
    """Compare archived PNG bytes, not video or person identity."""
    manifest = json.loads((DATA / "manifests/FaceForensics++.json").read_text())
    paths = {path.split("FaceForensics++/", 1)[1]
             for section in manifest["FaceForensics++"].values()
             for video in section["train"]["c23"].values() for path in video["frames"]}
    sizes = {(archive.getinfo(path).file_size, archive.getinfo(path).CRC) for path in names}
    with ZipFile(source / "FaceForensics++.zip") as train:
        for path in paths:
            info = train.getinfo(path)
            if (info.file_size, info.CRC) in sizes:
                raise ValueError(f"Possible duplicated training crop {path}")
    return len(paths)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    validation = load(args.output, VAL)
    sha = digest(args.checkpoint)
    if sha != str(validation["checkpoint"]):
        raise ValueError("Use the same FF-ALL checkpoint")
    thresholds = validation_thresholds(validation)
    path = args.source / "UADFV.zip"
    with ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if "/frames/" in n and n.endswith(".png"))
        checked = check_duplicates(args.source, archive, names)
        print("No size+CRC matches in", checked, "training frames", flush=True)
        labels, groups, pairs, images = [], [], [], []
        for name in names:
            _, label, _, video, _ = name.split("/")
            if label not in ("fake", "real"):
                raise ValueError(name)
            labels.append(int(label == "fake"))
            groups.append(video)
            pairs.append(video.split("_")[0])
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            images.append(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC))
    y = np.asarray(labels)
    videos, g = np.unique(groups, return_inverse=True)
    ids, pairs = np.unique(pairs, return_inverse=True)
    if len(videos) != 98 or len(ids) != 49 or len(set(zip(pairs, y))) != 98:
        raise ValueError("Unexpected UADFV structure")
    model = UCFWildcat(load_detector(args.checkpoint)).eval()
    batches = []
    for start in range(0, len(images), 64):
        x = torch.from_numpy(np.stack(images[start:start+64])).cuda().permute(0, 3, 1, 2)
        result = model(x.float().div(255).sub_(0.5).div_(0.5))
        batches.append(torch.stack([result[h] for h in HEADS], dim=1).cpu().numpy())
    scores = dict(zip(HEADS, np.concatenate(batches).T))
    np.savez_compressed(args.output / "UADFV.npz", checkpoint=sha, labels=y, groups=g,
                        pairs=pairs, **scores)
    report = dict(checkpoint_sha256=sha, archive_sha256=digest(path),
                  training_png_checked=checked, size_crc_matches=0, frames=len(y),
                  videos=len(videos), pairs=len(ids), fake_frames=int(y.sum()),
                  metrics={h: measure(y, g, scores[h], thresholds[h]) for h in HEADS})
    (args.output.parent / "holdout.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
