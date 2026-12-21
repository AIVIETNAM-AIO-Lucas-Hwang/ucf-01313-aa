"""Compare the frozen UCF head and spatial pooling on identical crops."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from wildcat import UCFWildcat

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "01_reproduce_ucf"
BENCH = BASE / "DeepfakeBench"
TRAIN = BENCH / "training"
RUN = BASE / "runs/ucf_2026-12-01-19-24-36"
CHECKPOINT = RUN / "test/FF-validation/ckpt_best.pth"
DATA = BASE / "data"
SETS = ("FF-validation", "Celeb-DF-v2", "DeepFakeDetection", "DFDC")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Crops(torch.utils.data.Dataset):
    def __init__(self, name, rgb_root):
        manifest = DATA / "manifests" / (name + ".json")
        self.sha = digest(manifest)
        labels = yaml.safe_load((TRAIN / "config/test_config.yaml").read_text())["label_dict"]
        self.paths, self.labels, self.groups = [], [], []
        group = 0
        for section in json.loads(manifest.read_text())[name].values():
            videos = section["test"].get("c23", section["test"])
            for video in videos.values():
                for path in video["frames"]:
                    relative = Path(path).relative_to("../data")
                    if relative.parts[0] == "rgb" and relative.parts[1] != "DFDC-test":
                        absolute = rgb_root.joinpath(*relative.parts[1:])
                    else:
                        absolute = DATA / relative
                    self.paths.append(str(absolute))
                    self.labels.append(labels[video["label"]])
                    self.groups.append(group)
                group += 1

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.paths[idx])
        if img is None:
            raise FileNotFoundError(self.paths[idx])
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC)


def load_detector(checkpoint):
    sys.path[:0] = [str(TRAIN), str(BENCH), str(BENCH / ".runtime/packages")]
    # DeepfakeBench loads a dlib asset relative to its working directory on import.
    previous = Path.cwd()
    try:
        os.chdir(BENCH)
        from detectors.ucf_detector import UCFDetector
    finally:
        os.chdir(previous)
    config = yaml.safe_load((TRAIN / "config/detector/ucf.yaml").read_text())
    config["pretrained"] = str(BENCH / config["pretrained"])
    model = UCFDetector(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.eval().cuda().to(memory_format=torch.channels_last)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-root", type=Path, default=DATA / "rgb")
    parser.add_argument("--output", type=Path, default=HERE / "runs")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    sha = digest(args.checkpoint)
    detector = load_detector(args.checkpoint)
    model = UCFWildcat(detector).eval()
    print("checkpoint", sha, torch.cuda.get_device_name(), flush=True)
    for name in SETS:
        crops = Crops(name, args.rgb_root)
        loader = torch.utils.data.DataLoader(crops, batch_size=args.batch_size,
                                            num_workers=args.workers, pin_memory=True)
        scores = []
        for i, batch in enumerate(loader):
            images = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            images.sub_(0.5).div_(0.5)
            result = model(images)
            if i == 0:
                labels = torch.tensor(crops.labels[:len(images)], device="cuda")
                ref = detector({"image": images, "label": labels}, inference=True)["prob"]
                torch.testing.assert_close(result["ucf"].sigmoid(), ref, atol=1e-5, rtol=1e-5)
            scores.append(torch.stack(list(result.values()), dim=1).cpu().numpy())
            if i % 100 == 0 or i + 1 == len(loader):
                print(name, i + 1, "/", len(loader), flush=True)
        array = np.concatenate(scores)
        if not np.isfinite(array).all() or len(array) != len(crops):
            raise ValueError(name)
        np.savez_compressed(args.output / (name + ".npz"), labels=crops.labels,
                            groups=crops.groups, checkpoint=sha, manifest=crops.sha,
                            **dict(zip(result, array.T)))


if __name__ == "__main__":
    main()
