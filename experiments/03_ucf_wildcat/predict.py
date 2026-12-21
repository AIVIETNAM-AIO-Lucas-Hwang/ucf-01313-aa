"""Score aligned face crops with one UCF checkpoint or an equal-logit ensemble."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import torch

from extract import CHECKPOINT, UCFWildcat, load_detector


def read_crop(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", action="append", type=Path,
                        help="Repeat once per member. Default is the original FF-ALL model.")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        models = [UCFWildcat(load_detector(p)).eval() for p in args.checkpoint or [CHECKPOINT]]
    for start in range(0, len(args.images), 32):
        paths = args.images[start:start + 32]
        batch = torch.from_numpy(np.stack([read_crop(p) for p in paths]))
        inputs = batch.cuda().permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5)
        outputs = [model(inputs) for model in models]
        scores = {h: torch.stack([out[h] for out in outputs]).mean(0).sigmoid().tolist()
                  for h in outputs[0]}
        for i, path in enumerate(paths):
            print(json.dumps({"crop": str(path), "fake_scores": {h: s[i] for h, s in scores.items()}}))


if __name__ == "__main__":
    main()
