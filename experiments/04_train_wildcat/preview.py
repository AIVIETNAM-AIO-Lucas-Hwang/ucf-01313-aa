"""Evaluate both models on a separate, previously unused DFDC Preview test split."""
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from extract import CHECKPOINT, UCFWildcat, digest, load_detector


@torch.inference_mode()
def preview(root, output):
    receipt = json.loads((output / "trained.json").read_text())
    if digest(output / "best.pth") != receipt["checkpoint_sha256"]:
        raise ValueError("Expected the completed training checkpoint")
    cv2.setNumThreads(1)
    models = [UCFWildcat(load_detector(p)).eval() for p in (CHECKPOINT, output / "best.pth")]
    frames, labels, groups, scores = [], [], [], []

    def flush():
        x = torch.from_numpy(np.stack(frames)).cuda().permute(0, 3, 1, 2)
        x = x.float().div_(255).sub_(0.5).div_(0.5)
        logits = torch.stack([m(x)["hybrid" if i else "ucf"] for i, m in enumerate(models)])
        scores.append(logits.cpu().numpy())
        frames.clear()

    with ZipFile(root / "DFDCP.zip") as archive:
        meta = json.loads(archive.read("dataset.json"))
        split = {(k.split("/")[0], Path(k).stem): v["label"] for k, v in meta.items()
                 if v["set"] == "test"}
        assert len(split) == 777
        videos = {}
        for item in sorted(archive.infolist(), key=lambda info: info.header_offset):
            parts = item.filename.split("/")
            if len(parts) != 4 or parts[1] != "frames" or not parts[-1].endswith(".png"):
                continue
            key = parts[0], parts[2]
            if key not in split:
                continue
            img = cv2.imdecode(np.frombuffer(archive.read(item), np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC))
            labels.append({"fake": 1, "real": 0}[split[key]])
            groups.append(videos.setdefault(key, len(videos)))
            if len(frames) == 64:
                flush()
        if frames:
            flush()
    assert len(labels) == 17222 and sum(labels) == 11321
    baseline, trained = np.concatenate(scores, axis=1)
    np.savez_compressed(output / "preview.npz", labels=labels, groups=groups,
                        baseline=baseline, trained=trained, checkpoint=receipt["checkpoint_sha256"],
                        original=digest(CHECKPOINT), listed_videos=len(split))
    print("DFDCP test", len(videos), "videos with crops out of", len(split), flush=True)
