"""FF++ only. Train RGB and landmarks come from the same cropped c23 archive."""
import io
import json
import os
import random
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "04_train_wildcat"
sys.path.append(str(TRAINING))
from prepare import PACK, records, MANIFEST, prepare

ROOT = Path(os.getenv("UCF_DATA", Path.home() / "datasets"))
LANDMARKS = HERE / "cache/train_landmarks.npy"
LABELS = {"FF-real": 0, "FF-DF": 1, "FF-F2F": 2, "FF-FS": 3, "FF-NT": 4}


def read_rgb(archive, path):
    im = cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.shape != (256, 256, 3):
        raise ValueError(f"Unexpected crop {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def audit():
    train, val = records()
    if not PACK.is_file():
        prepare(ROOT)
    LANDMARKS.parent.mkdir(exist_ok=True)
    paths = train["FF-real"]
    with ZipFile(ROOT / "FaceForensics++.zip") as z:
        ids = {key: {s for pair in json.loads(z.read(key + ".json")) for s in pair}
               for key in ["train", "val", "test"]}
        assert all(not (ids[x] & ids[y]) for x, y in [("train","val"),("train","test"),("val","test")])
        for key, split in [("train",train), ("val",val)]:
            assert all(set(p.split("/")[-2].split("_")) <= ids[key] for v in split.values() for p in v)
        lm = np.stack([np.load(io.BytesIO(z.read(p.replace("/frames/", "/landmarks/")[:-4]+".npy")),
                               allow_pickle=False) for p in paths]).astype(np.int32)
        assert lm.shape == (len(paths),81,2)
        with ZipFile(PACK) as cached:
            for samples in (train, val):
                for group in samples.values():
                    assert all((cached.getinfo(p).CRC, cached.getinfo(p).file_size) ==
                               (z.getinfo(p).CRC, z.getinfo(p).file_size) for p in group)
                    for path in group[::250]:
                        read_rgb(cached,path)
    eyes = lm[:,42:48].mean(1) - lm[:,36:42].mean(1)
    angles = np.abs(np.degrees(np.arctan2(eyes[:,1],eyes[:,0])))
    report = dict(official_split={k:len(v) for k,v in ids.items()}, source_overlap=0,
                  train={k:len(v) for k,v in train.items()}, val={k:len(v) for k,v in val.items()},
                  eye_tilt_deg_p50_p95=np.percentile(angles, [50,95]).tolist(),
                  train_real_landmarks=len(lm), cached_bytes_checked_by_crc=True,
                  max_frames_per_video=max(len(v["frames"]) for s in json.loads(
                      (MANIFEST / "FaceForensics++.json").read_text())["FaceForensics++"].values()
                      for v in s["train"]["c23"].values()))
    np.save(LANDMARKS, lm)
    (HERE / "split_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report, flush=True)


def augment(image, flip, brightness, contrast, quality):
    if flip:
        image = cv2.flip(image,1)
    if brightness or contrast != 1:
        image = np.clip(image.astype(np.float32)*contrast + brightness, 0, 255).astype(np.uint8)
    if quality:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise ValueError("JPEG encode failed")
        image = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return image


def sample_aug():
    jitter = random.random() < .5
    return (random.random() < .5, random.uniform(-25,25) if jitter else 0,
            random.uniform(.9,1.1) if jitter else 1, random.randint(40,100) if random.random()<.5 else 0)


class Crops(torch.utils.data.Dataset):
    archive = None

    def rgb(self, path):
        if self.archive is None:
            self.archive = ZipFile(PACK)
        return read_rgb(self.archive, path)


class Train(Crops):
    def __init__(self, split, sbi):
        self.real = split["FF-real"]
        self.fake = [(p,LABELS[k]) for k,paths in split.items() if k != "FF-real" for p in paths]
        self.landmarks = np.load(LANDMARKS, mmap_mode="r") if sbi else None

    def __len__(self):
        return len(self.fake)

    def __getitem__(self, index):
        path, label = self.fake[index]
        idx = random.randrange(len(self.real))
        real = self.rgb(self.real[idx])
        if self.landmarks is not None and random.random() < .5:
            from self_blend import make_pair
            real, fake = make_pair(real, self.landmarks[idx])
            label = 5
        else:
            fake = self.rgb(path)
        # Both members see the same type and strength of postprocessing.
        settings = sample_aug()
        return augment(real, *settings), augment(fake, *settings), label


class Validation(Crops):
    def __init__(self, split):
        self.items = [(p, int(k != "FF-real")) for k,v in split.items() for p in v]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        p, label = self.items[index]
        return self.rgb(p), label


if __name__ == "__main__":
    audit()
