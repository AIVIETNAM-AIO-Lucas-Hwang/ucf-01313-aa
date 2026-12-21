"""End-to-end FF-ALL training. No external dataset is consulted in this program."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from prepare import HERE, MANIFEST, PACK, records

EXP3 = HERE.parent / "03_ucf_wildcat"
BENCH = HERE.parent / "01_reproduce_ucf/DeepfakeBench"
sys.path[:0] = [str(EXP3), str(BENCH / "training"), str(BENCH), str(BENCH / ".runtime/packages")]
from wildcat import UCFWildcat, spatial_pool
from extract import digest

# DeepfakeBench imports a relative dlib asset during module initialization.
previous_dir = Path.cwd()
try:
    os.chdir(BENCH)
    from detectors.ucf_detector import UCFDetector
    from dataset.pair_dataset import pairDataset
finally:
    os.chdir(previous_dir)

SEED = 1024
MASK_WEIGHT = 0.05
MAX_EPOCHS = 15
MIN_EPOCHS = 6
PATIENCE = 3


class Packed:
    archive = None

    def decode(self, name, mode):
        if self.archive is None:
            self.archive = ZipFile(PACK)
        img = cv2.imdecode(np.frombuffer(self.archive.read(name), np.uint8), mode)
        if img is None:
            raise ValueError(f"Bad image: {name}")
        return cv2.resize(img, (256, 256), interpolation=cv2.INTER_CUBIC)

    def load_rgb(self, path):
        return cv2.cvtColor(self.decode(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def load_mask(self, path):
        if path.startswith("original_sequences/"):
            return np.zeros((256, 256, 1), dtype=np.float32)
        return self.decode(path, cv2.IMREAD_GRAYSCALE).astype(np.float32)[..., None] / 255


class TrainingPairs(Packed, pairDataset):
    def __init__(self, config, split):
        self.config = config
        self.transform = self.init_data_aug_method()
        self.real_imglist = [(p, 0, 0) for p in split["FF-real"]]
        self.fake_imglist = [(p, config["label_dict"][k], 1) for k in config["train_dataset"]
                             for p in split[k]]


class Validation(Packed, torch.utils.data.Dataset):
    def __init__(self, split):
        self.items = [(p, int(k != "FF-real")) for k, paths in split.items() for p in paths]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.load_rgb(path), label


def region_loss(local_scores, masks):
    """Soft spatial supervision only where a fake mask has foreground and background."""
    target = F.adaptive_avg_pool2d(masks.float().unsqueeze(1), (8, 8)).flatten(1)
    valid = (target.amax(1) > 0) & (target.amin(1) < 1)
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
    per_image = F.kl_div(local_scores.float().log_softmax(-1), target, reduction="none").sum(1)
    return (per_image * valid).sum() / valid.sum().clamp_min(1)


class TrainWildcat(UCFDetector):
    def classifier(self, features):
        specific, common = super().classifier(features)
        # UCF shuffles common maps in-place within each class for reconstruction.
        # Keep the original order for spatial targets and the binary classifier.
        self.original = common.clone()
        return specific, common

    def training_losses(self, batch):
        pred = super().forward(batch)
        common = self.original
        self.original = None
        head = self.head_sha
        global_logits = head.mlp(head.pool(common).flatten(1)).float()
        patches = head.mlp(common.flatten(2).transpose(1, 2)).float()
        margins = patches[..., 1] - patches[..., 0]
        pooled = spatial_pool(margins)
        local_logits = torch.stack([-pooled, pooled], dim=1) / 2
        # The difference of these logits equals Experiment 3's hybrid margin.
        pred["cls"] = head.do((global_logits + local_logits) / 2)
        losses = super().get_train_losses(batch, pred)
        masks = batch["mask"].chunk(2)[1]
        losses["region"] = region_loss(margins.chunk(2)[1], masks)
        losses["overall"] = losses["overall"] + MASK_WEIGHT * losses["region"]
        return losses


@torch.inference_mode()
def validate(model, loader, smoke=False):
    model.eval()
    scoring = UCFWildcat(model).eval()
    labels, scores = [], []
    for x, y in loader:
        rgb = x.cuda(non_blocking=True).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5)
        output = scoring(rgb)["hybrid"]
        if smoke:
            assert torch.isfinite(output).all()
            model.train()
            return
        scores.append(output.cpu().numpy())
        labels.append(y.numpy())
    model.train()
    return float(roc_auc_score(np.concatenate(labels), np.concatenate(scores)))


def save_atomic(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def log(event, **kwargs):
    print(json.dumps(dict(time=time.strftime("%F %T"), event=event, **kwargs),
                     allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    cfg = yaml.safe_load((BENCH / "training/config/detector/ucf.yaml").read_text())
    cfg.update(with_mask=True, lmdb=False, ddp=False, local_rank=0,
               pretrained=str(BENCH / cfg["pretrained"]))
    train, valid = records()
    train_set = TrainingPairs(cfg, train)
    val_set = Validation(valid)
    assert len(train_set) == 91891 and len(val_set) == 22354
    loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=2 if args.smoke else 8,
                        pin_memory=True, persistent_workers=True, collate_fn=train_set.collate_fn)
    validation = DataLoader(val_set, batch_size=96, num_workers=1 if args.smoke else 4,
                            pin_memory=True, persistent_workers=True)
    model = TrainWildcat(cfg).cuda().to(memory_format=torch.channels_last)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=0.0002, weight_decay=0.0005, fused=True)
    best, reference, stale, start = -1., -1., 0, 0
    latest = output / "latest.pt"
    chosen = output / "best.pth"
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, best, reference, stale = [state[k] for k in ("epoch", "best", "reference", "stale")]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        del state
    elif latest.exists() or chosen.exists():
        raise FileExistsError("Choose a new run directory or pass --resume")
    log("start", gpu=torch.cuda.get_device_name(), batches=len(loader), seed=SEED, start=start,
        mask_weight=MASK_WEIGHT, val_images=len(val_set), training_pairs=len(train_set),
        imagenet_sha256=digest(Path(cfg["pretrained"])), bf16=True)
    if not args.smoke:
        (output / "config.json").write_text(json.dumps(dict(
            seed=SEED, train=cfg["train_dataset"], mask_weight=MASK_WEIGHT, primary_head="hybrid",
            selection="FF-validation AUC", lr=0.0002, batch_pairs=16, max_epochs=MAX_EPOCHS,
            min_epochs=MIN_EPOCHS, patience=PATIENCE, min_delta=0.001,
            train_sha256=digest(MANIFEST / "FaceForensics++.json"),
            validation_sha256=digest(MANIFEST / "FF-validation.json"),
            train_code_sha256=digest(Path(__file__))), indent=2))
    for epoch in range(start, MAX_EPOCHS):
        if epoch >= MIN_EPOCHS and stale >= PATIENCE:
            break
        tick = time.monotonic()
        for i, batch in enumerate(loader, 1):
            batch = {k: v.cuda(non_blocking=True) for k,v in batch.items() if torch.is_tensor(v)}
            batch["image"] = batch["image"].contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model.training_losses(batch)
            if not torch.isfinite(losses["overall"]):
                raise FloatingPointError(f"Nonfinite loss at {epoch+1}/{i}")
            losses["overall"].backward()
            if i == 1:
                assert batch["mask"].shape == (32, 256, 256)
                assert batch["mask"][:16].sum() == 0 and batch["mask"][16:].sum() > 0
                for module in (model.encoder_c, model.encoder_f, model.block_sha, model.head_sha,
                               model.con_gan, model.block_spe):
                    grad = next(module.parameters()).grad
                    assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0
            opt.step()
            if i == 1 or i % 250 == 0 or i == len(loader) or args.smoke:
                log("batch", epoch=epoch + 1, batch=i, seconds=round(time.monotonic()-tick, 2),
                    peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                    **{k:float(v.detach()) for k,v in losses.items()})
            del losses, batch
            if args.smoke and i == 5:
                validate(model, validation, smoke=True)
                log("smoke_passed")
                return
            if i == len(loader) or (epoch > 0 and i == len(loader)//2):
                value = validate(model, validation)
                if value > best:
                    best = value
                    save_atomic(model.state_dict(), chosen)
                log("validation", epoch=epoch+1, batch=i, auc=value, best=best)
        if best >= reference + 0.001:
            reference, stale = best, 0
        else:
            stale += 1
        save_atomic(dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch+1,
                         best=best, reference=reference, stale=stale, rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(), python_rng=random.getstate()), latest)
        log("epoch_complete", epoch=epoch+1, stale=stale, best=best)
    receipt = dict(validation_auc=best, checkpoint_sha256=digest(chosen), primary_head="hybrid")
    (output / "trained.json").write_text(json.dumps(receipt, indent=2))
    log("training_complete", **receipt)


if __name__ == "__main__":
    main()
