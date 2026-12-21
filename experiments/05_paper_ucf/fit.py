"""Train one variant, select exclusively on FF++ c23 validation."""
import argparse
import hashlib
import json
import random
import time

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from data import HERE, Train, Validation, records, MANIFEST
from model import UCF, WEIGHTS

SEED = 1024


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(event, **kwargs):
    print(json.dumps(dict(time=time.strftime("%F %T"),event=event,**kwargs), allow_nan=False), flush=True)


def save(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def inputs(batch):
    return batch.cuda(non_blocking=True).permute(0,3,1,2).float().div_(255).sub_(.5).div_(.5)


@torch.inference_mode()
def validate(model, loader, smoke):
    model.eval()
    targets, scores = [], []
    for x, y in loader:
        logits = model(inputs(x))
        assert logits.shape == (len(x),2) and torch.isfinite(logits).all()
        targets.append(y.numpy())
        scores.append((logits[:,1]-logits[:,0]).cpu().numpy())
        if smoke:
            model.train()
            return
    model.train()
    return float(roc_auc_score(np.concatenate(targets), np.concatenate(scores)))


def fit(variant, smoke):
    out = HERE / "runs" / ("smoke" if smoke else variant)
    out.mkdir(parents=True, exist_ok=True)
    best_file, latest = out / "best.pth", out / "latest.pt"
    sbi = variant == "sbi"
    cfg = dict(variant=variant, seed=SEED, sbi_probability=.5 if sbi else 0.,
               lr=.0002, weight_decay=.0005, batch_pairs=16, patience=3, min_delta=.001,
               min_epochs=6, max_epochs=15, selection="FF-validation frame ROC AUC",
               imagenet_sha256=sha(WEIGHTS),
               hashes={k:sha(HERE / k) for k in ["fit.py","model.py","data.py","self_blend.py"]},
               manifests={k:sha(MANIFEST / k) for k in ["FaceForensics++.json","FF-validation.json"]})
    if not smoke:
        config_file = out / "config.json"
        if config_file.exists() and json.loads(config_file.read_text()) != cfg:
            raise ValueError("Training configuration changed; preserve the existing run")
        config_file.write_text(json.dumps(cfg,indent=2)+"\n")
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    train, val = records()
    data = Train(train,sbi)
    validation = DataLoader(Validation(val), batch_size=96, num_workers=1 if smoke else 4,
                            persistent_workers=True, pin_memory=True)
    loader = DataLoader(data,batch_size=16,shuffle=True,num_workers=2 if smoke else 8,
                        pin_memory=True,persistent_workers=True)
    model = UCF(sbi=sbi).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"],fused=True)
    best, reference, stale, start, best_at = -1.,-1.,0,0,None
    if latest.exists() and not smoke:
        state = torch.load(latest,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start, best, reference, stale, best_at = [state[k] for k in ("epoch","best","reference","stale","best_at")]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        del state
    log("start", gpu=torch.cuda.get_device_name(), batches=len(loader), start=start,
        train_pairs=len(data),validation=len(validation.dataset),params=sum(p.numel() for p in model.parameters()),**cfg)
    if not smoke and (out / "trained.json").is_file():
        assert sha(best_file)==json.loads((out / "trained.json").read_text())["checkpoint_sha256"]
        return
    finished = start
    for epoch in range(start+1,cfg["max_epochs"]+1):
        if finished >= cfg["min_epochs"] and stale >= cfg["patience"]:
            break
        tick = time.monotonic()
        num_sbi = 0
        for i,(real,fake,methods) in enumerate(loader,1):
            methods = methods.tolist()
            num_sbi += methods.count(5)
            x = inputs(torch.cat([real,fake]))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = model.losses(x,methods)
            if not torch.isfinite(loss["overall"]):
                raise ValueError(f"Nonfinite loss at {epoch}/{i}")
            loss["overall"].backward()
            if i == 1:
                for name in ("ec","ef","common","specific","hc","hs","decoder"):
                    grad = next(getattr(model,name).parameters()).grad
                    if grad is None or not torch.isfinite(grad).all() or grad.abs().max()==0:
                        raise ValueError(f"Missing or invalid gradient in {name}")
            opt.step()
            if i==1 or i%250==0 or i==len(loader) or smoke:
                log("batch",epoch=epoch,batch=i,seconds=round(time.monotonic()-tick,2),
                    sbi_pairs=num_sbi,peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                    **{k:float(v.detach()) for k,v in loss.items()})
            del loss,x
            if smoke and i==5:
                validate(model,validation,True)
                assert (num_sbi>0)==sbi
                log("smoke_passed",variant=variant)
                return
            if i==len(loader) or (epoch>1 and i==len(loader)//2):
                auc=validate(model,validation,False)
                if auc>best:
                    best, best_at = auc,(epoch,i)
                    save(model.state_dict(), best_file)
                log("validation",epoch=epoch,batch=i,auc=auc,best=best,best_at=best_at)
        if best>=reference+cfg["min_delta"]:
            reference, stale = best,0
        else:
            stale += 1
        finished = epoch
        save(dict(model=model.state_dict(),optimizer=opt.state_dict(),best=best,best_at=best_at,
                  stale=stale,reference=reference,epoch=epoch,rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state(),python_rng=random.getstate()),latest)
        log("epoch_complete",epoch=epoch,best=best,stale=stale,sbi_pairs=num_sbi)
    receipt = dict(variant=variant,epochs=finished,best_at=best_at,validation_auc=best,
                   checkpoint_sha256=sha(best_file))
    (out/"trained.json").write_text(json.dumps(receipt,indent=2)+"\n")
    log("training_complete",**receipt)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",choices=("paper","sbi"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    fit(args.variant,args.smoke)
