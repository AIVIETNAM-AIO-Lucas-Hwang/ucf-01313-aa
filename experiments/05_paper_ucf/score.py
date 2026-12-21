"""Score fixed best checkpoints with only Ef and Hc. No tuning on test sets."""
import json
import sys
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import HERE, ROOT, MANIFEST, read_rgb
from fit import sha, inputs
from model import UCF

EXP3 = HERE.parent / "03_ucf_wildcat"
sys.path.insert(0, str(EXP3))
from extract import Crops
from evaluate import EXTERNAL, VAL

RUNS = HERE / "runs"
VARIANTS = ("paper", "sbi")
DATASETS = (VAL, "FaceForensics++", *EXTERNAL, "UADFV", "DFDCP")


def selected(variant):
    folder = RUNS / variant
    info = json.loads((folder/"trained.json").read_text())
    path = folder / "best.pth"
    if info["variant"] != variant or info["checkpoint_sha256"] != sha(path):
        raise ValueError(f"Missing or mismatched weights for {variant}")
    model = UCF(sbi=variant=="sbi", pretrained=False)
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return model.eval().cuda().to(memory_format=torch.channels_last), info["checkpoint_sha256"]


def extra(name):
    features = []
    y, groups, videos = [], [], {}
    ids = {}
    pairs = []
    with ZipFile(ROOT / (name+".zip")) as z:
        if name=="DFDCP":
            metadata = json.loads(z.read("dataset.json"))
            split = {(path.split("/")[0],path.rsplit("/",1)[-1][:-4]):int(v["label"]=="fake")
                     for path,v in metadata.items() if v["set"]=="test"}
            assert len(split)==777
            files = [e.filename for e in sorted(z.infolist(), key=lambda x:x.header_offset)]
        else:
            files = sorted(z.namelist())
        for path in files:
            if "/frames/" not in path or not path.endswith(".png"):
                continue
            parts=path.split("/")
            key=(parts[-4],parts[-2])
            if name=="DFDCP":
                if key not in split:
                    continue
                label=split[key]
            else:
                label={"real":0,"fake":1}[key[0]]
                pair = key[1].split("_")[0]
                pairs.append(ids.setdefault(pair,len(ids)))
            features.append(read_rgb(z,path))
            y.append(label)
            groups.append(videos.setdefault(key,len(videos)))
    assert len(y)==(17222 if name=="DFDCP" else 3099)
    if name=="UADFV":
        assert len(ids)==49 and len(videos)==98
    return features, y, groups, pairs


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    models, hashes = zip(*(selected(k) for k in VARIANTS))
    for name in DATASETS:
        path = RUNS / (name+".npz")
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["checkpoints"],hashes)
            print("already evaluated",name,flush=True)
            continue
        if name in ("DFDCP","UADFV"):
            dataset, labels, groups, pairs = extra(name)
            loader = DataLoader(dataset,batch_size=96,pin_memory=True)
            manifest = ""
        else:
            dataset = Crops(name, ROOT / "rgb")
            labels, groups, pairs = dataset.labels, dataset.groups, []
            manifest=dataset.sha
            if name in EXTERNAL or name==VAL:
                expected = json.loads((EXP3/"results.json").read_text())["data"][name]
                if manifest != expected["manifest_sha256"]:
                    raise ValueError(f"Different image manifest for {name}")
                if (EXP3/"runs"/(name+".npz")).exists():
                    with np.load(EXP3/"runs"/(name+".npz")) as old:
                        np.testing.assert_array_equal(labels,old["labels"])
                        np.testing.assert_array_equal(groups,old["groups"])
            loader=DataLoader(dataset,batch_size=96,num_workers=8,pin_memory=True)
        rows=[]
        for i,images in enumerate(loader,1):
            rgb = inputs(images)
            logits = torch.stack([m(rgb) for m in models])
            rows.append((logits[:,:,1]-logits[:,:,0]).cpu().numpy())
            if i==1 or i%200==0 or i==len(loader):
                print(name,i,len(loader),flush=True)
        values=np.concatenate(rows,axis=1)
        if not np.isfinite(values).all() or values.shape!=(2,len(labels)):
            raise ValueError(name)
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,labels=labels,groups=groups,pairs=pairs,manifest=manifest,
                            checkpoints=hashes,**dict(zip(VARIANTS,values)))
        tmp.replace(path)
        del dataset, loader


if __name__ == "__main__":
    main()
