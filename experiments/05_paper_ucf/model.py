"""UCF reconstruction from ICCV 2023 Figures 3–4 and supplement Figures 1–2."""
import copy
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

TRAIN = Path(__file__).resolve().parents[1] / "01_reproduce_ucf/DeepfakeBench/training"
sys.path[:0] = [str(TRAIN), str(TRAIN / "networks")]
from xception import Xception

WEIGHTS = TRAIN / "pretrained/xception-b5690688.pth"


class Encoder(Xception):
    def __init__(self, pretrained):
        super().__init__(dict(num_classes=2, inc=3, dropout=False, mode="ucf"))
        for name in ("conv3", "bn3", "conv4", "bn4", "last_linear", "adjust_channel"):
            delattr(self, name)
        if pretrained:
            state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
            expected = self.state_dict()
            subset = {k: v.reshape_as(expected[k]) for k,v in state.items() if k in expected}
            self.load_state_dict(subset, strict=True)

    def forward(self, x):
        return self.fea_part4(self.fea_part3(self.fea_part2(self.fea_part1(x))))


def fingerprint():
    layers = []
    for n in (1024, 512, 512):
        layers.extend([nn.Conv2d(n, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU()])
    return nn.Sequential(*layers, nn.Conv2d(512, 256, 1), nn.ReLU())


def head(classes):
    # The diagram explicitly shows a final ReLU. Start inside its active region.
    layers = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, classes), nn.ReLU())
    nn.init.constant_(layers[2].bias, 2.)
    return layers


class ConditionedBlock(nn.Module):
    def __init__(self, channels, output):
        super().__init__()
        self.affine = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, channels * 2))
        self.conv = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                  nn.Conv2d(channels, output, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(output, output, 3, padding=1), nn.ReLU())

    def forward(self, content, style):
        scale, bias = self.affine(style).float().chunk(2, dim=1)
        whitened = F.instance_norm(content.float(), eps=1e-5)
        return self.conv(whitened * F.softplus(scale)[:, :, None, None] + bias[:, :, None, None])


class Decoder(nn.Module):
    """Two AdaIN stages. The paper omits the intermediate widths and upsampling details."""
    def __init__(self):
        super().__init__()
        self.first = ConditionedBlock(1024, 256)
        self.style = nn.Sequential(nn.Conv2d(512,512,3,padding=1), nn.ReLU())
        self.second = ConditionedBlock(256, 128)
        self.rgb = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(128,64,3,padding=1), nn.ReLU(), nn.Conv2d(64,3,1),
                                 nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False), nn.Tanh())

    def forward(self, content, fp):
        x = self.first(content, fp.mean((2,3)))
        return self.rgb(self.second(x, self.style(fp).mean((2,3))))


def same_label(labels):
    groups = {}
    for i,label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    indices = list(range(len(labels)))
    for group in groups.values():
        shuffled = random.sample(group, len(group))
        for i,j in zip(group,shuffled):
            indices[i] = j
    return indices


def contrast(pooled, positives, negatives):
    # Two terms as in DeepfakeBench, one with each binary class as anchors.
    return 2 * F.triplet_margin_loss(pooled.float(), pooled[positives].float(),
                                     pooled[negatives].float(), margin=3.)


class UCF(nn.Module):
    def __init__(self, sbi=False, pretrained=True):
        super().__init__()
        self.ef = Encoder(pretrained)
        self.ec = copy.deepcopy(self.ef)
        self.common = fingerprint()
        self.specific = fingerprint()
        self.hc = head(2)
        self.hs = head(6 if sbi else 5)
        self.decoder = Decoder()

    def forward(self, images):
        return self.hc(self.common(self.ef(images)).mean((2,3)))

    def losses(self, images, methods):
        n = len(methods)
        labels = [0]*n + [1]*n
        classes = [0]*n + methods
        common_idx, specific_idx = same_label(labels), same_label(classes)
        neg = random.sample(range(n,2*n), n) + random.sample(range(n), n)
        fp = self.ef(images)
        content = self.ec(images)
        c, s = self.common(fp), self.specific(fp)
        pc, ps = c.mean((2,3)), s.mean((2,3))
        ce = F.cross_entropy(self.hc(pc), torch.tensor(labels, device=images.device))
        spe = F.cross_entropy(self.hs(ps), torch.tensor(classes, device=images.device))
        con = contrast(pc, common_idx, neg) + contrast(ps, specific_idx, neg)
        if random.random() < .7:
            c, s = c[common_idx], s[specific_idx]
        condition = torch.cat((s,c), dim=1)
        # Decode self and opposite-class fingerprints, keep each content target fixed.
        self_img, cross_img = self.decoder(torch.cat([content,content]),
            torch.cat([condition,condition.roll(n, dims=0)])).chunk(2)
        rec = 2 * (F.l1_loss(self_img,images) + F.l1_loss(cross_img,images))
        return dict(overall=ce + .1*spe + .3*rec + .05*con,
                    common=ce, specific=spe, reconstruction=rec, contrastive=con)
