"""Local adaptation of Shiohara & Yamasaki CVPR 2022 Sec. 3 for 256 px FF++ crops."""
import random

import cv2
import numpy as np


def make_pair(rgb, landmarks):
    hull = cv2.convexHull(landmarks[:68 if random.random()<.25 else 81])
    mask = np.zeros(rgb.shape[:2], np.float32)
    cv2.fillConvexPoly(mask, hull, 1.)
    # Apply the appearance change to a random side to avoid a consistent shortcut.
    altered = rgb.astype(np.float32) * random.uniform(.9,1.1)
    altered += np.random.uniform(-18,18,size=3).astype(np.float32)
    altered = np.clip(altered,0,255).astype(np.uint8)
    if random.random()<.5:
        side = random.choice([64,128])
        altered = cv2.resize(cv2.resize(altered, (side,side), interpolation=cv2.INTER_NEAREST), (256,256))
    else:
        amount = random.uniform(.4,1.)
        altered = cv2.addWeighted(altered,1+amount,cv2.GaussianBlur(altered,(5,5),1.2),-amount,0)
    src, tgt = (rgb,altered) if random.random()<.5 else (altered,rgb)
    matrix = cv2.getRotationMatrix2D((128,128),0,random.uniform(.95,1/.95))
    matrix[:,2] += [random.uniform(-7.68,7.68), random.uniform(-3.84,3.84)]
    src = cv2.warpAffine(src,matrix,(256,256),borderMode=cv2.BORDER_REFLECT_101)
    mask = cv2.warpAffine(mask,matrix,(256,256))
    grid = np.indices((256,256),dtype=np.float32)[::-1].transpose(1,2,0)
    offsets = cv2.resize(np.random.normal(0,2.5,(16,16,2)).astype(np.float32),
                         (256,256),interpolation=cv2.INTER_CUBIC)
    mask = cv2.remap(mask,grid+offsets,None,cv2.INTER_LINEAR)
    k1, k2 = random.choices(range(5,26,2),k=2)
    soft = cv2.GaussianBlur(mask,(k1,k1),0)
    core = (soft >= max(.5,soft.max() - 1e-5)).astype(np.float32)
    soft = cv2.GaussianBlur(core,(k2,k2),random.uniform(5,45))
    if soft.max() <= 0:
        raise ValueError("Empty landmark hull")
    alpha = (soft / soft.max() * random.choice([.25,.5,.75,1,1,1]))[...,None]
    blended = np.rint(src*alpha + tgt*(1-alpha)).astype(np.uint8)
    return tgt, blended
