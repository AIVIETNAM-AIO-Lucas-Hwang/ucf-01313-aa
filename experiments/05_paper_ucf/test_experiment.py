import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import summarize
from model import UCF, same_label
from self_blend import make_pair
from data import LANDMARKS, records


class ExperimentTests(unittest.TestCase):
    def test_model_topology(self):
        net = UCF(pretrained=True).eval()
        self.assertFalse(hasattr(net.ef,"conv3"))
        self.assertNotEqual(net.ef.conv1.weight.data_ptr(),net.ec.conv1.weight.data_ptr())
        with torch.inference_mode():
            x=torch.randn(2,3,256,256)
            f=net.ef(x)
            self.assertEqual(tuple(f.shape),(2,1024,8,8))
            c=net.common(f)
            self.assertEqual(tuple(c.shape),(2,256,8,8))
            self.assertEqual(net.hs(net.specific(f).mean((2,3))).shape,(2,5))
            torch.testing.assert_close(net(x),net.hc(c.mean((2,3))))
            self.assertEqual(net.decoder(net.ec(x),torch.cat([c,c],1)).shape,x.shape)

    def test_swap(self):
        labels=[0]*5+[1,2,3,2,5]
        indices=same_label(labels)
        self.assertEqual(sorted(indices),list(range(10)))
        self.assertEqual([labels[i] for i in indices],labels)

    def test_sbi(self):
        random.seed(1024)
        np.random.seed(1024)
        img=np.random.randint(0,256,(256,256,3),dtype=np.uint8)
        for landmarks in np.load(LANDMARKS)[::1000]:
            real,fake=make_pair(img,landmarks)
            self.assertEqual(fake.dtype, np.uint8)
            self.assertGreater(np.sum(real!=fake),0)
            self.assertTrue(np.any(np.all(real==fake,axis=2)))

    def test_protocol(self):
        train,val=records()
        self.assertEqual(sum(map(len,train.values())),114884)
        self.assertEqual(sum(map(len,val.values())),22354)
        self.assertAlmostEqual(summarize.TARGET,.908)

    def test_summary_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            y=np.array([0,0,1,1])
            logits=np.array([-2.,-1.,2.,3.])
            for name in summarize.DATASETS:
                np.savez(root/(name+".npz"),labels=y,groups=np.arange(4),pairs=np.array([0,1,0,1]),
                         manifest="demo",checkpoints=summarize.VARIANTS,paper=logits,sbi=logits,ucf=logits)
            reference = {"data": {k: {"manifest_sha256": "demo"} for k in summarize.EXTERNAL},
                         "datasets": {k: {"ucf": {"auc": 1.}} for k in summarize.EXTERNAL}}
            (root/"results.json").write_text(json.dumps(reference))
            for k in summarize.VARIANTS:
                (root/k).mkdir()
                (root/k/"trained.json").write_text(json.dumps({"validation_auc":1.,"checkpoint_sha256":k}))
            with patch.object(summarize,"RUNS",root), patch.object(summarize,"EXP3",root), \
                    patch.object(summarize,"load",lambda _,key:dict(np.load(root/(key+".npz")))), \
                    patch("compare.REPEATS",10), patch("builtins.print"):
                summarize.main()
            report=json.loads((root/"results.json").read_text())
            self.assertTrue(report["target_reached"])
            self.assertEqual(report["macro"]["sbi_change_pp"]["auc"],0)


if __name__=="__main__":
    unittest.main()
