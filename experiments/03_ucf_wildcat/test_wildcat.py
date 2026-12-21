"""CPU checks for the head, evaluation and paired video resampling."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

from ensemble import combine
from evaluate import HEADS, measure, paired_bootstrap, validation_thresholds
from uncertainty import rank_plan, weighted_auc
from wildcat import UCFWildcat, spatial_pool


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(3, 4), nn.LeakyReLU(), nn.Linear(4, 2))

    def forward(self, x):
        pooled = x.mean((2, 3))
        return self.mlp(pooled), pooled


class WildcatTests(unittest.TestCase):
    def test_extremes_and_gradient(self):
        x = torch.tensor([[2., -5., 1., 8.]], requires_grad=True)
        pooled = spatial_pool(x)
        torch.testing.assert_close(pooled, torch.tensor([5.4]))
        pooled.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[0., .2, 0., .8]]))
        torch.testing.assert_close(spatial_pool(x, fraction=1), x.mean(-1))

    def test_heads_share_weights_and_preserve_constant_maps(self):
        original = SimpleNamespace(head_sha=Head(), block_sha=nn.Identity(),
                                   encoder_f=SimpleNamespace(features=nn.Identity()))
        model = UCFWildcat(original).eval()
        features = torch.randn(2, 3, 1, 1).expand(-1, -1, 8, 8)
        outputs = model(features)
        ref, _ = original.head_sha(features)
        for name in HEADS:
            torch.testing.assert_close(outputs[name].sigmoid(), ref.softmax(1)[:, 1])
        self.assertIs(original.head_sha, model.head_sha)

    def test_metric_units_and_video_resampling(self):
        labels = np.array([0, 0, 0, 1, 1])
        groups = np.array([0, 0, 1, 2, 2])
        x = np.array([-1., 0., 1., 2., 3.])
        data = dict(labels=labels, groups=groups, **{h: x for h in HEADS})
        t = validation_thresholds(data)
        result = measure(labels, groups, x, t['ucf'])
        self.assertEqual(result["acc"], .8)
        self.assertAlmostEqual(result["balanced_acc"], 5/6)
        self.assertEqual(result["auc"], 1.)
        self.assertEqual(result["val_threshold_acc"], 1.)
        self.assertEqual(result["video_auc"], 1.)
        np.testing.assert_array_equal(paired_bootstrap(data, 100, np.random.default_rng(0)), 0)

    def test_mixed_video_labels_rejected(self):
        with self.assertRaises(ValueError):
            measure(np.array([0, 1]), np.array([0, 0]), np.array([-1., 1.]), 0.)

    def test_bootstrap_auc_handles_ties_and_repeated_videos(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        g = np.array([0, 0, 1, 2, 3, 3])
        score = np.array([-2., 1., 0., -1., 1., 2.])
        weights = np.array([2, 0, 1, 3])
        ref = roc_auc_score(y, score, sample_weight=weights[g])
        self.assertAlmostEqual(weighted_auc(rank_plan(y, g, score), weights), ref)

    def test_ensemble_checks_order(self):
        a = dict(labels=np.array([1, 0]), groups=np.arange(2), manifest="a",
                 checkpoint="one", **{h: np.array([1., -1.]) for h in HEADS})
        b = dict(a, checkpoint="two", ucf=np.array([3., -3.]))
        np.testing.assert_array_equal(combine(a, b)["ucf"], [2., -2.])
        with self.assertRaises(AssertionError):
            combine(a, dict(b, manifest="reordered"))


if __name__ == "__main__":
    unittest.main()
