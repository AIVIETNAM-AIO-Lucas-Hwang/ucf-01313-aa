"""Spatial pooling from Durand et al., CVPR 2017, Eq. 3, adapted to UCF."""
from torch import nn


def spatial_pool(margins, fraction=0.25, alpha=0.25):
    """Pool the strongest positive and negative evidence on a binary logit map."""
    if not 0 < fraction <= 1 or alpha < 0:
        raise ValueError("Expected 0 < fraction <= 1 and alpha >= 0")
    k = max(1, round(margins.size(-1) * fraction))
    high = margins.topk(k).values.mean(-1)
    low = margins.topk(k, largest=False).values.mean(-1)
    # Normalize to match the global logit scale when every region agrees.
    return (high + alpha * low) / (1 + alpha)


class UCFWildcat(nn.Module):
    """Reuse the trained binary head both globally and at every spatial location."""

    def __init__(self, detector):
        super().__init__()
        self.encoder_f = detector.encoder_f
        self.block_sha = detector.block_sha
        self.head_sha = detector.head_sha

    def forward(self, images):
        features = self.block_sha(self.encoder_f.features(images))
        global_logits, _ = self.head_sha(features)
        global_margin = global_logits[:, 1] - global_logits[:, 0]
        local = self.head_sha.mlp(features.flatten(2).transpose(1, 2))
        margins = local[..., 1] - local[..., 0]
        pooled = spatial_pool(margins)
        return {
            "ucf": global_margin,
            "local_mean": margins.mean(-1),
            "wildcat": pooled,
            "hybrid": 0.5 * (global_margin + pooled),
        }
