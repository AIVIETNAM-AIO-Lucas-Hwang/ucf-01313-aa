"""Spatial pooling for UCF's common head and a matched-pair ranking loss."""

from torch import Tensor, nn
from torch.nn import functional as F


class CommonSpatialPool(nn.Module):
    """Mix global average pooling with learned spatial weights."""

    def __init__(self, channels: int, hidden_channels: int = 32) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False)
        self.score = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=False)
        nn.init.zeros_(self.score.weight)

    def forward(self, feature_map: Tensor) -> Tensor:
        flattened = feature_map.flatten(start_dim=2)
        spatial_scores = self.score(F.gelu(self.reduce(feature_map))).flatten(start_dim=2)
        spatial_weights = spatial_scores.softmax(dim=-1)
        weighted = (flattened * spatial_weights).sum(dim=-1, keepdim=True)
        uniform = flattened.mean(dim=-1, keepdim=True)
        return ((uniform + weighted) * 0.5).unsqueeze(-1)


def within_video_ranking_loss(
    real_logits: Tensor,
    fake_logits: Tensor,
    matched_pairs: Tensor,
) -> Tensor:
    """Rank aligned [real, fake] class logits for each eligible pair."""
    real_score = real_logits[:, 1] - real_logits[:, 0]
    fake_score = fake_logits[:, 1] - fake_logits[:, 0]
    matched = matched_pairs.to(device=real_score.device).bool()
    difference = (real_score - fake_score).masked_fill(~matched, 0)
    losses = F.softplus(difference)
    return (losses * matched).sum() / matched.sum().clamp_min(1)
