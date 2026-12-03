"""BEV vehicle-occupancy head.

Scatters two point sets into an ego-centred grid (default 128x128 @ 0.8 m = +-51.2 m):
  * fused ego dense features at the ego's 512 points
  * value features of every valid message keypoint (ego + neighbors) at their ego-frame xyz —
    this is how evidence about vehicles the ego cannot see reaches the right BEV cell.
Then a dilated conv stack densifies the sparse grid and predicts one occupancy logit per cell.
"""
from __future__ import annotations

import torch
from torch import nn


def scatter_mean_bev(xyz, feat, valid, grid: int, res: float):
    """xyz [B,N,3], feat [B,N,C], valid [B,N] -> [B,C,grid,grid] (x forward = rows, y left = cols)."""
    B, N, C = feat.shape
    half = grid * res / 2
    ix = ((xyz[..., 0] + half) / res).floor().long()
    iy = ((xyz[..., 1] + half) / res).floor().long()
    ok = valid & (ix >= 0) & (ix < grid) & (iy >= 0) & (iy < grid)
    cell = (ix * grid + iy).clamp(0, grid * grid - 1)
    cell = cell + torch.arange(B, device=xyz.device)[:, None] * grid * grid
    w = ok.to(feat.dtype)
    sums = feat.new_zeros(B * grid * grid, C).index_add_(0, cell.reshape(-1),
                                                         (feat * w[..., None]).reshape(-1, C))
    cnt = feat.new_zeros(B * grid * grid).index_add_(0, cell.reshape(-1), w.reshape(-1))
    bev = sums / cnt.clamp(min=1)[:, None]
    return bev.view(B, grid, grid, C).permute(0, 3, 1, 2).contiguous()


class BEVHead(nn.Module):
    def __init__(self, d: int = 128, grid: int = 128, res: float = 0.8, width: int = 64):
        super().__init__()
        self.grid, self.res = grid, res
        layers, c = [], 2 * d + 2           # + 2 occupancy-count channels (ego pts, keypoints)
        for dil in (1, 2, 4, 8, 1):
            layers += [nn.Conv2d(c, width, 3, padding=dil, dilation=dil, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            c = width
        layers.append(nn.Conv2d(width, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, ego_xyz, ego_h, kp_xyz, kp_v, kp_valid):
        B, M, _ = ego_xyz.shape
        ones_e = ego_h.new_ones(B, M, 1)
        ones_k = kp_v.new_ones(*kp_v.shape[:2], 1)
        ego_valid = torch.ones(B, M, dtype=torch.bool, device=ego_xyz.device)
        g, r = self.grid, self.res
        x = torch.cat([
            scatter_mean_bev(ego_xyz, torch.cat([ego_h, ones_e], -1), ego_valid, g, r),
            scatter_mean_bev(kp_xyz, torch.cat([kp_v, ones_k], -1), kp_valid, g, r),
        ], dim=1)
        return self.net(x).squeeze(1)       # [B, grid, grid] logits
