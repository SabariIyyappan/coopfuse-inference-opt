"""Point Transformer (Zhao et al., ICCV'21) building blocks in pure PyTorch.

No custom CUDA extensions (pointops / MinkowskiEngine): kNN = cdist + topk, FPS = iterative
argmax. FPS indices depend only on xyz, so the dataset precomputes them once (see data/v2xsim.py)
and the encoder accepts them; on-the-fly FPS is only a fallback.
"""
from __future__ import annotations

import torch
from torch import nn


def knn(query: torch.Tensor, key: torch.Tensor, k: int, key_valid: torch.Tensor | None = None):
    """query [B,M,3], key [B,N,3], key_valid [B,N] -> idx [B,M,k], nbr_valid [B,M,k]."""
    d = torch.cdist(query.float(), key.float())
    if key_valid is not None:
        d = d.masked_fill(~key_valid[:, None, :], float("inf"))
    k = min(k, key.shape[1])
    dist, idx = d.topk(k, dim=-1, largest=False)
    return idx, torch.isfinite(dist)


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x [B,N,C], idx [B,M,k] -> [B,M,k,C]."""
    B, M, k = idx.shape
    flat = idx.reshape(B, M * k, 1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, 1, flat).reshape(B, M, k, x.shape[-1])


@torch.no_grad()
def farthest_point_sample(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """xyz [B,N,3] -> idx [B,n] (deterministic: starts from point 0)."""
    B, N, _ = xyz.shape
    idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    ar = torch.arange(B, device=xyz.device)
    for i in range(n):
        idx[:, i] = far
        c = xyz[ar, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def mlp(*dims: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class PointTransformerLayer(nn.Module):
    """Vector self/cross attention over kNN with learned relative-position encoding.

        y_i = sum_j softmax_j( gamma(phi(x_i) - psi(x_j) + delta_ij) ) * (alpha(x_j) + delta_ij)
        delta_ij = theta(p_i - p_j)
    The softmax is per channel ("vector attention"), over the k neighbors only.
    """

    def __init__(self, dim: int, kv_dim: int | None = None):
        super().__init__()
        kv_dim = kv_dim or dim
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(kv_dim, dim)
        self.v = nn.Linear(kv_dim, dim)
        self.pos = mlp(3, dim, dim)
        self.attn = mlp(dim, dim, dim)

    def forward(self, xyz_q, feat_q, xyz_kv, feat_kv, idx, nbr_valid=None):
        q = self.q(feat_q).unsqueeze(2)                       # [B,M,1,d]
        k = gather(self.k(feat_kv), idx)                      # [B,M,k,d]
        v = gather(self.v(feat_kv), idx)
        delta = self.pos(xyz_q.unsqueeze(2) - gather(xyz_kv, idx))
        w = self.attn(q - k + delta)
        if nbr_valid is not None:
            w = w.masked_fill(~nbr_valid.unsqueeze(-1), float("-inf"))
        w = torch.softmax(w, dim=2)
        return (w * (v + delta)).sum(2)


class PointTransformerBlock(nn.Module):
    """Residual block: Linear -> PT self-attention on kNN -> Linear, with LayerNorm."""

    def __init__(self, dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.fc_in = nn.Linear(dim, dim)
        self.layer = PointTransformerLayer(dim)
        self.fc_out = nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, xyz, feat, idx=None):
        if idx is None:
            idx, _ = knn(xyz, xyz, self.k)
        h = torch.relu(self.norm1(self.fc_in(feat)))
        h = self.layer(xyz, h, xyz, h, idx)
        return torch.relu(feat + self.norm2(self.fc_out(h)))


class TransitionDown(nn.Module):
    """FPS to n points, then kNN grouping + shared MLP + max-pool (PT 'transition down')."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.mlp = nn.Sequential(nn.Linear(in_dim + 3, out_dim), nn.LayerNorm(out_dim),
                                 nn.ReLU(inplace=True))

    def forward(self, xyz, feat, n: int, fps_idx: torch.Tensor | None = None):
        if fps_idx is None:
            fps_idx = farthest_point_sample(xyz, n)
        new_xyz = gather(xyz, fps_idx.unsqueeze(-1)).squeeze(2)        # [B,n,3]
        idx, _ = knn(new_xyz, xyz, self.k)
        grouped = torch.cat([gather(xyz, idx) - new_xyz.unsqueeze(2), gather(feat, idx)], -1)
        return new_xyz, self.mlp(grouped).max(dim=2).values
