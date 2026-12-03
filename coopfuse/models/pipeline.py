"""End-to-end cooperative perception model.

Two entry points:
  forward(...)      training / offline eval: encode every agent's LiDAR, build messages, fuse.
  forward_ego(...)  deployed ego-side inference: messages already received (the encoder ran on
                    the neighbor vehicles). This is the path that is compiled, exported,
                    rewritten and benchmarked.
"""
from __future__ import annotations

import torch
from torch import nn

from coopfuse.bench.nvtx import nvtx
from coopfuse.models.aggregator import CoopAggregator
from coopfuse.models.bev_head import BEVHead
from coopfuse.models.encoder import PointEncoder


class CoopPerception(nn.Module):
    def __init__(self, in_ch: int = 4, d: int = 128, heads: int = 4, grid: int = 128,
                 res: float = 0.8, k: int = 16, cooperative: bool = True):
        super().__init__()
        self.cooperative = cooperative
        self.encoder = PointEncoder(in_ch, dims=(32, 64, d), k=k)
        self.aggregator = CoopAggregator(ego_dim=64, msg_dim=d, d=d, heads=heads, k_local=k)
        self.head = BEVHead(d, grid, res)
        # inference implementation switches (do not change the math)
        self.pack_impl, self.attn_impl = "eager", "sdpa"

    def forward_ego(self, ego_xyz, ego_feat, xyz, feat, R, t, valid):
        if not self.cooperative:  # ego-only ablation: neighbors masked out
            valid = valid.clone()
            valid[:, 1:] = False
        h, kp_xyz, kp_v, kp_valid = self.aggregator(
            ego_xyz, ego_feat, xyz, feat, R, t, valid, self.pack_impl, self.attn_impl)
        with nvtx("bev_head"):
            return self.head(ego_xyz, h, kp_xyz, kp_v, kp_valid)

    def forward(self, points, R, t, agent_valid, fps1=None, fps2=None):
        """points [B,A,N,C] each in its own LiDAR frame; R/t [B,A,...] sender->ego;
        agent_valid [B,A] (slot 0 = ego, always True); fps1 [B,A,512], fps2 [B,A,128] optional."""
        B, A, N, C = points.shape
        flat = lambda x: None if x is None else x.reshape(B * A, *x.shape[2:])  # noqa: E731
        enc = self.encoder(flat(points), flat(fps1), flat(fps2))
        P = enc["msg_xyz"].shape[1]
        msg_xyz = enc["msg_xyz"].view(B, A, P, 3)
        msg_feat = enc["msg_feat"].view(B, A, P, -1)
        valid = agent_valid[:, :, None].expand(B, A, P).contiguous()
        ego_xyz = enc["dense_xyz"].view(B, A, -1, 3)[:, 0]
        ego_feat = enc["dense_feat"].view(B, A, *enc["dense_feat"].shape[1:])[:, 0]
        return self.forward_ego(ego_xyz, ego_feat, msg_xyz, msg_feat, R, t, valid)

    @torch.no_grad()
    def make_messages(self, points, fps1=None, fps2=None):
        """Run the (neighbor-side) encoder; returns ego dense stage + per-agent messages."""
        B, A = points.shape[:2]
        flat = lambda x: None if x is None else x.reshape(B * A, *x.shape[2:])  # noqa: E731
        enc = self.encoder(flat(points), flat(fps1), flat(fps2))
        P = enc["msg_xyz"].shape[1]
        return (enc["dense_xyz"].view(B, A, -1, 3)[:, 0],
                enc["dense_feat"].view(B, A, *enc["dense_feat"].shape[1:])[:, 0],
                enc["msg_xyz"].view(B, A, P, 3), enc["msg_feat"].view(B, A, P, -1))
