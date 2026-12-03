"""Per-vehicle point encoder, COOPERNAUT-style: 3 PT blocks + 2 transition-downs (rate 1,4,4).

    2048 pts --PT(32)--> TD(4x) --> 512 pts x 64 --PT(64)--> TD(4x) --> 128 pts x 128 --PT(128)
                                         ^ ego keeps this dense stage            ^ the V2V message
"""
from __future__ import annotations

from torch import nn

from coopfuse.models.point_transformer import PointTransformerBlock, TransitionDown


class PointEncoder(nn.Module):
    def __init__(self, in_ch: int = 4, dims=(32, 64, 128), n_points=(512, 128), k: int = 16):
        super().__init__()
        self.n_points = n_points
        self.embed = nn.Sequential(nn.Linear(in_ch, dims[0]), nn.LayerNorm(dims[0]), nn.ReLU(True))
        self.pt0 = PointTransformerBlock(dims[0], k)
        self.td1 = TransitionDown(dims[0], dims[1], k)
        self.pt1 = PointTransformerBlock(dims[1], k)
        self.td2 = TransitionDown(dims[1], dims[2], k)
        self.pt2 = PointTransformerBlock(dims[2], k)
        self.dense_dim, self.msg_dim = dims[1], dims[2]

    def forward(self, pts, fps1=None, fps2=None):
        """pts [B,N,C] (xyz first) -> dict(dense_xyz, dense_feat, msg_xyz, msg_feat)."""
        xyz = pts[..., :3]
        f = self.pt0(xyz, self.embed(pts))
        xyz1, f1 = self.td1(xyz, f, self.n_points[0], fps1)
        f1 = self.pt1(xyz1, f1)
        xyz2, f2 = self.td2(xyz1, f1, self.n_points[1], fps2)
        f2 = self.pt2(xyz2, f2)
        return {"dense_xyz": xyz1, "dense_feat": f1, "msg_xyz": xyz2, "msg_feat": f2}
