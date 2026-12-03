"""Padded cooperative batch: the static-shape contract that every implementation consumes.

Slot 0 is always the ego (R = I, t = 0, valid). Slots 1..K hold up to K neighbors; absent
neighbors are zero-filled with valid = False. A = K + 1 agent slots, P keypoints per message,
F features per keypoint.

    xyz   [B, A, P, 3]   keypoint positions in the *sender's* LiDAR frame
    feat  [B, A, P, F]   keypoint features from the sender's encoder
    R     [B, A, 3, 3]   sender -> ego rotation
    t     [B, A, 3]      sender -> ego translation
    valid [B, A, P]      bool; False for padded neighbors / padded points
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import torch

from coopfuse.geometry.se3 import relative_transform


@dataclass
class Message:
    """What one vehicle broadcasts: keypoints in its own frame + its world pose."""
    xyz: torch.Tensor          # [P, 3]
    feat: torch.Tensor         # [P, F]
    T_world: torch.Tensor      # [4, 4] LiDAR pose in world


@dataclass
class CoopBatch:
    xyz: torch.Tensor
    feat: torch.Tensor
    R: torch.Tensor
    t: torch.Tensor
    valid: torch.Tensor

    def to(self, *args, **kwargs) -> "CoopBatch":
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            # never cast the bool mask to a float dtype
            if v.dtype == torch.bool:
                out[f.name] = v.to(*(a for a in args if not isinstance(a, torch.dtype)),
                                   **{k: w for k, w in kwargs.items() if k != "dtype"})
            else:
                out[f.name] = v.to(*args, **kwargs)
        return CoopBatch(**out)

    def as_tuple(self):
        return self.xyz, self.feat, self.R, self.t, self.valid

    @property
    def num_active(self) -> torch.Tensor:
        """Active neighbors per sample (excludes the ego slot): [B]."""
        return self.valid[:, 1:].any(-1).sum(-1)


def pad_messages(ego: Message, neighbors: list[Message], K: int = 3,
                 dtype: torch.dtype = torch.float32) -> CoopBatch:
    """Build a single-sample (B=1) padded batch. Neighbors beyond K are dropped by caller policy."""
    neighbors = neighbors[:K]
    P, F = ego.xyz.shape[0], ego.feat.shape[1]
    A = K + 1
    xyz = torch.zeros(1, A, P, 3, dtype=dtype)
    feat = torch.zeros(1, A, P, F, dtype=dtype)
    R = torch.eye(3, dtype=dtype).expand(1, A, 3, 3).clone()
    t = torch.zeros(1, A, 3, dtype=dtype)
    valid = torch.zeros(1, A, P, dtype=torch.bool)

    xyz[0, 0], feat[0, 0], valid[0, 0] = ego.xyz, ego.feat, True
    for k, m in enumerate(neighbors, start=1):
        Rk, tk = relative_transform(ego.T_world.double(), m.T_world.double())
        xyz[0, k], feat[0, k] = m.xyz, m.feat
        R[0, k], t[0, k] = Rk.to(dtype), tk.to(dtype)
        valid[0, k] = True
    return CoopBatch(xyz, feat, R, t, valid)


def collate(batches: list[CoopBatch]) -> CoopBatch:
    return CoopBatch(*(torch.cat(parts, 0) for parts in zip(*(b.as_tuple() for b in batches))))


def random_batch(B: int, K: int, P: int, F: int, active: int | list[int],
                 device="cpu", dtype=torch.float32, point_dropout: float = 0.0,
                 seed: int | None = 0) -> CoopBatch:
    """Synthetic batch with real rotations (random yaw + small pitch/roll) for tests/benchmarks.

    `active` = number of present neighbors (0..K), either one value or one per sample.
    `point_dropout` marks a random fraction of points inside present slots as invalid.
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    A = K + 1
    act = [active] * B if isinstance(active, int) else list(active)
    assert len(act) == B and all(0 <= a <= K for a in act)

    xyz = torch.randn(B, A, P, 3, generator=g) * 20.0
    feat = torch.randn(B, A, P, F, generator=g)
    yaw = torch.rand(B, A, generator=g) * 2 * torch.pi
    small = (torch.rand(B, A, 2, generator=g) - 0.5) * 0.1
    from coopfuse.geometry.se3 import quat_to_rotmat  # local import to keep module light

    def axis_angle(axis, ang):
        h = ang / 2
        q = torch.zeros(*ang.shape, 4)
        q[..., 0] = torch.cos(h)
        q[..., 1 + axis] = torch.sin(h)
        return quat_to_rotmat(q)

    R = axis_angle(2, yaw) @ axis_angle(1, small[..., 0]) @ axis_angle(0, small[..., 1])
    t = torch.randn(B, A, 3, generator=g) * 30.0
    R[:, 0], t[:, 0] = torch.eye(3), 0.0

    valid = torch.zeros(B, A, P, dtype=torch.bool)
    valid[:, 0] = True
    for b, a in enumerate(act):
        valid[b, 1:1 + a] = True
    if point_dropout > 0:
        drop = torch.rand(B, A, P, generator=g) < point_dropout
        drop[:, 0, 0] = False  # ego always keeps >=1 valid point -> no all-masked softmax row
        valid &= ~drop
    # padded slots carry garbage-free zeros, like a real padded buffer
    xyz = xyz * valid[..., None]
    feat = feat * valid[..., None]
    return CoopBatch(xyz.to(device, dtype), feat.to(device, dtype), R.to(device, dtype),
                     t.to(device, dtype), valid.to(device))
