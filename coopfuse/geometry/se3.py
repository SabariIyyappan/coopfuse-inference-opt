"""SE(3) utilities for cooperative perception.

Convention (used everywhere in this repo):
    T_a_b : 4x4 homogeneous transform that maps points expressed in frame b into frame a,
            i.e. p_a = R_a_b @ p_b + t_a_b.
A vehicle's LiDAR pose in the world is T_world_lidar. For a neighbor n and the ego e:
    T_ego_n = inv(T_world_ego) @ T_world_n
    => R = R_we^T R_wn ,  t = R_we^T (t_wn - t_we)
"""
from __future__ import annotations

import torch


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Quaternion (w, x, y, z) [..., 4] -> rotation matrix [..., 3, 3]. nuScenes ordering."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def yaw_to_rotmat(yaw: float | torch.Tensor) -> torch.Tensor:
    """Rotation about +z by `yaw` radians."""
    yaw = torch.as_tensor(yaw, dtype=torch.float64)
    c, s = torch.cos(yaw), torch.sin(yaw)
    z, o = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(*yaw.shape, 3, 3)


def make_pose(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Build 4x4 homogeneous transform(s) from R [...,3,3] and t [...,3]."""
    T = torch.zeros(*R.shape[:-2], 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def invert_pose(T: torch.Tensor) -> torch.Tensor:
    """Closed-form inverse of a rigid transform (no general matrix inverse)."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    Rt = R.transpose(-1, -2)
    return make_pose(Rt, -(Rt @ t.unsqueeze(-1)).squeeze(-1))


def relative_transform(T_world_ego: torch.Tensor, T_world_n: torch.Tensor):
    """Return (R, t) of T_ego_n so that p_ego = R @ p_n + t."""
    T = invert_pose(T_world_ego) @ T_world_n
    return T[..., :3, :3], T[..., :3, 3]


def apply_transform(xyz: torch.Tensor, R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Reference: xyz [..., P, 3], R [..., 3, 3], t [..., 3] -> R @ p + t for every point."""
    return xyz @ R.transpose(-1, -2) + t.unsqueeze(-2)


__all__ = [
    "quat_to_rotmat", "yaw_to_rotmat", "make_pose", "invert_pose",
    "relative_transform", "apply_transform",
]
