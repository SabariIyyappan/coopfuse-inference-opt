"""Reference / vanilla implementations of the ego-side transform + pack (+ KV projection).

These are the baselines every optimization is measured against. They are written the way a
PyTorch user naturally would, with standard ops, and are deliberately NOT hand-fused.

    packed[b, a, p] = valid[b, a, p] * concat(R[b, a] @ xyz[b, a, p] + t[b, a], feat[b, a, p])
    kv              = packed @ W.T + bias            (aggregator's K/V input projection)
"""
from __future__ import annotations

import torch

from coopfuse.data.batch import CoopBatch, Message
from coopfuse.geometry.se3 import relative_transform


def transform_pack_eager(xyz, feat, R, t, valid):
    """Vanilla padded implementation: 4 ops -> 4 kernels, 3 intermediates in eager mode."""
    p_ego = torch.matmul(xyz, R.transpose(-1, -2))        # kernel 1 (+ intermediate)
    p_ego = p_ego + t.unsqueeze(-2)                       # kernel 2 (+ intermediate)
    packed = torch.cat([p_ego, feat], dim=-1)             # kernel 3 (+ intermediate)
    return packed * valid.unsqueeze(-1).to(packed.dtype)  # kernel 4 (+ cast kernel)


def transform_pack_kv_eager(xyz, feat, R, t, valid, weight, bias):
    """Vanilla: pack, then nn.Linear-style projection. `packed` round-trips through HBM.

    Returns (kv, xyz_ego) where xyz_ego = packed[..., :3] (ego-frame positions, masked).
    """
    packed = transform_pack_eager(xyz, feat, R, t, valid)
    return torch.nn.functional.linear(packed, weight, bias), packed[..., :3]


def transform_pack_naive(ego: Message, neighbors: list[Message]) -> torch.Tensor:
    """Variable-K baseline: python loop over whichever neighbors actually arrived.

    Output shape depends on len(neighbors): [(1 + n) * P, 3 + F]. This is what code looks like
    before anyone thinks about static shapes; under torch.compile every distinct n is a new
    graph (guard on list length / tensor shape).
    """
    chunks = [torch.cat([ego.xyz, ego.feat], dim=-1)]
    for m in neighbors:
        R, t = relative_transform(ego.T_world, m.T_world)
        R, t = R.to(m.xyz.dtype), t.to(m.xyz.dtype)
        chunks.append(torch.cat([m.xyz @ R.T + t, m.feat], dim=-1))
    return torch.cat(chunks, dim=0)


def transform_pack_batch(batch: CoopBatch) -> torch.Tensor:
    return transform_pack_eager(*batch.as_tuple())
