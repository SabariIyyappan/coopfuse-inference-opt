"""Ego-side cooperative aggregator — the inference path that bullet 2 optimizes.

Inputs (static padded contract from data/batch.py): xyz/feat/R/t/valid with A = K+1 slots.

  1. transform + pack + KV projection      pack_impl in {"eager", "triton_pack", "triton_kv"}
  2. cross-vehicle multi-head attention    attn_impl in {"manual", "sdpa", "flex"}
        queries = ego dense points (512), keys/values = A*P message keypoints
        padded neighbors are masked; "flex" skips fully-masked KV blocks entirely
  3. Point-Transformer vector attention on kNN in the ego frame (padded keypoints excluded)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from coopfuse.bench.nvtx import nvtx
from coopfuse.impls.transform_pack import transform_pack_eager
from coopfuse.kernels import ops
from coopfuse.models.point_transformer import PointTransformerLayer, knn

PACK_IMPLS = ("eager", "triton_pack", "triton_kv")
ATTN_IMPLS = ("manual", "sdpa", "flex")

# flex_attention must be compiled to get the fused, block-sparse Triton kernel; eager flex is a
# slow reference. Compiled lazily on first CUDA use.
_flex_compiled = None


def _flex(q, k, v, block_mask):
    global _flex_compiled
    if not q.is_cuda:
        return flex_attention(q, k, v, block_mask=block_mask)
    if _flex_compiled is None:
        _flex_compiled = torch.compile(flex_attention, dynamic=False)
    return _flex_compiled(q, k, v, block_mask=block_mask)


def kv_block_mask(kv_valid: torch.Tensor, q_len: int, block: int = 128) -> BlockMask:
    """Build a FlexAttention BlockMask directly from key validity, with no mask evaluation pass.

    kv_valid [B, L]. KV block j is *full* if all its keys are valid (no mask_mod needed inside),
    *partial* if some are (mask_mod applied), and skipped otherwise. With P = 128 keypoints per
    agent, one absent neighbor == one skipped block. Requires L % block == 0.
    """
    B, L = kv_valid.shape
    assert L % block == 0, "use create_block_mask for ragged layouts"
    nq = (q_len + block - 1) // block
    cnt = kv_valid.view(B, L // block, block).sum(-1)
    full = cnt == block
    partial = (cnt > 0) & ~full

    def pack(sel):  # selected block ids first, same pattern for every query block
        num = sel.sum(-1, dtype=torch.int32)
        order = torch.argsort((~sel).to(torch.int8), dim=-1, stable=True).to(torch.int32)
        return (num.view(B, 1, 1).expand(B, 1, nq).contiguous(),
                order.view(B, 1, 1, -1).expand(B, 1, nq, order.shape[-1]).contiguous())

    kv_num, kv_idx = pack(partial)
    full_num, full_idx = pack(full)

    def mask_mod(b, h, q_idx, kv_idx):
        return kv_valid[b, kv_idx]

    return BlockMask.from_kv_blocks(kv_num, kv_idx, full_num, full_idx, BLOCK_SIZE=block,
                                    mask_mod=mask_mod, seq_lengths=(q_len, L))


class CoopAggregator(nn.Module):
    def __init__(self, ego_dim: int = 64, msg_dim: int = 128, d: int = 128, heads: int = 4,
                 k_local: int = 16):
        super().__init__()
        self.d, self.heads, self.k_local = d, heads, k_local
        self.q_proj = nn.Linear(3 + ego_dim, d)
        self.kv_proj = nn.Linear(3 + msg_dim, 2 * d)   # the projection fused by "triton_kv"
        self.o_proj = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.local = PointTransformerLayer(d)
        self.norm2 = nn.LayerNorm(d)

    # ---- step 1 ---------------------------------------------------------------------------
    def project_kv(self, xyz, feat, R, t, valid, pack_impl: str):
        if pack_impl == "eager":
            packed = transform_pack_eager(xyz, feat, R, t, valid)
            return self.kv_proj(packed), packed[..., :3]
        if pack_impl == "triton_pack":
            packed = ops.transform_pack(xyz, feat, R, t, valid)
            return self.kv_proj(packed), packed[..., :3]
        if pack_impl == "triton_kv":
            return ops.transform_pack_kv(xyz, feat, R, t, valid,
                                         self.kv_proj.weight, self.kv_proj.bias)
        raise ValueError(pack_impl)

    # ---- step 2 ---------------------------------------------------------------------------
    def attend(self, q, k, v, kv_valid, attn_impl: str):
        """q [B,H,M,dh], k/v [B,H,L,dh], kv_valid [B,L] -> [B,H,M,dh]."""
        if attn_impl == "manual":
            s = (q @ k.transpose(-1, -2)) * q.shape[-1] ** -0.5
            s = s.masked_fill(~kv_valid[:, None, None, :], float("-inf"))
            return torch.softmax(s, -1) @ v
        if attn_impl == "sdpa":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=kv_valid[:, None, None, :])
        if attn_impl == "flex":
            L = kv_valid.shape[1]
            if L % 128 == 0:
                bm = kv_block_mask(kv_valid, q.shape[2])
            else:
                bm = create_block_mask(lambda b, h, qi, ki: kv_valid[b, ki], kv_valid.shape[0],
                                       None, q.shape[2], L, device=q.device)
            return _flex(q, k, v, bm)
        raise ValueError(attn_impl)

    def forward(self, ego_xyz, ego_feat, xyz, feat, R, t, valid,
                pack_impl: str = "eager", attn_impl: str = "sdpa"):
        """ego_xyz [B,M,3], ego_feat [B,M,Ce] (dense ego stage); message tensors [B,A,P,*].

        Returns fused ego features [B,M,d], keypoint xyz in ego frame [B,L,3], keypoint values
        [B,L,d] and key validity [B,L] (consumed by the BEV head).
        """
        B, A, P, _ = xyz.shape
        L, H, d = A * P, self.heads, self.d
        with nvtx(f"transform_pack_kv[{pack_impl}]"):
            kv, xyz_ego = self.project_kv(xyz, feat, R, t, valid, pack_impl)
        kv = kv.reshape(B, L, 2 * d)
        xyz_ego = xyz_ego.reshape(B, L, 3)
        kv_valid = valid.reshape(B, L)

        q = self.q_proj(torch.cat([ego_xyz, ego_feat], -1))
        M = q.shape[1]
        split = lambda x, n: x.view(B, n, H, d // H).transpose(1, 2)  # noqa: E731
        k_, v_ = kv.split(d, dim=-1)
        with nvtx(f"cross_vehicle_attention[{attn_impl}]"):
            o = self.attend(split(q, M), split(k_, L), split(v_, L), kv_valid, attn_impl)
        h = self.norm1(q + self.o_proj(o.transpose(1, 2).reshape(B, M, d)))

        # step 3: local geometric refinement against nearby valid keypoints from any vehicle
        with nvtx("local_point_transformer"):
            idx, nbr_valid = knn(ego_xyz, xyz_ego, self.k_local, key_valid=kv_valid)
            h = self.norm2(h + self.local(ego_xyz, h, xyz_ego, v_, idx, nbr_valid))
        return h, xyz_ego, v_, kv_valid
