"""Triton kernels for the ego-side cooperative fusion input path.

Kernel 1  transform_pack     out[r] = v[r] * [R_s @ p[r] + t_s , feat[r]]           (one pass)
Kernel 2  transform_pack_kv  y[r]   = v[r] * ([R_s @ p[r] + t_s , feat[r]] @ W^T) + b  (packed never stored)
                             xyz_ego[r] = v[r] * (R_s @ p[r] + t_s)   tiny side output (12 B/row) needed
                             downstream for kNN + BEV scatter

r indexes flattened rows (b, a, p) -> M = B*A*P rows; s = r // P is the agent slot (b, a).

Why kernel 2 is algebraically identical to "pack then Linear":
    [p_ego, f] @ W^T = p_ego @ W[:, :3]^T + f @ W[:, 3:]^T
The 3-wide xyz part is done with 3 FMAs per output in registers; the F-wide feature part is a
tiled tl.dot (Tensor Cores for fp16). The validity mask multiplies the row before the bias is
added, exactly matching F.linear(packed * v, W, b).
"""
from __future__ import annotations

import os

import torch

# Autotuning compiles + times every candidate config per new shape: right for benchmarks, far
# too slow for correctness tests. COOPFUSE_TRITON_AUTOTUNE=0 (set by tests/conftest.py) pins a
# single config so each kernel variant compiles once.
AUTOTUNE = os.environ.get("COOPFUSE_TRITON_AUTOTUNE", "1") != "0"

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # macOS / CPU-only dev machines
    HAS_TRITON = False


if HAS_TRITON:

    # ------------------------------------------------------------------ kernel 1
    _PACK_CONFIGS = [
        triton.Config({"BLOCK_P": bp, "BLOCK_F": bf}, num_warps=w)
        for bp in (32, 64, 128)
        for bf in (64, 128)
        for w in (2, 4, 8)
    ] if AUTOTUNE else [triton.Config({"BLOCK_P": 64, "BLOCK_F": 64}, num_warps=4)]

    @triton.autotune(configs=_PACK_CONFIGS, key=["P", "F"])
    @triton.jit
    def _transform_pack_kernel(
        xyz_ptr, feat_ptr, R_ptr, t_ptr, valid_ptr, out_ptr,
        P, F,
        BLOCK_P: tl.constexpr, BLOCK_F: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)          # flattened (b, a)
        offs_p = tl.program_id(1) * BLOCK_P + tl.arange(0, BLOCK_P)
        mask_p = offs_p < P
        rows = slot * P + offs_p                      # flattened (b, a, p)

        # pose of this sender: 12 scalars, loaded once per program, kept in registers
        r = R_ptr + slot * 9
        r00, r01, r02 = tl.load(r + 0), tl.load(r + 1), tl.load(r + 2)
        r10, r11, r12 = tl.load(r + 3), tl.load(r + 4), tl.load(r + 5)
        r20, r21, r22 = tl.load(r + 6), tl.load(r + 7), tl.load(r + 8)
        tt = t_ptr + slot * 3
        tx, ty, tz = tl.load(tt + 0), tl.load(tt + 1), tl.load(tt + 2)

        x = tl.load(xyz_ptr + rows * 3 + 0, mask=mask_p, other=0.0).to(tl.float32)
        y = tl.load(xyz_ptr + rows * 3 + 1, mask=mask_p, other=0.0).to(tl.float32)
        z = tl.load(xyz_ptr + rows * 3 + 2, mask=mask_p, other=0.0).to(tl.float32)
        v = tl.load(valid_ptr + rows, mask=mask_p, other=0).to(tl.float32)

        ex = (r00 * x + r01 * y + r02 * z + tx) * v
        ey = (r10 * x + r11 * y + r12 * z + ty) * v
        ez = (r20 * x + r21 * y + r22 * z + tz) * v

        C = F + 3
        out_row = out_ptr + rows * C
        dt = out_ptr.dtype.element_ty
        tl.store(out_row + 0, ex.to(dt), mask=mask_p)
        tl.store(out_row + 1, ey.to(dt), mask=mask_p)
        tl.store(out_row + 2, ez.to(dt), mask=mask_p)

        offs_f = tl.arange(0, BLOCK_F)
        for f0 in range(0, F, BLOCK_F):
            mf = (f0 + offs_f) < F
            m2 = mask_p[:, None] & mf[None, :]
            fv = tl.load(feat_ptr + rows[:, None] * F + f0 + offs_f[None, :], mask=m2, other=0.0)
            fv = (fv.to(tl.float32) * v[:, None]).to(dt)
            tl.store(out_row[:, None] + 3 + f0 + offs_f[None, :], fv, mask=m2)

    # ------------------------------------------------------------------ kernel 2
    _KV_CONFIGS = [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for (bm, bn, bk, w, s) in [
            (32, 64, 32, 4, 2), (64, 64, 32, 4, 3), (64, 128, 32, 4, 3),
            (128, 64, 32, 4, 3), (128, 128, 32, 8, 3), (64, 256, 32, 8, 3),
            (32, 128, 64, 4, 2), (16, 256, 64, 4, 2), (128, 256, 32, 8, 2),
        ]
    ] if AUTOTUNE else [triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32},
                                      num_warps=4, num_stages=2)]

    @triton.autotune(configs=_KV_CONFIGS, key=["M", "N", "F"])
    @triton.jit
    def _transform_pack_kv_kernel(
        xyz_ptr, feat_ptr, R_ptr, t_ptr, valid_ptr, w_ptr, b_ptr, y_ptr, xyz_out_ptr,
        M, P, F, N, stride_wn,
        HAS_BIAS: tl.constexpr, IEEE_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mm = offs_m < M
        mn = offs_n < N

        # ---- prologue: transform this tile of rows into the ego frame, in registers
        slot = offs_m // P            # a row tile may span two senders -> per-row pose gather
        rb = R_ptr + slot * 9
        tb = t_ptr + slot * 3
        x = tl.load(xyz_ptr + offs_m * 3 + 0, mask=mm, other=0.0).to(tl.float32)
        y = tl.load(xyz_ptr + offs_m * 3 + 1, mask=mm, other=0.0).to(tl.float32)
        z = tl.load(xyz_ptr + offs_m * 3 + 2, mask=mm, other=0.0).to(tl.float32)
        ex = (tl.load(rb + 0, mask=mm, other=0.0) * x + tl.load(rb + 1, mask=mm, other=0.0) * y
              + tl.load(rb + 2, mask=mm, other=0.0) * z + tl.load(tb + 0, mask=mm, other=0.0))
        ey = (tl.load(rb + 3, mask=mm, other=0.0) * x + tl.load(rb + 4, mask=mm, other=0.0) * y
              + tl.load(rb + 5, mask=mm, other=0.0) * z + tl.load(tb + 1, mask=mm, other=0.0))
        ez = (tl.load(rb + 6, mask=mm, other=0.0) * x + tl.load(rb + 7, mask=mm, other=0.0) * y
              + tl.load(rb + 8, mask=mm, other=0.0) * z + tl.load(tb + 2, mask=mm, other=0.0))
        v = tl.load(valid_ptr + offs_m, mask=mm, other=0).to(tl.float32)

        if pid_n == 0:  # only one column-block writes the ego-frame positions
            xdt = xyz_out_ptr.dtype.element_ty
            tl.store(xyz_out_ptr + offs_m * 3 + 0, (ex * v).to(xdt), mask=mm)
            tl.store(xyz_out_ptr + offs_m * 3 + 1, (ey * v).to(xdt), mask=mm)
            tl.store(xyz_out_ptr + offs_m * 3 + 2, (ez * v).to(xdt), mask=mm)

        # xyz contribution: rank-3 update, 3 FMAs per output element (no padding of K to 16)
        w0 = tl.load(w_ptr + offs_n * stride_wn + 0, mask=mn, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_n * stride_wn + 1, mask=mn, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + offs_n * stride_wn + 2, mask=mn, other=0.0).to(tl.float32)
        acc = ex[:, None] * w0[None, :] + ey[:, None] * w1[None, :] + ez[:, None] * w2[None, :]

        # feature contribution: tiled GEMM over F (Tensor Cores when fp16/bf16)
        offs_k = tl.arange(0, BLOCK_K)
        for k0 in range(0, F, BLOCK_K):
            mk = (k0 + offs_k) < F
            a = tl.load(feat_ptr + offs_m[:, None] * F + k0 + offs_k[None, :],
                        mask=mm[:, None] & mk[None, :], other=0.0)
            bt = tl.load(w_ptr + offs_n[None, :] * stride_wn + 3 + k0 + offs_k[:, None],
                         mask=mk[:, None] & mn[None, :], other=0.0)
            if IEEE_FP32:
                acc += tl.dot(a, bt, input_precision="ieee")
            else:
                acc += tl.dot(a, bt)

        acc = acc * v[:, None]
        if HAS_BIAS:
            acc += tl.load(b_ptr + offs_n, mask=mn, other=0.0).to(tl.float32)[None, :]
        tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :],
                 acc.to(y_ptr.dtype.element_ty), mask=mm[:, None] & mn[None, :])


def _check(xyz, feat, R, t, valid):
    B, A, P, _ = xyz.shape
    F = feat.shape[-1]
    assert xyz.is_cuda, "Triton path requires CUDA tensors"
    assert feat.shape[:3] == (B, A, P) and R.shape == (B, A, 3, 3) and t.shape == (B, A, 3)
    assert valid.shape == (B, A, P) and valid.dtype == torch.bool
    # kernels assume dense row-major layout; .contiguous() is a no-op when already contiguous
    return (B, A, P, F, xyz.contiguous(), feat.contiguous(), R.float().contiguous(),
            t.float().contiguous(), valid.contiguous().view(torch.uint8))


def triton_transform_pack(xyz, feat, R, t, valid):
    B, A, P, F, xyz, feat, R, t, v = _check(xyz, feat, R, t, valid)
    out = torch.empty(B, A, P, F + 3, device=feat.device, dtype=feat.dtype)
    grid = lambda meta: (B * A, triton.cdiv(P, meta["BLOCK_P"]))  # noqa: E731
    _transform_pack_kernel[grid](xyz, feat, R, t, v, out, P, F)
    return out


def triton_transform_pack_kv(xyz, feat, R, t, valid, weight, bias=None):
    B, A, P, F, xyz, feat, R, t, v = _check(xyz, feat, R, t, valid)
    N, C = weight.shape
    assert C == F + 3 and weight.dtype == feat.dtype
    weight = weight.contiguous()
    M = B * A * P
    y = torch.empty(B, A, P, N, device=feat.device, dtype=feat.dtype)
    xyz_ego = torch.empty(B, A, P, 3, device=feat.device, dtype=feat.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))  # noqa: E731
    _transform_pack_kv_kernel[grid](
        xyz, feat, R, t, v, weight, bias if bias is not None else weight, y, xyz_ego,
        M, P, F, N, weight.stride(0),
        HAS_BIAS=bias is not None, IEEE_FP32=feat.dtype == torch.float32,
    )
    return y, xyz_ego
