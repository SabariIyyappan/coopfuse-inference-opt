"""GPU tests (Colab): Triton kernels vs vanilla reference, custom-op checks, compiled parity."""
import pytest
import torch

from coopfuse.data.batch import random_batch
from coopfuse.impls.transform_pack import transform_pack_eager, transform_pack_kv_eager
from coopfuse.kernels.triton_kernels import (HAS_TRITON, triton_transform_pack,
                                             triton_transform_pack_kv)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA+Triton"),
]
DEV = "cuda"
TOL = {torch.float32: dict(atol=1e-5, rtol=1e-5), torch.float16: dict(atol=2e-2, rtol=2e-2)}


def _ref_fp32(b):
    """Reference computed in fp32 from the same (possibly fp16) inputs."""
    return transform_pack_eager(b.xyz.float(), b.feat.float(), b.R.float(), b.t.float(), b.valid)


CASES = [  # (B, K, P, F, active, dropout)
    (1, 3, 128, 128, 3, 0.0), (1, 3, 128, 128, 0, 0.0), (1, 3, 128, 128, 1, 0.0),
    (2, 3, 128, 128, [2, 0], 0.2), (3, 3, 1, 8, [0, 1, 3], 0.0), (1, 3, 17, 130, 2, 0.5),
    (4, 3, 1000, 64, [3, 2, 1, 0], 0.1), (8, 3, 512, 128, 3, 0.05), (1, 0, 128, 128, 0, 0.0),
    (2, 5, 33, 16, [5, 4], 0.3),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("B,K,P,F,active,drop", CASES)
def test_transform_pack_kernel(B, K, P, F, active, drop, dtype):
    b = random_batch(B, K, P, F, active, device=DEV, dtype=dtype, point_dropout=drop, seed=P + F)
    out = triton_transform_pack(*b.as_tuple())
    assert out.shape == (B, K + 1, P, F + 3) and out.dtype == dtype
    torch.testing.assert_close(out.float(), _ref_fp32(b), **TOL[dtype])
    assert torch.all(out[~b.valid] == 0), "invalid rows must be exactly zero (no stale memory)"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("N", [32, 100, 256])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("B,K,P,F,active,drop", CASES[:6] + CASES[7:8])
def test_transform_pack_kv_kernel(B, K, P, F, active, drop, dtype, N, bias):
    b = random_batch(B, K, P, F, active, device=DEV, dtype=dtype, point_dropout=drop, seed=N)
    W = (torch.randn(N, F + 3, device=DEV) / (F + 3) ** 0.5).to(dtype)
    bb = torch.randn(N, device=DEV).to(dtype) if bias else None
    y, xyz = triton_transform_pack_kv(*b.as_tuple(), W, bb)
    y_ref, xyz_ref = transform_pack_kv_eager(b.xyz.float(), b.feat.float(), b.R.float(),
                                             b.t.float(), b.valid, W.float(),
                                             None if bb is None else bb.float())
    torch.testing.assert_close(y.float(), y_ref, **TOL[dtype])
    torch.testing.assert_close(xyz.float(), xyz_ref, **TOL[dtype])


def test_noncontiguous_inputs():
    b = random_batch(2, 3, 128, 256, 2, device=DEV)
    feat = b.feat[..., ::2]                       # strided view
    assert not feat.is_contiguous()
    out = triton_transform_pack(b.xyz, feat, b.R, b.t, b.valid)
    torch.testing.assert_close(out, transform_pack_eager(b.xyz, feat, b.R, b.t, b.valid))


def test_opcheck_cuda():
    from coopfuse.kernels import ops
    b = random_batch(2, 3, 128, 64, [3, 1], device=DEV)
    W, bias = torch.randn(64, 67, device=DEV), torch.randn(64, device=DEV)
    torch.library.opcheck(ops.transform_pack, b.as_tuple())
    torch.library.opcheck(ops.transform_pack_kv, (*b.as_tuple(), W, bias))


@pytest.mark.parametrize("pack", ["triton_pack", "triton_kv"])
@pytest.mark.parametrize("attn", ["sdpa", "flex"])
def test_compiled_model_parity_no_graph_break(pack, attn):
    from coopfuse.models.pipeline import CoopPerception
    torch.manual_seed(0)
    m = CoopPerception().to(DEV).eval()
    pts = torch.randn(2, 4, 2048, 4, device=DEV) * 10
    ego_xyz, ego_f, mx, mf = m.make_messages(pts)
    b = random_batch(2, 3, 128, 128, [3, 1], device=DEV)
    args = (ego_xyz, ego_f, mx, mf, b.R, b.t, b.valid)
    with torch.no_grad():
        ref = m.forward_ego(*args)
        m.pack_impl, m.attn_impl = pack, attn
        exp = torch._dynamo.explain(m.forward_ego)(*args)
        assert exp.graph_break_count == 0, exp.break_reasons
        torch._dynamo.reset()
        out = torch.compile(m.forward_ego)(*args)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)
