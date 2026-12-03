"""CPU tests (run on the Mac): geometry, padding contract, parity of every implementation."""
import math

import pytest
import torch

from coopfuse.data.batch import Message, pad_messages, random_batch
from coopfuse.geometry.se3 import (apply_transform, invert_pose, make_pose, quat_to_rotmat,
                                   relative_transform, yaw_to_rotmat)
from coopfuse.impls.transform_pack import (transform_pack_eager, transform_pack_kv_eager,
                                           transform_pack_naive)
from coopfuse.kernels import ops
from coopfuse.models.aggregator import CoopAggregator, kv_block_mask
from coopfuse.models.bev_head import scatter_mean_bev
from coopfuse.models.pipeline import CoopPerception

torch.manual_seed(0)


# ------------------------------------------------------------------ geometry
def test_yaw_90_hand_computed():
    R = yaw_to_rotmat(math.pi / 2)
    p = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 5.0]], dtype=torch.float64)
    out = apply_transform(p, R, torch.tensor([10.0, 0.0, 0.0], dtype=torch.float64))
    torch.testing.assert_close(out, torch.tensor([[10.0, 1.0, 0.0], [8.0, 0.0, 5.0]],
                                                 dtype=torch.float64))


def test_quat_matches_yaw():
    yaw = 0.7
    q = torch.tensor([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)], dtype=torch.float64)
    torch.testing.assert_close(quat_to_rotmat(q), yaw_to_rotmat(yaw))


def test_relative_transform_world_consistency():
    """A world point seen by the neighbor must land where the ego sees it."""
    T_we = make_pose(yaw_to_rotmat(0.3), torch.tensor([5.0, -2.0, 0.5], dtype=torch.float64))
    T_wn = make_pose(yaw_to_rotmat(-1.9), torch.tensor([30.0, 12.0, 0.2], dtype=torch.float64))
    p_world = torch.tensor([[17.0, 4.0, 1.0]], dtype=torch.float64)
    p_n = apply_transform(p_world, *(lambda T: (T[:3, :3], T[:3, 3]))(invert_pose(T_wn)))
    p_e_expected = apply_transform(p_world, *(lambda T: (T[:3, :3], T[:3, 3]))(invert_pose(T_we)))
    R, t = relative_transform(T_we, T_wn)
    torch.testing.assert_close(apply_transform(p_n, R, t), p_e_expected)


def test_identity_relative_transform_for_ego():
    T = make_pose(yaw_to_rotmat(1.1), torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    R, t = relative_transform(T, T)
    torch.testing.assert_close(R, torch.eye(3, dtype=torch.float64))
    torch.testing.assert_close(t, torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0)


# ------------------------------------------------------------------ padding contract
def _msg(P=8, F=5, yaw=0.0, x=0.0):
    return Message(torch.randn(P, 3), torch.randn(P, F),
                   make_pose(yaw_to_rotmat(yaw), torch.tensor([x, 0.0, 0.0], dtype=torch.float64)))


@pytest.mark.parametrize("n_active", [0, 1, 2, 3])
def test_padded_matches_naive(n_active):
    ego = _msg()
    nbrs = [_msg(yaw=0.4 * i, x=7.0 * i) for i in range(1, n_active + 1)]
    b = pad_messages(ego, nbrs, K=3)
    padded = transform_pack_eager(*b.as_tuple())          # [1, 4, P, 3+F]
    naive = transform_pack_naive(ego, nbrs)                # [(1+n)*P, 3+F]
    P = ego.xyz.shape[0]
    torch.testing.assert_close(padded[0, : 1 + n_active].reshape(-1, padded.shape[-1]), naive)
    assert torch.all(padded[0, 1 + n_active:] == 0), "padded slots must be exactly zero"
    assert b.num_active.item() == n_active and padded.shape == (1, 4, P, 8)


def test_point_level_mask_zeroes_rows():
    b = random_batch(B=2, K=3, P=16, F=8, active=[3, 1], point_dropout=0.3)
    out = transform_pack_eager(*b.as_tuple())
    assert torch.all(out[~b.valid] == 0)
    assert b.valid[:, 0].any(-1).all(), "ego slot always has a valid point"


# ------------------------------------------------------------------ custom ops (CPU fallback)
def _batch(**kw):
    kw = {"B": 2, "K": 3, "P": 16, "F": 8, "active": [2, 0], **kw}
    return random_batch(**kw)


def test_custom_ops_match_reference_and_opcheck():
    b = _batch()
    torch.testing.assert_close(ops.transform_pack(*b.as_tuple()), transform_pack_eager(*b.as_tuple()))
    W, bias = torch.randn(32, 11), torch.randn(32)
    kv, xyz = ops.transform_pack_kv(*b.as_tuple(), W, bias)
    kv_ref, xyz_ref = transform_pack_kv_eager(*b.as_tuple(), W, bias)
    torch.testing.assert_close(kv, kv_ref)
    torch.testing.assert_close(xyz, xyz_ref)
    torch.library.opcheck(ops.transform_pack, b.as_tuple())
    torch.library.opcheck(ops.transform_pack_kv, (*b.as_tuple(), W, bias))
    torch.library.opcheck(ops.transform_pack_kv, (*b.as_tuple(), W, None))


def test_custom_op_has_no_graph_break():
    b = _batch()
    explanation = torch._dynamo.explain(lambda *a: ops.transform_pack(*a) * 2)(*b.as_tuple())
    assert explanation.graph_break_count == 0


# ------------------------------------------------------------------ attention / aggregator
def test_block_mask_structure():
    valid = torch.zeros(2, 4 * 128, dtype=torch.bool)
    valid[0, :256] = True               # ego + 1 neighbor fully valid
    valid[1, :128] = True
    valid[1, 128:200] = True            # neighbor 1 partially valid
    bm = kv_block_mask(valid, q_len=512)
    assert bm.full_kv_num_blocks[:, 0, 0].tolist() == [2, 1]
    assert bm.kv_num_blocks[:, 0, 0].tolist() == [0, 1]


@pytest.mark.parametrize("active", [[0, 3], [1, 2]])
def test_attention_impls_agree(active):
    torch.manual_seed(1)
    agg = CoopAggregator(ego_dim=16, msg_dim=32, d=32, heads=4, k_local=4).eval()
    b = random_batch(B=2, K=3, P=128, F=32, active=active, point_dropout=0.1)
    ego_xyz, ego_f = torch.randn(2, 64, 3) * 20, torch.randn(2, 64, 16)
    with torch.no_grad():
        outs = {a: agg(ego_xyz, ego_f, *b.as_tuple(), "eager", a)[0]
                for a in ("manual", "sdpa", "flex")}
    torch.testing.assert_close(outs["sdpa"], outs["manual"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(outs["flex"], outs["manual"], atol=1e-5, rtol=1e-5)


def test_padding_is_invisible_to_outputs():
    """Garbage in padded neighbor slots must not change the result (masking is complete)."""
    agg = CoopAggregator(ego_dim=16, msg_dim=32, d=32, heads=4, k_local=4).eval()
    b = random_batch(B=1, K=3, P=128, F=32, active=1)
    ego_xyz, ego_f = torch.randn(1, 64, 3) * 20, torch.randn(1, 64, 16)
    with torch.no_grad():
        ref = agg(ego_xyz, ego_f, *b.as_tuple())[0]
        b.xyz[:, 2:] = torch.randn_like(b.xyz[:, 2:]) * 1e3
        b.feat[:, 2:] = torch.randn_like(b.feat[:, 2:]) * 1e3
        torch.testing.assert_close(agg(ego_xyz, ego_f, *b.as_tuple())[0], ref)


# ------------------------------------------------------------------ full model
def test_scatter_mean_bev():
    xyz = torch.tensor([[[0.1, 0.1, 0.0], [0.2, 0.3, 0.0], [100.0, 0.0, 0.0]]])
    feat = torch.tensor([[[2.0], [4.0], [9.0]]])
    bev = scatter_mean_bev(xyz, feat, torch.ones(1, 3, dtype=torch.bool), grid=4, res=1.0)
    assert bev[0, 0, 2, 2] == 3.0 and bev.sum() == 3.0   # out-of-range point dropped


@pytest.mark.parametrize("pack", ["eager", "triton_pack", "triton_kv"])
@pytest.mark.parametrize("attn", ["manual", "sdpa", "flex"])
def test_model_impl_parity(pack, attn):
    torch.manual_seed(0)
    m = CoopPerception(d=32, heads=4, grid=32, k=8).eval()
    pts = torch.randn(1, 4, 256, 4) * 10
    agent_valid = torch.tensor([[True, True, False, True]])
    R = torch.eye(3).expand(1, 4, 3, 3).clone()
    t = torch.randn(1, 4, 3)
    ego_xyz, ego_f, mx, mf = m.make_messages(pts)
    valid = agent_valid[:, :, None].expand(1, 4, mx.shape[2]).contiguous()
    with torch.no_grad():
        ref = m.forward_ego(ego_xyz, ego_f, mx, mf, R, t, valid)
        m.pack_impl, m.attn_impl = pack, attn
        out = m.forward_ego(ego_xyz, ego_f, mx, mf, R, t, valid)
    assert ref.shape == (1, 32, 32)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_training_forward_backward():
    m = CoopPerception(d=32, heads=4, grid=32, k=8)
    pts = torch.randn(2, 4, 256, 4) * 10
    R = torch.eye(3).expand(2, 4, 3, 3).clone()
    logits = m(pts, R, torch.zeros(2, 4, 3), torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]]).bool())
    logits.mean().backward()
    assert m.aggregator.kv_proj.weight.grad is not None


# ------------------------------------------------------------------ export + rewrite pass
def test_export_rewrite_pass_parity():
    from coopfuse.graph.export import EgoInference, example_inputs, export_and_rewrite
    m = CoopPerception(d=32, heads=4, grid=32, k=8).eval()
    inputs = example_inputs(m, 2, "cpu")
    with torch.no_grad():
        ref = EgoInference(m)(*inputs)
        _, gm, before, _, stats = export_and_rewrite(m, inputs)
        assert stats == {"transform_pack": 0, "transform_pack_kv": 1}
        from coopfuse.graph.passes import count_ops
        after = count_ops(gm)
        assert after["coopfuse.transform_pack_kv.default"] == 1
        for op in ("aten.cat.default", "aten.matmul.default", "aten.linear.default"):
            assert after.get(op, 0) == before[op] - 1, op
        torch.testing.assert_close(gm(*inputs), ref)
        other = example_inputs(m, 3, "cpu", seed=1)
        torch.testing.assert_close(gm(*other), EgoInference(m)(*other))


def test_rewrite_pack_only_when_packed_has_other_users():
    from coopfuse.graph.passes import fuse_transform_pack

    class Mod(torch.nn.Module):
        def forward(self, xyz, feat, R, t, valid):
            p = transform_pack_eager(xyz, feat, R, t, valid)
            return p.sum(-1)                       # not a linear -> only the pack is fused

    b = _batch()
    gm = torch.export.export(Mod(), b.as_tuple()).module()
    assert fuse_transform_pack(gm) == {"transform_pack": 1, "transform_pack_kv": 0}
    torch.testing.assert_close(gm(*b.as_tuple()), Mod()(*b.as_tuple()))
