"""Graph rewrite pass: find the vanilla transform+pack(+KV linear) subgraph in an exported graph
and replace it with the fused custom ops — the AutoDeploy-style "pattern -> optimized kernel"
transformation, written as an explicit, testable FX pass.

Matched (aten, from torch.export):
    tr   = aten.transpose.int(R, -1, -2)
    mm   = aten.matmul(xyz, tr)
    add  = aten.add(mm, aten.unsqueeze(t, -2))          (either operand order)
    cat  = aten.cat([add, feat], -1)
    msk  = aten.to.dtype(aten.unsqueeze(valid, -1), *)  (optionally followed by an assert node)
    out  = aten.mul(cat, msk)                           (either operand order)
Rewrites:
    out                                  -> coopfuse.transform_pack(xyz, feat, R, t, valid)
    linear(out, W, b) [+ out[..., :3]]   -> coopfuse.transform_pack_kv(...)[0] [, [1]]
The KV rewrite only fires if *every* user of `out` is that linear or an xyz slice, so `packed`
truly never needs to exist.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass

import torch
from torch import fx

import coopfuse.kernels.ops  # noqa: F401  (registers torch.ops.coopfuse.*)

aten = torch.ops.aten


def _is(n, target) -> bool:
    return isinstance(n, fx.Node) and n.op == "call_function" and n.target == target


def _dim_is_last(n: fx.Node, dim) -> bool:
    val = n.meta.get("val")
    rank = val.dim() if val is not None else None
    return dim == -1 or (rank is not None and dim == rank - 1)


def _neg2(n: fx.Node, dim) -> bool:
    val = n.meta.get("val")
    rank = val.dim() if val is not None else None
    return dim == -2 or (rank is not None and dim == rank - 2)


@dataclass
class PackMatch:
    out: fx.Node
    xyz: fx.Node
    feat: fx.Node
    R: fx.Node
    t: fx.Node
    valid: fx.Node
    dead: list  # intermediate nodes to erase after rewriting (in reverse topo order)


def _match_pack(mul: fx.Node) -> PackMatch | None:
    if not _is(mul, aten.mul.Tensor):
        return None
    for cat, to in (mul.args, mul.args[::-1]):
        if not (_is(cat, aten.cat.default) and _is(to, aten.to.dtype)):
            continue
        if not _dim_is_last(cat, cat.args[1] if len(cat.args) > 1 else 0):
            continue
        parts = cat.args[0]
        if len(parts) != 2 or not _is(parts[0], aten.add.Tensor):
            continue
        add, feat = parts
        uv = to.args[0]
        if not (_is(uv, aten.unsqueeze.default) and uv.args[1] in (-1, uv.meta["val"].dim() - 1)):
            continue
        valid = uv.args[0]
        for mm, ut in (add.args, add.args[::-1]):
            if not (_is(mm, aten.matmul.default) and _is(ut, aten.unsqueeze.default)
                    and _neg2(ut, ut.args[1])):
                continue
            xyz, tr = mm.args
            if not (_is(tr, aten.transpose.int) and {tr.args[1], tr.args[2]} <= {-1, -2, 2, 3}):
                continue
            asserts = [u for u in uv.users if u is not to]
            dead = [mul, cat, to, *asserts, uv, add, mm, ut, tr]
            return PackMatch(mul, xyz, feat, tr.args[0], ut.args[0], valid, dead)
    return None


def _erase_if_dead(graph: fx.Graph, nodes):
    for n in nodes:
        if len(n.users) == 0:
            graph.erase_node(n)


def fuse_transform_pack(gm: fx.GraphModule, fuse_linear: bool = True) -> dict:
    """In-place rewrite. Returns counts of each rewrite applied."""
    g = gm.graph
    stats = {"transform_pack": 0, "transform_pack_kv": 0}
    for node in list(g.nodes):
        m = _match_pack(node)
        if m is None:
            continue
        users = list(m.out.users)
        linears = [u for u in users if _is(u, aten.linear.default) and u.args[0] is m.out]
        slices = [u for u in users if _is(u, aten.slice.Tensor) and u.args[0] is m.out
                  and _dim_is_last(m.out, u.args[1]) and u.args[2] == 0 and u.args[3] == 3]
        args = (m.xyz, m.feat, m.R, m.t, m.valid)

        if fuse_linear and len(linears) == 1 and len(linears) + len(slices) == len(users):
            lin = linears[0]
            W = lin.args[1]
            b = lin.args[2] if len(lin.args) > 2 else None
            with g.inserting_before(lin):
                fused = g.call_function(torch.ops.coopfuse.transform_pack_kv.default,
                                        (*args, W, b))
                kv = g.call_function(operator.getitem, (fused, 0))
                xyz_ego = g.call_function(operator.getitem, (fused, 1))
            lin.replace_all_uses_with(kv)
            for s in slices:
                s.replace_all_uses_with(xyz_ego)
            _erase_if_dead(g, [lin, *slices])
            stats["transform_pack_kv"] += 1
        else:
            with g.inserting_before(m.out):
                fused = g.call_function(torch.ops.coopfuse.transform_pack.default, args)
            m.out.replace_all_uses_with(fused)
            stats["transform_pack"] += 1
        _erase_if_dead(g, m.dead)
    g.lint()
    gm.recompile()
    return stats


def count_ops(gm: fx.GraphModule) -> dict:
    c: dict[str, int] = {}
    for n in gm.graph.nodes:
        if n.op == "call_function":
            k = str(n.target)
            c[k] = c.get(k, 0) + 1
    return c
