"""Export the deployed ego-side model with torch.export, apply the fusion pass, verify parity.

    python -m coopfuse.graph.export --device cuda --out results/export
Writes: graph_before.txt, graph_after.txt, export_report.json (node counts, parity, constraints).
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from torch import nn

from coopfuse.data.batch import random_batch
from coopfuse.graph.passes import count_ops, fuse_transform_pack
from coopfuse.models.pipeline import CoopPerception


class EgoInference(nn.Module):
    """Deployment wrapper: only the ego-side path (messages already received)."""

    def __init__(self, model: CoopPerception):
        super().__init__()
        self.model = model

    def forward(self, ego_xyz, ego_feat, xyz, feat, R, t, valid):
        return self.model.forward_ego(ego_xyz, ego_feat, xyz, feat, R, t, valid)


def example_inputs(model: CoopPerception, B: int, device, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    pts = torch.randn(B, 4, 2048, 4, device=device) * 10
    ego_xyz, ego_f, mx, mf = model.make_messages(pts)
    b = random_batch(B, 3, mx.shape[2], mx.shape[3], [i % 4 for i in range(B)], device=device)
    return tuple(x.to(dtype) if x.is_floating_point() else x
                 for x in (ego_xyz, ego_f, mx, mf, b.R, b.t, b.valid))


def export_and_rewrite(model: CoopPerception, inputs, dynamic_batch: bool = True):
    model.pack_impl, model.attn_impl = "eager", "sdpa"   # export the *vanilla* model
    wrapper = EgoInference(model).eval()
    ds = None
    if dynamic_batch:
        B = torch.export.Dim("B", min=1, max=64)
        ds = tuple({0: B} for _ in inputs)
    ep = torch.export.export(wrapper, inputs, dynamic_shapes=ds)
    gm = ep.module()
    before = count_ops(gm)
    graph_before = str(gm.graph)
    stats = fuse_transform_pack(gm)
    return ep, gm, before, graph_before, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/export")
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = CoopPerception().to(a.device).eval()
    if a.ckpt:
        model.load_state_dict(torch.load(a.ckpt, map_location=a.device)["model"])
    inputs = example_inputs(model, 2, a.device)
    with torch.no_grad():
        ref = EgoInference(model)(*inputs)
        ep, gm, before, graph_before, stats = export_and_rewrite(model, inputs)
        out = gm(*inputs)
        other = example_inputs(model, 5, a.device, seed=1)      # different batch size
        out5, ref5 = gm(*other), EgoInference(model)(*other)
    after = count_ops(gm)
    report = {
        "rewrites": stats,
        "node_count_before": sum(before.values()),
        "node_count_after": sum(after.values()),
        "ops_removed": {k: v - after.get(k, 0) for k, v in before.items() if v != after.get(k, 0)},
        "ops_added": {k: v for k, v in after.items() if k not in before},
        "max_abs_err_B2": (out - ref).abs().max().item(),
        "max_abs_err_B5": (out5 - ref5).abs().max().item(),
        "range_constraints": {str(k): str(v) for k, v in ep.range_constraints.items()},
        "device": a.device,
    }
    open(f"{a.out}/graph_before.txt", "w").write(graph_before)
    open(f"{a.out}/graph_after.txt", "w").write(str(gm.graph))
    open(f"{a.out}/exported_program.txt", "w").write(str(ep))
    json.dump(report, open(f"{a.out}/export_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
