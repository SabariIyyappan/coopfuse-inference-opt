"""Evaluate a checkpoint on the test split.

Accuracy questions this answers:
  1. Does cooperation help?  coop vs ego-only checkpoints; coop with neighbors capped at 0..3.
  2. Do the optimizations preserve accuracy?  Same checkpoint, ego-side path run with every
     (pack_impl, attn_impl) combination [+ torch.compile]; IoU must be identical and the logits
     must match the vanilla path within tolerance.

    python -m coopfuse.eval --data cache/v2xsim --ckpt runs/coop/best.pt --out results/eval_coop.json
"""
from __future__ import annotations

import argparse
import json

import torch

from coopfuse.data.v2xsim import V2XSimCoop
from coopfuse.models.pipeline import CoopPerception
from coopfuse.train import IoUMeter, to_dev


@torch.no_grad()
def run(model, loader, dev, pack="eager", attn="sdpa", compiled=False, dtype=torch.float32):
    model.pack_impl, model.attn_impl = pack, attn
    fwd = torch.compile(model.forward_ego, dynamic=False) if compiled else model.forward_ego
    meter, logits_all = IoUMeter(), []
    for b in loader:
        b = to_dev(b, dev)
        ego_xyz, ego_f, mx, mf = model.make_messages(b["points"].to(dtype), b["fps1"], b["fps2"])
        P = mx.shape[2]
        valid = b["agent_valid"][:, :, None].expand(-1, -1, P).contiguous()
        logits = fwd(ego_xyz, ego_f, mx, mf, b["R"].to(dtype), b["t"].to(dtype), valid)
        meter.update(logits, b["label"])
        logits_all.append(logits.float().cpu())
    return meter.result(), torch.cat(logits_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--bs", type=int, default=1, help="drop_last=False; B=1 avoids recompiles on the tail")
    ap.add_argument("--impls", action="store_true", help="also check every optimized impl")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=dev)
    model = CoopPerception(cooperative=not ck["args"].get("ego_only", False)).to(dev).eval()
    model.load_state_dict(ck["model"])
    report = {"ckpt": a.ckpt, "split": a.split, "by_max_neighbors": {}}

    for k in range(4):  # cap neighbors at test time: how does accuracy scale with cooperation?
        ds = V2XSimCoop(a.data, a.split, max_neighbors=k)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=2)
        report["by_max_neighbors"][k], ref_logits = run(model, dl, dev)
        print(f"max_neighbors={k}: {report['by_max_neighbors'][k]}")

    if a.impls:
        ds = V2XSimCoop(a.data, a.split)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, num_workers=2)
        ref_metrics, ref = run(model, dl, dev)
        report["impl_parity"] = {}
        combos = [("eager", "manual", False), ("triton_pack", "sdpa", False),
                  ("triton_kv", "sdpa", False), ("triton_kv", "flex", False),
                  ("eager", "sdpa", True), ("triton_kv", "flex", True)]
        for pack, attn, comp in combos:
            if pack != "eager" and dev.type != "cuda":
                continue
            torch._dynamo.reset()
            m, logits = run(model, dl, dev, pack, attn, comp)
            name = f"{pack}+{attn}{'+compile' if comp else ''}"
            report["impl_parity"][name] = {
                **m, "iou_delta": m["iou"] - ref_metrics["iou"],
                "max_abs_logit_err": (logits - ref).abs().max().item()}
            print(name, report["impl_parity"][name])
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
