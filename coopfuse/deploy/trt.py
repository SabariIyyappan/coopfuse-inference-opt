"""(Stretch) Deploy the ego-side model with Torch-TensorRT.

Flow, mirroring an NVIDIA deployment stack:
  torch.export (vanilla model)  ->  fusion pass (coopfuse ops)  ->  re-export  ->
  torch_tensorrt.dynamo.compile: supported aten subgraphs become TensorRT engines; the custom
  coopfuse op is kept in PyTorch via torch_executed_ops (a mixed TRT + PyTorch graph). Turning
  the Triton kernel into a TensorRT plugin is the natural next step and is reported as such.

    python -m coopfuse.deploy.trt --out results/trt.json
"""
from __future__ import annotations

import argparse
import json

import torch

from coopfuse.bench.harness import benchmark, environment
from coopfuse.graph.export import EgoInference, example_inputs, export_and_rewrite
from coopfuse.models.pipeline import CoopPerception


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default="results/trt.json")
    a = ap.parse_args()
    import torch_tensorrt  # noqa: F401  (pip install torch-tensorrt matching your torch)

    model = CoopPerception().cuda().eval()
    inputs = example_inputs(model, a.B, "cuda")
    report = {"environment": environment(), "B": a.B, "fp16": a.fp16, "variants": {}}
    with torch.no_grad():
        ref = EgoInference(model)(*inputs)
        report["variants"]["eager_vanilla"] = benchmark(lambda: EgoInference(model)(*inputs))

        _, gm, _, _, stats = export_and_rewrite(model, inputs, dynamic_batch=False)
        ep_fused = torch.export.export(gm, inputs)
        prec = {torch.float16, torch.float32} if a.fp16 else {torch.float32}
        for name, ep, keep in [
            ("trt_vanilla", torch.export.export(EgoInference(model), inputs), set()),
            ("trt_with_fused_op", ep_fused, {"torch.ops.coopfuse.transform_pack_kv.default"}),
        ]:
            try:
                trt_mod = torch_tensorrt.dynamo.compile(
                    ep, inputs=list(inputs), enabled_precisions=prec, min_block_size=3,
                    torch_executed_ops=keep)
                out = trt_mod(*inputs)
                r = benchmark(lambda: trt_mod(*inputs))
                r["max_abs_err_vs_eager"] = (out.float() - ref.float()).abs().max().item()
                report["variants"][name] = r
            except Exception as e:  # noqa: BLE001 - report coverage gaps instead of crashing
                report["variants"][name] = {"error": f"{type(e).__name__}: {e}"[:2000]}
            print(name, {k: v for k, v in report["variants"][name].items()
                         if k in ("p50_us", "p95_us", "max_abs_err_vs_eager", "error")})
    report["fusion_pass"] = stats
    json.dump(report, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
