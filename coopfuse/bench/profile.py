"""Profile selected ego-side implementations.

1) torch.profiler (always available): chrome trace + top-kernel table per impl
    python -m coopfuse.bench.profile --impls eager_sdpa compile_flex_triton_kv --out results/profile
2) Nsight Systems timeline with NVTX stage ranges (Colab: install nsys .deb first):
    nsys profile -t cuda,nvtx,osrt --capture-range=cudaProfilerApi -o results/nsys_eager \
        python -m coopfuse.bench.profile --impls eager_sdpa --nsys
   --nsys wraps only the steady-state iterations in cudaProfilerStart/Stop.
"""
from __future__ import annotations

import argparse
import os

import torch
from torch.profiler import ProfilerActivity, profile

from coopfuse.bench import nvtx as nvtx_mod
from coopfuse.bench.run_grid import MODEL_IMPLS
from coopfuse.data.batch import random_batch
from coopfuse.models.pipeline import CoopPerception


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impls", nargs="+", default=["eager_sdpa", "compile_flex_triton_kv"])
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--K_active", type=int, default=1)
    ap.add_argument("--dtype", default="fp16", choices=["fp32", "fp16"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--nsys", action="store_true")
    ap.add_argument("--out", default="results/profile")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dtype = torch.float16 if a.dtype == "fp16" else torch.float32
    nvtx_mod.ENABLED = True

    model = CoopPerception().cuda().eval().to(dtype)
    with torch.no_grad():
        ego_xyz, ego_f, mx, mf = model.make_messages(
            (torch.randn(a.B, 4, 2048, 4, device="cuda") * 10).to(dtype))
    b = random_batch(a.B, 3, mx.shape[2], mx.shape[3], a.K_active, device="cuda", dtype=dtype)
    args = (ego_xyz, ego_f, mx, mf, b.R, b.t, b.valid)
    table = {n: (p, at, c) for n, p, at, c in MODEL_IMPLS}

    for name in a.impls:
        pack, attn, mode = table[name]
        torch._dynamo.reset()
        model.pack_impl, model.attn_impl = pack, attn
        fn = model.forward_ego if mode is None else torch.compile(model.forward_ego, dynamic=False, mode=mode)
        with torch.no_grad():
            for _ in range(30):  # compile + autotune + warmup outside the profiled window
                fn(*args)
            torch.cuda.synchronize()
            if a.nsys:
                torch.cuda.cudart().cudaProfilerStart()
                for _ in range(a.iters):
                    with nvtx_mod.nvtx(f"iter[{name}]"):
                        fn(*args)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                continue
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(a.iters):
                    fn(*args)
                torch.cuda.synchronize()
        tag = f"{name}_B{a.B}_K{a.K_active}_{a.dtype}"
        prof.export_chrome_trace(f"{a.out}/{tag}.trace.json")
        tbl = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
        open(f"{a.out}/{tag}.txt", "w").write(tbl)
        print(f"===== {tag}\n{tbl}")


if __name__ == "__main__":
    main()
