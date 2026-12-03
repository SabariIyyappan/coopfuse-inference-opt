"""Recompilation study: variable-K (naive) vs padded K=3 + masks under torch.compile.

Replays a realistic sequence of active-neighbor counts through the ego-side model and records,
per compile strategy: number of Dynamo graphs compiled, cumulative compile time, which calls
triggered recompiles, and steady-state latency per K.

    TORCH_LOGS=recompiles,graph_breaks python -m coopfuse.bench.recompile_study \
        --out results/recompile_<gpu>.json 2> results/recompile_<gpu>.log

Variants
  varlen_*  : only present agents are passed -> tensor dim A = 1 + K_active changes per frame
  padded_*  : always A = 4 with a validity mask -> fixed shapes
for dynamic in {False (specialize), None (automatic dynamic), True (all dims symbolic)}.

Known findings (see REPORT.md): even dynamic=True recompiles for variable K because
  (1) Dynamo specializes dims of size 0/1 -> K=0 (A=1) always gets its own graph;
  (2) with B=1, x[:, :A].contiguous() is a no-op (size-1 dim strides are ignored by the
      contiguity check), so the sliced stride leaks into a stride guard that later fails.
Padding to a fixed A removes both causes.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch._dynamo

from coopfuse.bench.harness import benchmark, environment
from coopfuse.data.batch import random_batch
from coopfuse.models.pipeline import CoopPerception

SEQ = [0, 3, 1, 2, 3, 0, 1, 2, 3, 3, 1, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    dev = a.device
    torch._dynamo.config.cache_size_limit = 64
    # compile-time comparison must not be flattered by Inductor's on-disk graph cache
    # (e.g. padded_* would reuse the A=4 graph already compiled by varlen_*)
    torch._inductor.config.fx_graph_cache = False

    model = CoopPerception().to(dev).eval()
    with torch.no_grad():
        ego_xyz, ego_f, mx, mf = model.make_messages(torch.randn(1, 4, 2048, 4, device=dev) * 10)
    P, F = mx.shape[2], mx.shape[3]
    frames = {}
    for k in range(4):
        b = random_batch(1, 3, P, F, k, device=dev, seed=k)
        padded = (ego_xyz, ego_f, mx, mf, b.R, b.t, b.valid)
        A = 1 + k
        varlen = (ego_xyz, ego_f, mx[:, :A].contiguous(), mf[:, :A].contiguous(),
                  b.R[:, :A].contiguous(), b.t[:, :A].contiguous(), b.valid[:, :A].contiguous())
        frames[k] = {"padded": padded, "varlen": varlen}

    report = {"environment": environment(), "sequence": SEQ, "variants": {}}
    for layout in ("varlen", "padded"):
        for dyn in (False, None, True):
            name = f"{layout}_dynamic={dyn}"
            torch._dynamo.reset()
            torch._dynamo.utils.counters.clear()
            fn = torch.compile(model.forward_ego, dynamic=dyn)
            calls = []
            with torch.no_grad():
                for k in SEQ:
                    g0 = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fn(*frames[k][layout])
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    dt = (time.perf_counter() - t0) * 1e3
                    g1 = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                    calls.append({"K": k, "wall_ms": round(dt, 2), "compiled_new_graph": g1 > g0})
                steady = {}
                if dev == "cuda":
                    for k in range(4):
                        r = benchmark(lambda: fn(*frames[k][layout]), warmup=20, iters=a.iters,
                                      repeats=1)
                        steady[k] = {key: r[key] for key in ("p50_us", "p95_us")}
            v = {
                "graphs_compiled": sum(c["compiled_new_graph"] for c in calls),
                "compile_wall_ms": round(sum(c["wall_ms"] for c in calls if c["compiled_new_graph"]), 1),
                "calls": calls,
                "steady_state_us": steady,
            }
            report["variants"][name] = v
            print(f"{name:28s} graphs={v['graphs_compiled']}  compile_ms={v['compile_wall_ms']:9.1f}  "
                  f"recompiled_on={[c['K'] for c in calls if c['compiled_new_graph']]}  "
                  f"steady={ {k: s['p50_us'] for k, s in steady.items()} }")
    if a.out:
        json.dump(report, open(a.out, "w"), indent=2)
        print("saved", a.out)


if __name__ == "__main__":
    main()
