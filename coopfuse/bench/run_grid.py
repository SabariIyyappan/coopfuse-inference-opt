"""Benchmark grid: every implementation x K_active x P x B x dtype, two scopes.

  scope "op"    : the transform+pack (and +KV projection) operator alone
  scope "model" : the full deployed ego-side forward (aggregator + BEV head)

    python -m coopfuse.bench.run_grid --scope all --out results/bench_<gpu>.json
    python -m coopfuse.bench.run_grid --quick            # smoke run, a few configs
Compiled variants are compiled ONCE per (impl, B, P, dtype) and reused across K_active:
shapes are static under padding, so changing the number of active neighbors must not recompile
(the harness checks this via the Dynamo frame counter).
"""
from __future__ import annotations

import argparse
import itertools

import torch
import torch._dynamo

from coopfuse.bench.harness import analytic_hbm_bytes, benchmark, save
from coopfuse.data.batch import random_batch
from coopfuse.impls.transform_pack import transform_pack_eager, transform_pack_kv_eager
from coopfuse.kernels import ops
from coopfuse.models.pipeline import CoopPerception

torch._dynamo.config.cache_size_limit = 64
DT = {"fp32": torch.float32, "fp16": torch.float16}


# ----------------------------------------------------------------------------- operator scope
def naive_varlen(xyz, feat, R, t, valid):
    """Variable-K: loop over samples and only the neighbor slots actually present."""
    outs = []
    for b in range(xyz.shape[0]):
        n = int(valid[b, 1:].any(-1).sum())          # host sync: the price of dynamic K
        for a in range(1 + n):
            outs.append(torch.cat([xyz[b, a] @ R[b, a].T + t[b, a], feat[b, a]], -1))
    return torch.cat(outs, 0)


def naive_varlen_kv(xyz, feat, R, t, valid, W, bias):
    return torch.nn.functional.linear(naive_varlen(xyz, feat, R, t, valid), W, bias)


def op_impls():
    """name -> (factory(W, bias) -> fn(batch tuple), uses_kv)."""
    c = lambda f, mode=None: torch.compile(f, dynamic=False, mode=mode)  # noqa: E731
    return {
        # pack only
        "naive_varlen": (lambda W, b: naive_varlen, False),
        "eager": (lambda W, b: transform_pack_eager, False),
        "compile": (lambda W, b: c(transform_pack_eager), False),
        "compile_cudagraphs": (lambda W, b: c(transform_pack_eager, "reduce-overhead"), False),
        "triton": (lambda W, b: ops.transform_pack, False),
        "triton_cudagraphs": (lambda W, b: c(lambda *a: ops.transform_pack(*a), "reduce-overhead"), False),
        # pack + KV projection
        "naive_varlen+linear": (lambda W, b: (lambda *a: naive_varlen_kv(*a, W, b)), True),
        "eager+linear": (lambda W, b: (lambda *a: transform_pack_kv_eager(*a, W, b)), True),
        "compile+linear": (lambda W, b: c(lambda *a: transform_pack_kv_eager(*a, W, b)), True),
        "compile+linear_cudagraphs": (lambda W, b: c(lambda *a: transform_pack_kv_eager(*a, W, b), "reduce-overhead"), True),
        "triton+linear": (lambda W, b: (lambda *a: torch.nn.functional.linear(ops.transform_pack(*a), W, b)), True),
        "triton_kv": (lambda W, b: (lambda *a: ops.transform_pack_kv(*a, W, b)), True),
        "triton_kv_cudagraphs": (lambda W, b: c(lambda *a: ops.transform_pack_kv(*a, W, b), "reduce-overhead"), True),
    }


def run_op_scope(dtypes, batches, points, F, N, actives, kw, only=None):
    results = []
    impls = op_impls()
    for dname, B, P in itertools.product(dtypes, batches, points):
        dtype = DT[dname]
        W = (torch.randn(N, F + 3, device="cuda") / (F + 3) ** 0.5).to(dtype)
        bias = torch.zeros(N, device="cuda", dtype=dtype)
        hbm = analytic_hbm_bytes(B, 4, P, F, torch.finfo(dtype).bits // 8, N)
        for name, (factory, uses_kv) in impls.items():
            if only and name not in only:
                continue
            torch._dynamo.reset()
            fn = factory(W, bias)
            frames0 = None
            for act in actives:
                batch = random_batch(B, 3, P, F, act, device="cuda", dtype=dtype, seed=act)
                args = batch.as_tuple()
                r = benchmark(lambda: fn(*args), **kw)
                frames = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                frames0 = frames if frames0 is None else frames0
                r.update(scope="op", impl=name, dtype=dname, B=B, P=P, F=F, N=N if uses_kv else None,
                         K_active=act, new_graphs_since_first_K=frames - frames0)
                results.append(r)
                print(f"[op] {name:28s} {dname} B={B} P={P} K={act}  p50={r['p50_us']:8.1f}us "
                      f"p95={r['p95_us']:8.1f}us allocs={r['allocations']} kernels={r['cuda_kernels']}")
        results.append({"scope": "op_analytic_hbm_bytes", "dtype": dname, "B": B, "P": P, **hbm})
    return results


# ----------------------------------------------------------------------------- model scope
MODEL_IMPLS = [  # name, pack_impl, attn_impl, compile mode (None = eager)
    ("eager_manual", "eager", "manual", None),
    ("eager_sdpa", "eager", "sdpa", None),              # <- the vanilla baseline
    ("eager_flex", "eager", "flex", None),
    ("eager_sdpa_triton_kv", "triton_kv", "sdpa", None),
    ("compile_sdpa", "eager", "sdpa", "default"),
    ("compile_flex", "eager", "flex", "default"),
    ("compile_flex_triton_pack", "triton_pack", "flex", "default"),
    ("compile_flex_triton_kv", "triton_kv", "flex", "default"),
    ("compile_sdpa_cudagraphs", "eager", "sdpa", "reduce-overhead"),
    ("compile_flex_triton_kv_cudagraphs", "triton_kv", "flex", "reduce-overhead"),
]


def run_model_scope(dtypes, batches, actives, kw, ckpt=None, only=None):
    results = []
    model = CoopPerception().cuda().eval()
    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location="cuda")["model"])
    for dname, B in itertools.product(dtypes, batches):
        dtype = DT[dname]
        m = model.to(dtype)
        with torch.no_grad():
            pts = (torch.randn(B, 4, 2048, 4, device="cuda") * 10).to(dtype)
            ego_xyz, ego_f, mx, mf = m.make_messages(pts)
        for name, pack, attn, mode in MODEL_IMPLS:
            if only and name not in only:
                continue
            torch._dynamo.reset()
            m.pack_impl, m.attn_impl = pack, attn
            fn = m.forward_ego if mode is None else torch.compile(m.forward_ego, dynamic=False, mode=mode)
            frames0 = None
            for act in actives:
                b = random_batch(B, 3, mx.shape[2], mx.shape[3], act, device="cuda", dtype=dtype, seed=act)
                args = (ego_xyz, ego_f, mx, mf, b.R, b.t, b.valid)
                r = benchmark(lambda: fn(*args), **kw)
                frames = torch._dynamo.utils.counters["stats"]["unique_graphs"]
                frames0 = frames if frames0 is None else frames0
                r.update(scope="model", impl=name, pack_impl=pack, attn_impl=attn, compile=mode,
                         dtype=dname, B=B, P=mx.shape[2], K_active=act,
                         new_graphs_since_first_K=frames - frames0)
                results.append(r)
                print(f"[model] {name:36s} {dname} B={B} K={act} p50={r['p50_us']:9.1f}us "
                      f"p95={r['p95_us']:9.1f}us allocs={r['allocations']} kernels={r['cuda_kernels']}")
        model.float()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["op", "model", "all"], default="all")
    ap.add_argument("--dtypes", nargs="+", default=["fp32", "fp16"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--points", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--F", type=int, default=128)
    ap.add_argument("--N", type=int, default=256, help="KV projection width (2*d)")
    ap.add_argument("--actives", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these impl names")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "benchmarks require a CUDA GPU (run on Colab)"
    if a.quick:
        a.dtypes, a.batches, a.points, a.actives = ["fp32"], [1], [128], [0, 3]
        a.warmup, a.iters, a.repeats = 10, 50, 1
    kw = dict(warmup=a.warmup, iters=a.iters, repeats=a.repeats)
    res = []
    if a.scope in ("op", "all"):
        res += run_op_scope(a.dtypes, a.batches, a.points, a.F, a.N, a.actives, kw, a.only)
    if a.scope in ("model", "all"):
        res += run_model_scope(a.dtypes, a.batches, a.actives, kw, a.ckpt, a.only)
    if a.out:
        save(res, a.out, vars(a))
        print("saved", a.out)


if __name__ == "__main__":
    main()
