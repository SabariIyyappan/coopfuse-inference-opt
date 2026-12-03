"""Benchmark harness: one function, one protocol, every number reproducible.

Protocol per configuration:
  1. cold call (includes torch.compile / Triton autotune) timed separately -> `cold_ms`
  2. `warmup` steady-state calls (not recorded)
  3. `repeats` x `iters` calls, each bracketed by CUDA events -> per-call latency samples.
     Events are recorded on the stream, so the interval includes GPU idle gaps caused by slow
     CPU-side launching: launch-bound code is NOT flattered.
  4. allocator stats for one call: # caching-allocator allocations + peak bytes above baseline
  5. torch.profiler kernel-launch count for one call
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import datetime, timezone

import torch


def environment() -> dict:
    env = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import triton
        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env.update(gpu=p.name, sm=f"{p.major}.{p.minor}", sms=p.multi_processor_count,
                   gpu_mem_gb=round(p.total_memory / 2**30, 1), driver=_driver())
    try:
        env["git_sha"] = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                                 text=True, stderr=subprocess.DEVNULL).strip()
        env["git_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"],
                                                        text=True).strip())
    except Exception:  # noqa: BLE001 - not a git checkout
        env["git_sha"] = None
    return env


def _driver():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    i = min(len(s) - 1, max(0, round(q / 100 * (len(s) - 1))))
    return s[i]


def count_kernels(fn) -> int:
    from torch.profiler import ProfilerActivity, profile
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    n = 0
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            n += 1
    return n


def alloc_stats(fn) -> dict:
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    after = torch.cuda.memory_stats()
    stats = {
        "allocations": after["allocation.all.allocated"] - before["allocation.all.allocated"],
        "alloc_bytes": after["allocated_bytes.all.allocated"] - before["allocated_bytes.all.allocated"],
        "peak_bytes_above_base": torch.cuda.max_memory_allocated() - base,
    }
    del out
    return stats


@torch.no_grad()
def benchmark(fn, *, warmup: int = 100, iters: int = 400, repeats: int = 3) -> dict:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1e3

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples, rep_medians = [], []
    for _ in range(repeats):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            starts[i].record()
            fn()
            ends[i].record()
        torch.cuda.synchronize()
        rep = [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]  # microseconds
        rep_medians.append(_pct(rep, 50))
        samples += rep

    res = {
        "cold_ms": round(cold_ms, 2),
        "mean_us": round(sum(samples) / len(samples), 2),
        "p50_us": round(_pct(samples, 50), 2),
        "p95_us": round(_pct(samples, 95), 2),
        "min_us": round(min(samples), 2),
        "repeat_p50_us": [round(x, 2) for x in rep_medians],
        "n": len(samples),
    }
    res.update(alloc_stats(fn))
    res["cuda_kernels"] = count_kernels(fn)
    return res


def analytic_hbm_bytes(B, A, P, F, elt: int, N: int | None = None) -> dict:
    """Minimum HBM traffic (bytes) implied by each implementation's dataflow.

    eager pack: matmul(r xyz, w tmp1) -> add(r tmp1, w tmp2) -> cat(r tmp2 + feat, w packed)
                -> mask-mul(r packed + valid, w out)
    fused pack: r xyz + feat + valid, w out
    +KV (N outputs): unfused adds r packed + W, w kv;  fused-kv reads xyz/feat/valid/W, w kv + xyz
    """
    rows = B * A * P
    xyz, feat, valid, packed = rows * 3 * elt, rows * F * elt, rows, rows * (F + 3) * elt
    eager = (xyz + xyz) + (xyz + xyz) + (xyz + feat + packed) + (packed + valid + packed)
    fused = xyz + feat + valid + packed
    out = {"eager_pack": eager, "fused_pack": fused}
    if N:
        W, kv = N * (F + 3) * elt, rows * N * elt
        out["eager_pack_kv"] = eager + packed + W + kv
        out["triton_pack_then_linear"] = fused + packed + W + kv
        out["fused_pack_kv"] = xyz + feat + valid + W + kv + xyz
    return out


def save(results: list[dict], path: str, config: dict):
    payload = {"environment": environment(), "config": config, "results": results}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload
