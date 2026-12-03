# CoopFuse — results & analysis

> Fill every `TBD` from a file in `results/`. Cite the file next to each table.
> Hardware for all final numbers: `TBD (GPU, driver, torch, triton, CUDA, git sha)`.

## 1. Pipeline accuracy (V2X-Sim 2.0 test scenes) — `results/eval_*.json`
| Model | Max neighbors at test | Vehicle IoU | Occluded-vehicle recall |
|---|---|---|---|
| ego-only | 0 | TBD | TBD |
| cooperative | 0 | TBD | TBD |
| cooperative | 1 | TBD | TBD |
| cooperative | 2 | TBD | TBD |
| cooperative | 3 | TBD | TBD |

"3 vehicles" = ego + up to 3 connected vehicles within 70 m (RSU excluded).
Occluded vehicle = fewer than 10 ego LiDAR returns inside its box.

## 2. Optimizations preserve accuracy — `eval_coop_*.json → impl_parity`
| Ego-side path | IoU delta vs vanilla | max abs logit error |
|---|---|---|
| eager + manual attention | TBD | TBD |
| triton_pack + SDPA | TBD | TBD |
| triton_kv + SDPA | TBD | TBD |
| triton_kv + FlexAttention | TBD | TBD |
| torch.compile (eager pack + SDPA) | TBD | TBD |
| torch.compile (triton_kv + FlexAttention) | TBD | TBD |

## 3. Padding + masks vs variable K under torch.compile — `recompile_*.json/.log`
Sequence of active neighbors: 0,3,1,2,3,0,1,2,3,3,1,0.

| Variant | Graphs compiled | Total compile time | Recompiled on K= |
|---|---|---|---|
| variable-K, dynamic=False | TBD | TBD | TBD |
| variable-K, dynamic=None | TBD | TBD | TBD |
| variable-K, dynamic=True | TBD | TBD | TBD |
| padded + mask (any) | TBD | TBD | TBD |

Why even `dynamic=True` recompiles (verified on CPU, re-confirm on GPU logs):
1. Dynamo always specializes dimensions of size 0/1, so K=0 (A=1) gets its own graph.
   Guard: `tensor 'R' size mismatch at index 1. expected 1, actual 4`.
2. With B=1, `x[:, :A].contiguous()` is a no-op. A size-1 dimension's stride is ignored by the
   contiguity check, so the slice keeps its parent's stride. That stride then reaches the guard
   `xyz.stride()[0] == 384*xyz.size()[1]`, which fails on the next K.

Padding to a fixed A = 4 removes both causes: one graph, no guard churn, and it makes CUDA Graphs possible.

## 4. Operator: transform + pack (+ K/V projection) — `bench_*.json` (scope = op)
Shape: P = 128 keypoints/agent, F = 128, A = 4, N = 256 (K/V).

| Impl | B=1 p50 (µs) | B=8 p50 (µs) | allocs / call | kernels / call | vs eager | vs compile |
|---|---|---|---|---|---|---|
| naive variable-K | TBD | TBD | TBD | TBD | TBD | TBD |
| eager (vanilla, padded) | TBD | TBD | TBD | TBD | 1.00× | TBD |
| torch.compile | TBD | TBD | TBD | TBD | TBD | 1.00× |
| Triton fused pack | TBD | TBD | TBD | TBD | TBD | TBD |
| eager pack + linear | TBD | TBD | TBD | TBD | 1.00× | TBD |
| compile pack + linear | TBD | TBD | TBD | TBD | TBD | 1.00× |
| Triton pack → nn.Linear | TBD | TBD | TBD | TBD | TBD | TBD |
| **Triton fused pack+KV** | TBD | TBD | TBD | TBD | TBD | TBD |
| + CUDA Graphs variants | TBD | TBD | 0 (static pool) | TBD | TBD | TBD |

Analytic minimum HBM traffic per call (`op_analytic_hbm_bytes`):
- eager pack: TBD
- fused pack: TBD
- eager pack+KV: TBD
- fused pack+KV: TBD

## 5. Full ego-side forward — `bench_*.json` (scope = model)
| Impl | K_active=0 | 1 | 2 | 3 | allocs | kernels |
|---|---|---|---|---|---|---|
| eager_sdpa (vanilla) | TBD | | | | | |
| compile_sdpa | TBD | | | | | |
| compile_flex | TBD | | | | | |
| compile_flex_triton_kv | TBD | | | | | |
| compile_flex_triton_kv_cudagraphs | TBD | | | | | |

Expected: FlexAttention latency drops as K_active falls (absent neighbor = skipped 128-key block). Dense SDPA stays flat.

## 6. Where the time goes — `profile_*/`, `nsys_*`
Fill in:
- the top kernels per implementation
- launch gaps visible in the Nsight Systems timeline at B=1 (eager)
- what CUDA Graphs removes

## 7. Negative / neutral results (keep these — they are the most interview-relevant)
Fill in, for example:
- Triton vs Inductor on the plain pack
- Where padding loses to variable-K (compute on absent neighbors at K_active=0)
- Whether FlexAttention's per-call BlockMask construction ate its gain at B=1

## 8. Resume bullets (written from the numbers above)
- TBD (bullet 1)
- TBD (bullet 2)
