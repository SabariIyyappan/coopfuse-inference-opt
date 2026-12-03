# CoopFuse — cooperative-perception inference, optimized

A PyTorch cooperative-perception **inference pipeline** for connected vehicles, plus a measured
GPU optimization study of its ego-side fusion path.

* **Pipeline**: each vehicle encodes its LiDAR with a Point Transformer (COOPERNAUT-style:
  2048 pts → 512 → 128 keypoints) and broadcasts a 128-keypoint message. The ego transforms the
  messages of **up to 3 connected vehicles** into its own frame (`p_ego = R·p + t`), fuses them
  with Point-Transformer / cross-vehicle attention, and predicts a BEV vehicle-occupancy map.
  Trained and evaluated on **V2X-Sim 2.0** (recorded CARLA multi-vehicle LiDAR).
* **Optimization**: variable numbers of neighbors handled with **padded tensors + attention
  masks** so the deployed path has static shapes. On top of that: `torch.compile`, **FlexAttention**
  block masks that skip absent neighbors, a **Triton** kernel that fuses the coordinate transform
  with feature packing (and optionally the attention K/V projection), registration as a
  `torch.library` custom op, a **torch.export** graph-rewrite pass that swaps the vanilla
  subgraph for the fused op, CUDA Graphs, and an optional Torch-TensorRT deployment.

```
neighbor vehicle (x3)                         ego vehicle
LiDAR ─▶ PointEncoder ─▶ 128 kp × (xyz,128) ─┐
                                              ▼
ego LiDAR ─▶ PointEncoder ─▶ 512 dense pts   pad to K=3 + validity mask
                     │                        ▼
                     │        transform + pack (+ K/V proj)   ◀── Triton fused kernel / custom op
                     ▼                        ▼
            cross-vehicle attention (masked)  ◀── SDPA vs FlexAttention block-sparse
                     ▼
            local Point-Transformer on kNN in ego frame
                     ▼
            BEV scatter → dilated conv head → vehicle occupancy (IoU)
```

## Layout
| Path | What |
|---|---|
| `coopfuse/geometry/se3.py` | pose algebra; `T_ego_n = inv(T_world_ego) · T_world_n` |
| `coopfuse/data/batch.py` | the padded `[B, K+1, P, *]` + `valid` contract every impl consumes |
| `coopfuse/data/v2xsim.py` | V2X-Sim (nuScenes JSON) reader, voxel pooling, FPS cache, BEV labels |
| `coopfuse/models/` | Point Transformer, encoder, aggregator (3 attention backends), BEV head |
| `coopfuse/impls/transform_pack.py` | vanilla baselines (naive variable-K, padded eager) |
| `coopfuse/kernels/` | Triton kernels + `torch.library` custom ops (`register_fake`, `opcheck`-clean) |
| `coopfuse/graph/` | `torch.export` + FX rewrite pass (vanilla subgraph → fused op) |
| `coopfuse/bench/` | benchmark harness, grid, recompile study, profiler/NVTX |
| `coopfuse/deploy/trt.py` | optional Torch-TensorRT deployment |
| `notebooks/colab.ipynb` | runs every GPU step in order |
| `docs/REPORT.md` | results, analysis, negative results |

## Run
```bash
# Mac / any CPU: everything except Triton + timing
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest                     # CPU tests; GPU tests auto-skip
.venv/bin/python -m coopfuse.graph.export --device cpu --out /tmp/export
```
GPU (Colab): open `notebooks/colab.ipynb`. It runs these steps in order:
1. GPU tests
2. V2X-Sim preprocessing
3. coop and ego-only training
4. accuracy and implementation-parity eval
5. recompile study
6. export pass
7. benchmark grid
8. profiling (torch.profiler + Nsight Systems)
9. Torch-TensorRT

## Measurement protocol
Every speedup is reported against **both** vanilla eager PyTorch and `torch.compile`, under the same conditions:
- same GPU, dtype and shapes
- CUDA-event timing: 100 warmup, 3×400 timed iterations, p50/p95
- cold compile/autotune time reported separately
- numerical parity asserted

Every JSON in `results/` records the GPU, driver, torch/triton/CUDA versions and git SHA. Operator-level and full-model numbers are kept separate.

## Results
See `docs/REPORT.md`. Tables are filled only from `results/*.json`.
