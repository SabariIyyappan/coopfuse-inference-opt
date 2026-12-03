"""torch.library custom ops wrapping the Triton kernels.

Why a custom op instead of calling the Triton launcher directly from the model:
  * torch.compile / Dynamo treats the op as a single opaque node -> no graph break, and Inductor
    keeps fusing everything around it.
  * torch.export records it as `coopfuse.transform_pack.default` in the ExportedProgram, which
    is what a graph-rewrite pass (graph/passes.py) targets and what Torch-TensorRT can wrap as a
    plugin or run as a PyTorch fallback.
  * register_fake gives the compiler shape/dtype propagation without running the kernel.

On non-CUDA tensors (or without Triton) the ops fall back to the vanilla reference, so the
registration itself can be tested with torch.library.opcheck on a Mac.
"""
from __future__ import annotations

import torch
from torch import Tensor

from coopfuse.impls.transform_pack import transform_pack_eager, transform_pack_kv_eager
from coopfuse.kernels.triton_kernels import (
    HAS_TRITON,
    triton_transform_pack,
    triton_transform_pack_kv,
)


def _use_triton(x: Tensor) -> bool:
    return HAS_TRITON and x.is_cuda


@torch.library.custom_op("coopfuse::transform_pack", mutates_args=())
def transform_pack(xyz: Tensor, feat: Tensor, R: Tensor, t: Tensor, valid: Tensor) -> Tensor:
    if _use_triton(xyz):
        return triton_transform_pack(xyz, feat, R, t, valid)
    return transform_pack_eager(xyz, feat, R, t, valid)


@transform_pack.register_fake
def _(xyz, feat, R, t, valid):
    return feat.new_empty(*feat.shape[:-1], feat.shape[-1] + 3)


@torch.library.custom_op("coopfuse::transform_pack_kv", mutates_args=())
def transform_pack_kv(xyz: Tensor, feat: Tensor, R: Tensor, t: Tensor, valid: Tensor,
                      weight: Tensor, bias: Tensor | None) -> tuple[Tensor, Tensor]:
    if _use_triton(xyz):
        return triton_transform_pack_kv(xyz, feat, R, t, valid, weight, bias)
    kv, xyz_ego = transform_pack_kv_eager(xyz, feat, R, t, valid, weight, bias)
    return kv, xyz_ego.clone()  # custom-op outputs must not alias each other


@transform_pack_kv.register_fake
def _(xyz, feat, R, t, valid, weight, bias):
    return (feat.new_empty(*feat.shape[:-1], weight.shape[0]),
            feat.new_empty(*feat.shape[:-1], 3))


# The ops are inference-only on purpose (the deployed ego-side path). Training uses the
# vanilla autograd-friendly reference; parity tests guarantee both compute the same function.
