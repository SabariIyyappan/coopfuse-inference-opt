"""Opt-in NVTX stage ranges (visible in Nsight Systems). No-ops unless enabled, on CPU, or while
torch.compile is tracing (so they never cause graph breaks or show up in compiled graphs)."""
from __future__ import annotations

import contextlib

import torch

ENABLED = False


@contextlib.contextmanager
def nvtx(name: str):
    on = ENABLED and torch.cuda.is_available() and not torch.compiler.is_compiling()
    if on:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if on:
            torch.cuda.nvtx.range_pop()
