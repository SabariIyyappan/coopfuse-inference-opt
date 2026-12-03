import os

# Correctness tests: one fixed Triton config per kernel (no autotune sweep). Must be set before
# coopfuse.kernels is imported; conftest.py is loaded before any test module.
os.environ.setdefault("COOPFUSE_TRITON_AUTOTUNE", "0")
