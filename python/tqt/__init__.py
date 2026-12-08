"""TQT - table-free trellis quantization: reference package.

Modules:
  spec        bit-exact TQT-c2 decode specification (the Lean files in lean/ state the same definitions)
  viterbi     1024-state tail-biting Viterbi encoder / vectorized decoder (TQT-c2, kv = 3, 4, 5)
  kv_codec    TQT-KV page codec, LSA-32 page residuals, Hadamard-dual attention reference
  kv_seal_r2  TQT-KV 64-token open-block sealing: FP16 staging, per-block mean centering, FP16 sink, rewind hydration
  rebalance   QI1 invertible weight rebalancing transforms (synthetic and 5-layer real-weight scope; see its docstring)
  tier_policy SSD-endurance tiering controller for parked KV pages
"""
from __future__ import annotations

from . import kv_codec, kv_seal_r2, rebalance, spec, tier_policy, viterbi

__all__ = ["spec", "viterbi", "kv_codec", "kv_seal_r2", "rebalance", "tier_policy"]
__version__ = "0.2.0-rc1"
