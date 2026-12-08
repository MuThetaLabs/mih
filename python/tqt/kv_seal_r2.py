"""TQT-KV with 64-token open-block sealing: a NumPy host reference of `csrc/kv_tqt_seal_r2.cu`.

The device kernels keep, per attention layer and per K / V plane:

* the sealed pool: every completed 64-token block, TQT-coded (`tqt_kv4`: 68 B per 256-dim head, `tqt_kv5`: 84 B) after
  subtracting the block's per-channel mean `mu` (one FP16 row per block and head: `k_mu` / `v_mu`);
* a 192-row FP16 stage: rows `pos & 127` hold the open block and the one before it (double-buffered), rows `128 + pos`
  hold cells 0..63 for ever (the lossless FP16 attention sink, after StreamingLLM);
* a 4-int control block: `sealed_end` (cells below it read the sealed pool, cells at or above it the stage) and, per
  stage half, the 64-token block whose rows that half holds.

The open-block sealing follows SealKV (Yang et al., arXiv:2612.02036): tokens stay exact in FP16 until their 64-token
block completes, and the whole block is then coded at once (one Viterbi pass per 64 tokens instead of one per token).

This module mirrors the device semantics (which cell is read from where, when a block is sealed, how a rewind re-reads
a partial block) so that they can be tested on a CPU.  The codec is pluggable: `viterbi_codec(kv)` runs the real
tail-biting Viterbi encoder (`tqt.viterbi`), `scalar_codec()` is a fast stand-in for tests of the bookkeeping alone.
Values are in the rotated domain (`tqt.kv_codec.rot128_forward_lane_f32`), as on the device.  The reference does not
claim bit-exact parity with the GPU Viterbi encoder; `decode_rows_clamped` is bit-exact with the GPU decoder.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np

from . import viterbi

HEAD_DIM = 256
STAGE_BLOCK = 64                    # tokens per sealed block
STAGE_ROWS = 128                    # two 64-row halves (open block + the one before)
SINK_ROWS = 64                      # cells 0..63 kept in FP16 for ever
STAGE_TOTAL_ROWS = STAGE_ROWS + SINK_ROWS
CTL_INTS = 4                        # [sealed_end, tag of half 0, tag of half 1, reserved]
CTL_TAG0 = 1
NO_BLOCK = -1
CLAMP_MAX_F16 = 0x7BFF              # TQT-CLAMP-1

Codec = Callable[[np.ndarray], np.ndarray]


def bytes_per_head(kv: int, head_dim: int = HEAD_DIM) -> int:
    """68 B (kv = 4, 2.125 bpw) or 84 B (kv = 5, 2.625 bpw) per 256-dim head."""
    return (head_dim // 128) * (8 * int(kv) + 2)


def clamp_scale_bits(h: int) -> int:
    """TQT-CLAMP-1 as the device applies it on decode: any |scale| bit pattern above 0x7BFF reads as 0x7BFF."""
    h = int(h) & 0xFFFF
    return CLAMP_MAX_F16 if (h & 0x7FFF) > CLAMP_MAX_F16 else h


def decode_rows_clamped(codes: np.ndarray, scales_u16: np.ndarray, kv: int) -> np.ndarray:
    """Decode `[N, 8*kv]` codes with `[N]` FP16 scale bits in the rotated domain, scales clamped as on the device."""
    s = np.array([clamp_scale_bits(x) for x in np.asarray(scales_u16, dtype=np.uint16).reshape(-1)], dtype=np.uint16)
    return viterbi.decode_blocks_c2(codes, s, kv, rot=False)


def f16(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16)


def viterbi_codec(kv: int, n_cand: int = 1) -> Codec:
    """The real codec: `[N, 256]` rotated residuals -> their TQT decode (two 128-dim blocks per row)."""
    def run(res: np.ndarray) -> np.ndarray:
        r = np.ascontiguousarray(res, dtype=np.float32).reshape(-1, 128)
        _, _, w_hat = viterbi.encode_blocks_c2(r, kv=kv, n_cand=n_cand, rot=False)
        return w_hat.reshape(res.shape).astype(np.float32)
    return run


def scalar_codec(step: float = 1.0 / 16.0) -> Codec:
    """A fast lossy stand-in (round to a grid) for tests of the sealing bookkeeping."""
    def run(res: np.ndarray) -> np.ndarray:
        return (np.round(np.asarray(res, dtype=np.float32) / step) * step).astype(np.float32)
    return run


class TqtKvStagedLayer:
    """One attention layer's TQT-KV state (K and V planes) with the device's sealing, staging and rewind rules."""

    def __init__(self, n_head_kv: int = 1, max_cells: int = 512, codec: Optional[Codec] = None, center: bool = True):
        if max_cells % STAGE_BLOCK:
            raise ValueError("max_cells must be a multiple of 64")
        self.h = int(n_head_kv)
        self.max_cells = int(max_cells)
        self.codec = codec or scalar_codec()
        self.center = bool(center)
        nb = self.max_cells // STAGE_BLOCK
        self.pool = np.zeros((2, self.max_cells, self.h, HEAD_DIM), dtype=np.float32)   # decoded residuals (sealed)
        self.mu = np.zeros((2, nb, self.h, HEAD_DIM), dtype=np.float16)
        self.stage = np.zeros((2, STAGE_TOTAL_ROWS, self.h, HEAD_DIM), dtype=np.float16)
        self.ctl = np.array([0, NO_BLOCK, NO_BLOCK, 0], dtype=np.int32)
        self.seals = 0

    # ---------------------------------------------------------------- state
    @property
    def sealed_end(self) -> int:
        return int(self.ctl[0])

    def tag(self, half: int) -> int:
        return int(self.ctl[CTL_TAG0 + half])

    def snapshot(self) -> Dict[str, np.ndarray]:
        """Everything a park must save (the sealed pool, the mu rows, the stage with its sink, the control block)."""
        return {"pool": self.pool.copy(), "mu": self.mu.copy(), "stage": self.stage.copy(), "ctl": self.ctl.copy()}

    def restore(self, snap: Dict[str, np.ndarray]) -> None:
        self.pool[...] = snap["pool"]
        self.mu[...] = snap["mu"]
        self.stage[...] = snap["stage"]
        self.ctl[...] = snap["ctl"]

    def clone(self) -> "TqtKvStagedLayer":
        return copy.deepcopy(self)

    # ---------------------------------------------------------------- device rules
    def _stage_write(self, pos: int, k: np.ndarray, v: np.ndarray, set_tag: bool = True) -> None:
        row = pos & (STAGE_ROWS - 1)
        self.stage[0, row], self.stage[1, row] = f16(k), f16(v)
        if pos < SINK_ROWS:
            self.stage[0, STAGE_ROWS + pos], self.stage[1, STAGE_ROWS + pos] = f16(k), f16(v)
        if set_tag:
            self.ctl[CTL_TAG0 + ((pos >> 6) & 1)] = pos >> 6

    def _seal(self, blk: int, rows_k: np.ndarray, rows_v: np.ndarray) -> None:
        """Seal block `blk` from 64 rows (FP32 values): mu = FP16(mean), codes of the centered residual."""
        for plane, rows in ((0, rows_k), (1, rows_v)):
            mu = f16(rows.mean(axis=0)) if self.center else np.zeros(rows.shape[1:], dtype=np.float16)
            self.mu[plane, blk] = mu
            res = rows - mu.astype(np.float32)[None]
            self.pool[plane, blk * STAGE_BLOCK:(blk + 1) * STAGE_BLOCK] = self.codec(res.reshape(-1, HEAD_DIM)).reshape(res.shape)
        self.seals += 1

    def _seal_from_stage(self, blk: int) -> None:
        half = (blk & 1) * STAGE_BLOCK
        self._seal(blk, self.stage[0, half:half + STAGE_BLOCK].astype(np.float32),
                   self.stage[1, half:half + STAGE_BLOCK].astype(np.float32))

    def _hydrate(self, b0: int, n_exist: int) -> bool:
        """Rows [b0*64, b0*64 + n_exist) of a block whose stage half moved on: block 0 from the sink, else decoded."""
        if n_exist <= 0 or self.tag(b0 & 1) == b0:
            return False
        for m in range(n_exist):
            cell, row = b0 * STAGE_BLOCK + m, (b0 & 1) * STAGE_BLOCK + m
            if b0 == 0:
                self.stage[:, row] = self.stage[:, STAGE_ROWS + m]
            else:
                self.stage[:, row] = f16(self.pool[:, cell] + self.mu[:, b0].astype(np.float32))
        return True

    def append_batch(self, pos0: int, K: np.ndarray, V: np.ndarray) -> None:
        """Prompt path (`kv_append_tqt_batch`): T consecutive cells from pos0; K, V `[T, H, 256]` rotated FP32."""
        K, V = np.asarray(K, np.float32), np.asarray(V, np.float32)
        T = K.shape[0]
        if T <= 0:
            return
        pos_end = pos0 + T
        se = pos_end & ~(STAGE_BLOCK - 1)
        first_full = (pos0 + STAGE_BLOCK - 1) & ~(STAGE_BLOCK - 1)
        if pos0 & (STAGE_BLOCK - 1):                            # the hydrate decides on the tags as the state left them
            self._hydrate(pos0 >> 6, pos0 & (STAGE_BLOCK - 1))
        for p in range(pos0, min(pos_end, SINK_ROWS)):           # the sink (and half 0) for cells < 64
            self._stage_write(p, K[p - pos0], V[p - pos0])
        updated_se = False
        if pos0 & (STAGE_BLOCK - 1):                            # the partial first block
            b0 = pos0 >> 6
            block_end = (b0 + 1) << 6
            prefix_end = min(pos_end, block_end)
            for p in range(pos0, prefix_end):
                self._stage_write(p, K[p - pos0], V[p - pos0])
            if prefix_end == pos_end:
                self.ctl[0] = se
                updated_se = True
            if prefix_end == block_end:
                self._seal_from_stage(b0)
        for b in range(first_full >> 6, se >> 6):               # interior full blocks: from FP32, not staged
            lo = (b << 6) - pos0
            self._seal(b, K[lo:lo + STAGE_BLOCK].reshape(STAGE_BLOCK, self.h, HEAD_DIM),
                       V[lo:lo + STAGE_BLOCK].reshape(STAGE_BLOCK, self.h, HEAD_DIM))
        tail = max(pos0, se)
        if first_full <= tail < pos_end:                        # the open tail
            for p in range(tail, pos_end):
                self._stage_write(p, K[p - pos0], V[p - pos0])
            self.ctl[0] = se
            updated_se = True
        if not updated_se:
            self.ctl[0] = se

    def append_steps(self, positions: Iterable[int], K: np.ndarray, V: np.ndarray) -> None:
        """Decode / verify-window path (`kv_append_tqt_steps`): one cell per step, positions consecutive."""
        pos = [int(p) for p in positions]
        if not pos:
            return
        p0 = min(pos)
        if p0 & (STAGE_BLOCK - 1):
            self._hydrate(p0 >> 6, p0 & (STAGE_BLOCK - 1))
        self.ctl[0] = (max(pos) + 1) & ~(STAGE_BLOCK - 1)
        for i, p in enumerate(pos):
            self._stage_write(p, K[i], V[i])
        for p in pos:                                           # the 64th cell of a block seals it from the stage
            if (p & (STAGE_BLOCK - 1)) == STAGE_BLOCK - 1:
                self._seal_from_stage(p >> 6)

    def read(self, cells: Iterable[int]) -> Tuple[np.ndarray, np.ndarray]:
        """K, V of `cells` (FP32, rotated) as the attention kernel reads them."""
        se = self.sealed_end
        cells = [int(c) for c in cells]
        out = np.zeros((2, len(cells), self.h, HEAD_DIM), np.float32)
        for i, c in enumerate(cells):
            if c < SINK_ROWS:
                out[:, i] = self.stage[:, STAGE_ROWS + c].astype(np.float32)
            elif c >= se:
                out[:, i] = self.stage[:, c & (STAGE_ROWS - 1)].astype(np.float32)
            else:
                out[:, i] = self.pool[:, c] + self.mu[:, c >> 6].astype(np.float32)
        return out[0], out[1]


def sqnr_db(ref: np.ndarray, got: np.ndarray) -> float:
    ref, got = np.asarray(ref, np.float64), np.asarray(got, np.float64)
    return float(10.0 * np.log10(np.sum(ref * ref) / max(float(np.sum((ref - got) ** 2)), 1e-300)))
