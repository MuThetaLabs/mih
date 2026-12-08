#!/usr/bin/env python3
"""QI2 — Strict 3-Rule SSD Endurance & 4-Tier Memory Controller (`VRAM / RAM / NVMe SSD / Cold`).

Enforces 3 strict SSD endurance rules for Qwen4-35B-A3B (10 full-attn layers,
2 KV heads, head_dim=256, K+V, plus 30 O(1) Gated DeltaNet layers = 62.86 MiB fixed state):

  Rule 1 (RAM-First): Active/ephemeral KV churn NEVER writes to SSD (`ssd_writes_during_decode == 0`).
         Any attempt to spill active decode/CoT/speculative pages to SSD raises `SSDPolicyViolationError`.
  Rule 2 (Write-Once Immutable Prefix Checkpoints): SSD tier ONLY accepts finalized, reusable
         prefix/session checkpoints written once under a deterministic metadata key (never overwritten
         per token, ZERO weight or KV tensor hashing).
  Rule 3 (6x-7.5x Wear Reduction & TBW Verifier): Proves exact bytes per 256K Qwen4 session,
         >= 6.0x write reduction vs FP16, and > 100-year lifetime on a 600 TBW consumer NVMe under
         realistic finalized repo-checkpoint workloads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# Exact Qwen4-35B-A3B KV cache geometry (Qwen4-35B-A3B hybrid GQA geometry)
QWEN4_FULL_ATTN_LAYERS = 10       # 10 full-attention (QSA) layers out of 40
QWEN4_GDN_LAYERS = 30             # 30 Gated DeltaNet O(1) recurrent layers
QWEN4_KV_HEADS = 2                # GQA: 16 Q heads -> 2 KV heads
QWEN4_HEAD_DIM = 256              # 2 x 128-value TQT blocks per K or V head vector
QWEN4_KV_TENSORS = 2              # K and V
QWEN4_PAGE_SIZE = 64              # 64-token pages -> 4,096 pages per 256K
QWEN4_GDN_O1_BYTES = int(round(62.86 * 1024 * 1024))  # 62.86 MiB fixed O(1) state across all 30 GDN layers
GIB = float(1024**3)
MIB = float(1024**2)


class SSDPolicyViolationError(RuntimeError):
    """Raised immediately whenever Rule 1 (RAM-First) or Rule 2 (Write-Once Immutable) is violated."""


@dataclass(frozen=True)
class KvCodecSessionSizing:
    codec_id: str
    context_tokens: int
    kv_only_bytes: int
    total_with_gdn_bytes: int
    effective_bpv: float
    compression_vs_fp16: float
    sessions_in_50gib_ram_kv_only: int
    sessions_in_50gib_ram_with_gdn: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "codec_id": self.codec_id,
            "context_tokens": self.context_tokens,
            "kv_only_mib": round(self.kv_only_bytes / MIB, 2),
            "kv_only_gib": round(self.kv_only_bytes / GIB, 4),
            "total_with_gdn_gib": round(self.total_with_gdn_bytes / GIB, 4),
            "effective_bpv": round(self.effective_bpv, 4),
            "compression_vs_fp16": round(self.compression_vs_fp16, 3),
            "sessions_in_50gib_ram_kv_only": self.sessions_in_50gib_ram_kv_only,
            "sessions_in_50gib_ram_with_gdn": self.sessions_in_50gib_ram_with_gdn,
        }


def compute_qwen4_session_sizing(context_tokens: int = 262_144, ram_pool_gib: float = 50.0) -> Dict[str, KvCodecSessionSizing]:
    """Exact byte accounting for one Qwen4-35B-A3B session (`10` full-attn layers, `2` KV heads, `D=256`, `K+V`)."""
    n_vals = QWEN4_FULL_ATTN_LAYERS * QWEN4_KV_TENSORS * QWEN4_KV_HEADS * QWEN4_HEAD_DIM * int(context_tokens)
    n_blk128 = n_vals // 128
    n_pages = (int(context_tokens) + QWEN4_PAGE_SIZE - 1) // QWEN4_PAGE_SIZE

    fp16_bytes = n_vals * 2
    q4_0_bytes = (n_vals // 32) * 18
    # SealKV-3b: 3.5 bpw host KV + per-64-tok-page FP16 mean mu (80 MiB @ 256K) + LSA-32 K index (5 MiB @ 256K)
    sealkv_host = (n_vals * 7) // 16
    sealkv_mu = n_pages * QWEN4_FULL_ATTN_LAYERS * QWEN4_KV_TENSORS * QWEN4_KV_HEADS * QWEN4_HEAD_DIM * 2
    lsa_k_latents = n_pages * QWEN4_FULL_ATTN_LAYERS * QWEN4_KV_HEADS * 32 * 2       # 5.00 MiB @ 256K
    lsa_kv_latents = lsa_k_latents * 2                                                # 10.00 MiB @ 256K (K+V)
    lsa_kv_bases = QWEN4_FULL_ATTN_LAYERS * QWEN4_KV_TENSORS * QWEN4_KV_HEADS * (QWEN4_HEAD_DIM * (32 + 1)) * 2  # 0.64 MiB O(1)
    sealkv_3b_bytes = sealkv_host + sealkv_mu + lsa_k_latents

    tqt_2625_raw = n_blk128 * 42  # kv=5: 40 code B + 2 scale B = 42 B / 128 vals
    tqt_2125_raw = n_blk128 * 34  # kv=4: 32 code B + 2 scale B = 34 B / 128 vals
    tqt_2625_lsa = tqt_2625_raw + lsa_kv_latents + lsa_kv_bases
    tqt_2125_lsa = tqt_2125_raw + lsa_kv_latents + lsa_kv_bases

    raw_map = {
        "fp16": fp16_bytes,
        "q4_0": q4_0_bytes,
        "sealkv_3b": sealkv_3b_bytes,
        "tqt_kv_2p625": tqt_2625_raw,
        "lsa32_tqt_kv_2p625": tqt_2625_lsa,
        "tqt_kv_2p125": tqt_2125_raw,
        "lsa32_tqt_kv_2p125": tqt_2125_lsa,
    }
    ram_bytes = int(ram_pool_gib * GIB)
    out: Dict[str, KvCodecSessionSizing] = {}
    for cid, kv_b in raw_map.items():
        tot_b = kv_b + QWEN4_GDN_O1_BYTES
        out[cid] = KvCodecSessionSizing(
            codec_id=cid,
            context_tokens=int(context_tokens),
            kv_only_bytes=kv_b,
            total_with_gdn_bytes=tot_b,
            effective_bpv=(kv_b * 8.0) / float(n_vals),
            compression_vs_fp16=float(fp16_bytes) / float(kv_b),
            sessions_in_50gib_ram_kv_only=ram_bytes // kv_b,
            sessions_in_50gib_ram_with_gdn=ram_bytes // tot_b,
        )
    return out


def verify_ssd_tbw_endurance(
    *,
    drive_tbw: float = 600.0,
    checkpoints_per_day: float = 10.0,
    waf: float = 1.5,
    context_tokens: int = 262_144,
) -> Dict[str, Any]:
    """Rule 3 Verifier: compute annual TB written, wear reduction vs FP16, and drive lifetime (years).

    Uses decimal TB (`10^12 B`) matching NVMe SSD manufacturer TBW ratings (e.g., 600 TBW for 1 TB consumer NVMe).
    """
    sizing = compute_qwen4_session_sizing(context_tokens=context_tokens)
    fp16_b = sizing["fp16"].kv_only_bytes
    tb_decimal = 1e12

    rows: Dict[str, Any] = {}
    for cid, sz in sizing.items():
        # SSD stores finalized KV checkpoint + O(1) GDN state once
        ckpt_bytes = sz.total_with_gdn_bytes
        tb_per_year = (ckpt_bytes * float(checkpoints_per_day) * 365.0 * float(waf)) / tb_decimal
        years_to_tbw = float(drive_tbw) / max(tb_per_year, 1e-12)
        wear_cut = float(fp16_b + QWEN4_GDN_O1_BYTES) / float(ckpt_bytes)
        rows[cid] = {
            "checkpoint_gib": round(ckpt_bytes / GIB, 4),
            "tb_written_per_year": round(tb_per_year, 3),
            "lifetime_years_600tbw": round(years_to_tbw, 1),
            "wear_reduction_vs_fp16_kv": round(sz.compression_vs_fp16, 3),
            "wear_reduction_vs_fp16_total": round(wear_cut, 3),
            "meets_6x_kv_cut": bool(sz.compression_vs_fp16 >= 6.0),
            "meets_100yr_lifetime": bool(years_to_tbw > 100.0),
        }

    gate_pass = bool(
        rows["tqt_kv_2p625"]["meets_6x_kv_cut"]
        and rows["lsa32_tqt_kv_2p625"]["meets_6x_kv_cut"]
        and rows["tqt_kv_2p125"]["meets_6x_kv_cut"]
        and rows["lsa32_tqt_kv_2p125"]["meets_6x_kv_cut"]
        and rows["lsa32_tqt_kv_2p625"]["meets_100yr_lifetime"]
        and rows["lsa32_tqt_kv_2p125"]["meets_100yr_lifetime"]
    )
    return {
        "drive_tbw": drive_tbw,
        "checkpoints_per_day": checkpoints_per_day,
        "waf": waf,
        "context_tokens": context_tokens,
        "rule3_pass": gate_pass,
        "codecs": rows,
    }


@dataclass
class KvPageRecord:
    page_id: str
    session_id: str
    token_start: int
    token_end: int
    n_bytes: int
    tier: str              # "vram" | "ram" | "ssd" | "evicted"
    finalized: bool = False
    checkpoint_key: Optional[str] = None


class FourTierKvController:
    """4-Tier KV Memory Controller enforcing Rules 1, 2, and 3 in hardware-agnostic Python."""

    def __init__(self, vram_budget_bytes: int, ram_budget_bytes: int, ssd_budget_bytes: int):
        self.vram_budget_bytes = int(vram_budget_bytes)
        self.ram_budget_bytes = int(ram_budget_bytes)
        self.ssd_budget_bytes = int(ssd_budget_bytes)

        self.vram_pages: Dict[str, KvPageRecord] = {}
        self.ram_pages: Dict[str, KvPageRecord] = {}
        self.ssd_checkpoints: Dict[str, Dict[str, Any]] = {}  # immutable metadata-keyed store (0 weight/KV hashing)

        # Hard telemetry counters
        self.decode_steps_executed: int = 0
        self.ssd_writes_during_decode: int = 0
        self.ssd_bytes_written_during_decode: int = 0
        self.ssd_checkpoint_writes: int = 0
        self.ssd_checkpoint_bytes_written: int = 0
        self.ram_evictions: int = 0
        self.policy_violations_blocked: int = 0

    @property
    def vram_used_bytes(self) -> int:
        return sum(p.n_bytes for p in self.vram_pages.values())

    @property
    def ram_used_bytes(self) -> int:
        return sum(p.n_bytes for p in self.ram_pages.values())

    @property
    def ssd_used_bytes(self) -> int:
        return sum(int(c["n_bytes"]) for c in self.ssd_checkpoints.values())

    def append_active_decode_page(self, page: KvPageRecord, *, allow_ssd_spill: bool = False) -> str:
        """Rule 1 (RAM-First): place active/ephemeral decode pages in VRAM or RAM; NEVER spill to SSD."""
        self.decode_steps_executed += 1
        if allow_ssd_spill:
            self.policy_violations_blocked += 1
            raise SSDPolicyViolationError(
                f"Rule 1 violation: active decode page '{page.page_id}' forbidden from SSD write"
            )

        if self.vram_used_bytes + page.n_bytes <= self.vram_budget_bytes:
            page.tier = "vram"
            self.vram_pages[page.page_id] = page
            return "vram"

        # Evict oldest VRAM page into RAM (never SSD!)
        while self.vram_pages and (self.vram_used_bytes + page.n_bytes > self.vram_budget_bytes):
            oldest_k = next(iter(self.vram_pages))
            demoted = self.vram_pages.pop(oldest_k)
            self._place_in_ram_only(demoted)

        if self.vram_used_bytes + page.n_bytes <= self.vram_budget_bytes:
            page.tier = "vram"
            self.vram_pages[page.page_id] = page
            return "vram"

        self._place_in_ram_only(page)
        return "ram"

    def _place_in_ram_only(self, page: KvPageRecord) -> None:
        while self.ram_pages and (self.ram_used_bytes + page.n_bytes > self.ram_budget_bytes):
            # Under RAM pressure during active decode, discard/recompute ephemeral pages — NEVER spill to SSD!
            oldest_k = next(iter(self.ram_pages))
            evicted = self.ram_pages.pop(oldest_k)
            evicted.tier = "evicted"
            self.ram_evictions += 1
        page.tier = "ram"
        self.ram_pages[page.page_id] = page

    def write_immutable_prefix_checkpoint(
        self,
        *,
        model_id: str,
        codec_id: str,
        prefix_id: str,
        token_count: int,
        n_bytes: int,
        finalized: bool,
    ) -> str:
        """Rule 2 (Write-Once Immutable Prefix Checkpoints): SSD accepts ONLY finalized prefixes, written once.

        Keyed strictly by immutable metadata tuple `(model_id, codec_id, prefix_id, token_count)` — ZERO hashing.
        """
        if not finalized:
            self.policy_violations_blocked += 1
            raise SSDPolicyViolationError(
                f"Rule 2 violation: unfinalized/ephemeral prefix '{prefix_id}' cannot be written to SSD"
            )
        key = f"{model_id}::{codec_id}::{prefix_id}::tok={int(token_count)}"
        if key in self.ssd_checkpoints:
            self.policy_violations_blocked += 1
            raise SSDPolicyViolationError(
                f"Rule 2 violation: immutable SSD checkpoint '{key}' already exists (overwrite forbidden)"
            )
        if self.ssd_used_bytes + int(n_bytes) > self.ssd_budget_bytes:
            self.policy_violations_blocked += 1
            raise SSDPolicyViolationError(
                f"Rule 2/3 violation: SSD budget exceeded ({self.ssd_used_bytes + int(n_bytes)} > {self.ssd_budget_bytes})"
            )
        self.ssd_checkpoints[key] = {
            "key": key,
            "model_id": model_id,
            "codec_id": codec_id,
            "prefix_id": prefix_id,
            "token_count": int(token_count),
            "n_bytes": int(n_bytes),
            "immutable": True,
        }
        self.ssd_checkpoint_writes += 1
        self.ssd_checkpoint_bytes_written += int(n_bytes)
        return key

    def audit_summary(self) -> Dict[str, Any]:
        return {
            "decode_steps_executed": self.decode_steps_executed,
            "ssd_writes_during_decode": self.ssd_writes_during_decode,
            "ssd_bytes_written_during_decode": self.ssd_bytes_written_during_decode,
            "ssd_checkpoint_writes": self.ssd_checkpoint_writes,
            "ssd_checkpoint_bytes_written": self.ssd_checkpoint_bytes_written,
            "vram_used_bytes": self.vram_used_bytes,
            "ram_used_bytes": self.ram_used_bytes,
            "ssd_used_bytes": self.ssd_used_bytes,
            "ram_evictions": self.ram_evictions,
            "policy_violations_blocked": self.policy_violations_blocked,
            "rule1_zero_decode_ssd_writes_ok": bool(
                self.ssd_writes_during_decode == 0 and self.ssd_bytes_written_during_decode == 0
            ),
        }
