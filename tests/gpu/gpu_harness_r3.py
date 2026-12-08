#!/usr/bin/env python3
"""GPU parity + benchmark harness for qi2-tqt-kv-r3-vm (RTX 3090 sm_86 at strict 250.00 W cap).

Uses the EXACT same 24 parity cases (15 TQT-KV + 8 FP16/BF16 + 1 error path), exact same f64 CPU
references (qi2_r2_reference), and exact same 35-row 4K..256K Qwen4 16Q:2KV benchmark with 64 MiB
L2 flush as cloud-qi2-tqt-kv-r2.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import qi2_r2_reference as R  # noqa: E402

_P, _I, _F, _SZ = "p", "i", "f", "z"
SIGNATURES: Dict[str, Tuple[str, List[str]]] = {
    "tqt_kv_r3_select_num_splits": (_I, [_I, _I, _I, _I]),
    "tqt_kv_r3_effective_splits": (_I, [_I, _I, _I, _I, _I]),
    "tqt_kv_r3_workspace_bytes": (_SZ, [_I, _I, _I]),
    "launch_tqt_kv_r3_lsa_page_bias": ("e", [_P, _P, _P, _P, _P, _I, _I, _I, _I, _P]),
    "launch_tqt_kv_dual_attn_r3": ("e", [
        _I, _P, _P, _P, _P, _P,          # kv_rate, q, k_codes, k_scales, v_codes, v_scales
        _P, _P, _P,                       # k_lsa_mean, k_lsa_basis, k_page_latents
        _P, _P, _P,                       # v_lsa_mean, v_lsa_basis, v_page_latents
        _I, _P, _I, _I, _I, _I, _F, _I,  # lsa_rank, out, n_q, n_kv, T, page_size, scale, num_splits
        _P, _SZ, _P, _P                   # workspace, workspace_bytes, num_splits_used, stream
    ]),
    "fp16_gqa_flash_select_num_splits": (_I, [_I, _I, _I, _I]),
    "fp16_gqa_flash_effective_splits": (_I, [_I, _I, _I, _I, _I]),
    "fp16_gqa_flash_workspace_bytes": (_SZ, [_I, _I]),
    "launch_fp16_gqa_flash_baseline": ("e", [_I, _P, _P, _P, _P, _I, _I, _I, _F, _I, _P, _SZ, _P, _P]),
}
_CT = {_P: ctypes.c_void_p, _I: ctypes.c_int, _F: ctypes.c_float, _SZ: ctypes.c_size_t, "e": ctypes.c_int}


def load_lib(path: str) -> ctypes.CDLL:
    lib = ctypes.CDLL(path)
    for name, (ret, args) in SIGNATURES.items():
        if hasattr(lib, name):
            fn = getattr(lib, name)
            fn.restype = _CT[ret]
            fn.argtypes = [_CT[a] for a in args]
    return lib


def _smi(args: List[str]) -> str:
    return subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=30, check=True).stdout


def read_power_cap_w(gpu_index: int) -> float:
    return float(_smi(["-i", str(gpu_index), "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"]).strip())


def other_compute_pids(gpu_index: int) -> List[str]:
    txt = _smi(["-i", str(gpu_index), "--query-compute-apps=pid", "--format=csv,noheader"]).strip()
    mine = str(os.getpid())
    return [p.strip() for p in txt.splitlines() if p.strip() and p.strip() != mine]


def guard(gpu_index: int, cap_w: float, where: str) -> Dict[str, Any]:
    cap = read_power_cap_w(gpu_index)
    if abs(cap - cap_w) > 0.005:
        print(f"REFUSE power cap {cap:.2f} W != --cap-w {cap_w:.2f} W ({where})", flush=True)
        sys.exit(4)
    return {"where": where, "cap_w": cap, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def _torch():
    import torch  # noqa: WPS433
    return torch


def _dev(t) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def _null() -> ctypes.c_void_p:
    return ctypes.c_void_p(0)


def _stream() -> ctypes.c_void_p:
    torch = _torch()
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


def _check(err: int, what: str) -> None:
    if err != 0:
        raise RuntimeError(f"{what} returned cudaError {err}")


class TqtR3Gpu:
    """Fused r3 runner: zero rotate_query or lsa_page_bias prepass kernels."""

    def __init__(self, lib: ctypes.CDLL, inp: R.TqtKvInputs, n_q: int):
        torch = _torch()
        self.lib, self.inp, self.n_q = lib, inp, n_q
        cuda = torch.device("cuda")

        def u8(a):
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint8)).to(cuda)

        def u16(a):
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.uint16).view(np.int16)).to(cuda)

        def f32(a):
            return None if a is None else torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(cuda)

        self.kc, self.vc = u8(inp.k_codes), u8(inp.v_codes)
        self.ks, self.vs = u16(inp.k_scales), u16(inp.v_scales)
        self.k_mean, self.k_basis, self.k_lat = f32(inp.k_mean), f32(inp.k_basis), f32(inp.k_lat)
        self.v_mean, self.v_basis, self.v_lat = f32(inp.v_mean), f32(inp.v_basis), f32(inp.v_lat)
        self.rank = 0 if inp.v_basis is None else int(inp.v_basis.shape[-1])
        self.q = torch.empty((n_q, 256), dtype=torch.float32, device=cuda)
        self.out = torch.empty_like(self.q)
        self.bias = None if inp.k_mean is None else torch.empty((n_q, inp.n_pages), dtype=torch.float32, device=cuda)
        self.ws = None
        self.ws_bytes = 0

    def set_q(self, q: np.ndarray) -> None:
        torch = _torch()
        self.q.copy_(torch.from_numpy(np.ascontiguousarray(q, dtype=np.float32)))

    def ensure_ws(self, splits: int) -> None:
        torch = _torch()
        need = int(self.lib.tqt_kv_r3_workspace_bytes(self.n_q, splits, 1 if self.v_mean is not None else 0))
        if need > self.ws_bytes:
            self.ws = torch.empty((need + 3) // 4, dtype=torch.float32, device="cuda")
            self.ws_bytes = need

    def check_standalone_bias(self) -> None:
        """Standalone page-bias check for parity only (NOT called in fused bench!)."""
        if self.bias is not None:
            _check(self.lib.launch_tqt_kv_r3_lsa_page_bias(
                _dev(self.q), _dev(self.k_mean), _dev(self.k_basis), _dev(self.k_lat), _dev(self.bias),
                self.n_q, self.inp.n_kv, self.inp.n_pages, int(self.k_basis.shape[-1]), _stream()), "page_bias")

    def attend(self, num_splits: int, scale: float) -> int:
        used = ctypes.c_int(-1)
        kl = self.k_mean is not None
        vl = self.v_mean is not None
        err = self.lib.launch_tqt_kv_dual_attn_r3(
            self.inp.kv, _dev(self.q), _dev(self.kc), _dev(self.ks), _dev(self.vc), _dev(self.vs),
            _dev(self.k_mean) if kl else _null(), _dev(self.k_basis) if kl else _null(), _dev(self.k_lat) if kl else _null(),
            _dev(self.v_mean) if vl else _null(), _dev(self.v_basis) if vl else _null(), _dev(self.v_lat) if vl else _null(),
            self.rank, _dev(self.out), self.n_q, self.inp.n_kv, self.inp.T,
            self.inp.page_size, ctypes.c_float(scale), num_splits, _dev(self.ws), ctypes.c_size_t(self.ws_bytes),
            ctypes.byref(used), _stream())
        _check(err, "launch_tqt_kv_dual_attn_r3")
        return used.value


class PlainGpu:
    def __init__(self, lib: ctypes.CDLL, k_np: Optional[np.ndarray], v_np: Optional[np.ndarray], dtype: str, n_q: int,
                 shape: Optional[Tuple[int, int]] = None):
        torch = _torch()
        self.lib, self.n_q = lib, n_q
        tdt = torch.float16 if dtype == "fp16" else torch.bfloat16
        self.code = 0 if dtype == "fp16" else 1
        if k_np is not None:
            self.k = torch.from_numpy(np.ascontiguousarray(k_np, np.float32)).to("cuda").to(tdt).contiguous()
            self.v = torch.from_numpy(np.ascontiguousarray(v_np, np.float32)).to("cuda").to(tdt).contiguous()
        else:
            n_kv, T = shape
            self.k = (torch.randn((n_kv, T, 256), device="cuda") * 0.5).to(tdt)
            self.v = (torch.randn((n_kv, T, 256), device="cuda") * 0.5).to(tdt)
        self.n_kv, self.T = int(self.k.shape[0]), int(self.k.shape[1])
        self.q = torch.empty((n_q, 256), dtype=torch.float32, device="cuda")
        self.out = torch.empty_like(self.q)
        self.ws, self.ws_bytes = None, 0

    def ensure_ws(self, splits: int) -> None:
        torch = _torch()
        need = int(self.lib.fp16_gqa_flash_workspace_bytes(self.n_q, splits))
        if need > self.ws_bytes:
            self.ws = torch.empty((need + 3) // 4, dtype=torch.float32, device="cuda")
            self.ws_bytes = need

    def attend(self, num_splits: int, scale: float) -> int:
        used = ctypes.c_int(-1)
        err = self.lib.launch_fp16_gqa_flash_baseline(
            self.code, _dev(self.q), _dev(self.k), _dev(self.v), _dev(self.out),
            self.n_q, self.n_kv, self.T, ctypes.c_float(scale), num_splits,
            _dev(self.ws), ctypes.c_size_t(self.ws_bytes), ctypes.byref(used), _stream())
        _check(err, "launch_fp16_gqa_flash_baseline")
        return used.value


PARITY_TQT = [
    (16, 2, 1, 4, 64, 0, 0),
    (16, 2, 37, 5, 16, 0, 0),
    (16, 2, 1000, 4, 64, 0, 0),
    (16, 2, 1000, 5, 64, 32, 0),
    (16, 2, 4096, 5, 64, 0, 0),
    (16, 2, 4096, 4, 64, 32, 0),
    (16, 2, 4099, 5, 64, 32, 3),
    (16, 2, 777, 4, 32, 16, 1),
    (16, 2, 777, 5, 32, 0, 1000),
    (8, 8, 513, 4, 64, 0, 0),
    (8, 4, 513, 5, 64, 0, 0),
    (16, 4, 513, 4, 64, 8, 0),
    (32, 2, 513, 5, 64, 0, 0),
    (12, 2, 513, 4, 64, 0, 0),
    (16, 2, 32768, 5, 64, 32, 0),
]
PARITY_PLAIN = [
    ("fp16", 16, 2, 1, 0), ("fp16", 16, 2, 1000, 0), ("fp16", 16, 2, 4099, 3), ("bf16", 16, 2, 4096, 0),
    ("bf16", 8, 8, 513, 0), ("fp16", 32, 2, 513, 1000), ("fp16", 12, 2, 777, 1), ("fp16", 16, 2, 32768, 0),
]
TOL_REL = 5e-5


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b)) / max(1e-6, float(np.max(np.abs(b)))))


def run_parity(args) -> int:
    torch = _torch()
    rows: List[Dict[str, Any]] = []
    guards = [guard(args.gpu_index, args.cap_w, "parity-start")]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    tlib, blib = load_lib(args.tqt_lib), load_lib(args.base_lib)
    rng = np.random.default_rng(args.seed)
    scale = R.default_softmax_scale()
    for (n_q, n_kv, T, kv, ps, rank, ns) in PARITY_TQT:
        inp = R.random_tqt_inputs(rng, n_kv, T, kv, page_size=ps, lsa_rank=rank)
        q = rng.normal(0.0, 1.0, size=(n_q, 256)).astype(np.float32)
        g = TqtR3Gpu(tlib, inp, n_q)
        g.set_q(q)
        want = R.effective_splits(n_q, n_kv, T, ns, sms)
        g.ensure_ws(want)
        # Fused attend (NO separate rotate_query or lsa_page_bias!)
        used = g.attend(ns, scale)
        g.check_standalone_bias()
        torch.cuda.synchronize()
        out = g.out.cpu().numpy()
        ref = R.reference_dual_attention_f64(q, inp, scale)
        err = _rel_err(out, ref)
        row = {"kind": "tqt", "n_q": n_q, "n_kv": n_kv, "T": T, "kv": kv, "page_size": ps, "lsa_rank": rank,
               "num_splits_req": ns, "num_splits_used": used, "num_splits_expected": want, "rel_err": err,
               "finite": bool(np.all(np.isfinite(out)))}
        if g.bias is not None:
            row["page_bias_rel_err"] = _rel_err(g.bias.cpu().numpy(), R.lsa_page_bias_f64(q, inp))
        row["pass"] = (err <= TOL_REL and used == want and row["finite"]
                       and row.get("page_bias_rel_err", 0.0) <= TOL_REL)
        rows.append(row)
        print(json.dumps(row), flush=True)
    for (dt, n_q, n_kv, T, ns) in PARITY_PLAIN:
        k = rng.normal(0.0, 0.5, size=(n_kv, T, 256)).astype(np.float32)
        v = rng.normal(0.0, 0.5, size=(n_kv, T, 256)).astype(np.float32)
        kr = k.astype(np.float16).astype(np.float32) if dt == "fp16" else R.round_to_bf16(k)
        vr = v.astype(np.float16).astype(np.float32) if dt == "fp16" else R.round_to_bf16(v)
        q = rng.normal(0.0, 1.0, size=(n_q, 256)).astype(np.float32)
        g = PlainGpu(blib, kr, vr, dt, n_q)
        g.q.copy_(torch.from_numpy(q))
        want = R.effective_splits(n_q, n_kv, T, ns, sms)
        g.ensure_ws(want)
        used = g.attend(ns, scale)
        torch.cuda.synchronize()
        out = g.out.cpu().numpy()
        err = _rel_err(out, R.reference_plain_attention_f64(q, kr, vr, scale))
        row = {"kind": dt, "n_q": n_q, "n_kv": n_kv, "T": T, "num_splits_req": ns, "num_splits_used": used,
               "num_splits_expected": want, "rel_err": err, "finite": bool(np.all(np.isfinite(out)))}
        row["pass"] = err <= TOL_REL and used == want and row["finite"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    used = ctypes.c_int(-1)
    bad = tlib.launch_tqt_kv_dual_attn_r3(
        3, _null(), _null(), _null(), _null(), _null(),
        _null(), _null(), _null(), _null(), _null(), _null(),
        0, _null(), 16, 2, 10, 64, ctypes.c_float(1.0), 0, _null(),
        ctypes.c_size_t(0), ctypes.byref(used), _stream())
    rows.append({"kind": "error_path", "returned": int(bad), "pass": int(bad) != 0})
    guards.append(guard(args.gpu_index, args.cap_w, "parity-end"))
    n_pass = sum(1 for r in rows if r["pass"])
    verdict = {"mode": "parity", "gpu": torch.cuda.get_device_name(0), "sms": sms, "tol_rel": TOL_REL,
               "rows": rows, "guards": guards, "pass": n_pass == len(rows), "n_pass": n_pass, "n": len(rows)}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "parity_r3.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"QI2_R3_PARITY {'PASS' if verdict['pass'] else 'FAIL'} {n_pass}/{len(rows)}", flush=True)
    return 0 if verdict["pass"] else 3


BENCH_T = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
BENCH_ARMS = ["tqt_kv4", "tqt_kv5", "tqt_kv5_lsa32", "fp16", "bf16"]


def bench_plan(t_list: List[int], arms: List[str], n_q: int = 16, n_kv: int = 2, num_sms: int = R.RTX3090_SMS) -> List[Dict[str, Any]]:
    plan = []
    for T in t_list:
        for arm in arms:
            S = R.effective_splits(n_q, n_kv, T, 0, num_sms)
            gq = R.group_size_for(n_q // n_kv)
            kv = 4 if arm == "tqt_kv4" else (5 if arm.startswith("tqt_kv5") else None)
            if kv is not None:
                kv_bytes = n_kv * T * 2 * 2 * (8 * kv + 2)
            else:
                kv_bytes = n_kv * T * 2 * 256 * 2
            plan.append({"T": T, "arm": arm, "splits_auto": S, "ctas_stage1": n_kv * (n_q // n_kv // gq) * S,
                         "kv_bytes": kv_bytes})
    return plan


def run_bench(args) -> int:
    torch = _torch()
    guards = [guard(args.gpu_index, args.cap_w, "bench-start")]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    tlib, blib = load_lib(args.tqt_lib), load_lib(args.base_lib)
    t_list = [int(x) for x in args.T_list.split(",")] if args.T_list else BENCH_T
    arms = args.arms.split(",") if args.arms else BENCH_ARMS
    n_q, n_kv, scale = 16, 2, R.default_softmax_scale()
    flush = torch.empty(64 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda") if args.flush_l2 else None
    rng = np.random.default_rng(args.seed)
    rows = []
    for T in t_list:
        for arm in arms:
            if arm.startswith("tqt"):
                kv = 4 if arm == "tqt_kv4" else 5
                rank = 32 if arm.endswith("lsa32") else 0
                inp = R.random_tqt_inputs(rng, n_kv, T, kv, page_size=64, lsa_rank=rank, adversarial_scales=False)
                runner = TqtR3Gpu(tlib, inp, n_q)
                runner.set_q(rng.normal(0.0, 1.0, size=(n_q, 256)).astype(np.float32))
            else:
                runner = PlainGpu(blib, None, None, arm, n_q, shape=(n_kv, T))
                runner.q.normal_()
            S = R.effective_splits(n_q, n_kv, T, args.num_splits, sms)
            runner.ensure_ws(S)

            for _ in range(args.warmup):
                runner.attend(args.num_splits, scale)
            torch.cuda.synchronize()
            times_full = []
            for _ in range(args.iters):
                if flush is not None:
                    flush.zero_()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                used = runner.attend(args.num_splits, scale)
                e1.record()
                torch.cuda.synchronize()
                times_full.append(e0.elapsed_time(e1) * 1000.0)
            med_full = float(np.median(times_full))
            plan = bench_plan([T], [arm], n_q, n_kv, sms)[0]
            # In r3, q_rot + LSA page bias are fused into Stage 1 -> full_us == attn_us!
            row = {"T": T, "arm": arm, "num_splits_used": used, "ctas_stage1": plan["ctas_stage1"],
                   "kv_bytes": plan["kv_bytes"], "attn_us_median": med_full, "full_us_median": med_full,
                   "attn_us_p10": float(np.percentile(times_full, 10)),
                   "attn_us_p90": float(np.percentile(times_full, 90)),
                   "effective_GBps_attn": plan["kv_bytes"] / (med_full * 1e-6) / 1e9}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del runner
            torch.cuda.empty_cache()
        guards.append(guard(args.gpu_index, args.cap_w, f"bench-T{T}"))
    speed = []
    for T in t_list:
        base = {r["arm"]: r for r in rows if r["T"] == T}
        for arm in arms:
            if arm.startswith("tqt") and "fp16" in base:
                speed.append({"T": T, "arm": arm,
                              "speedup_vs_fp16_attn": base["fp16"]["attn_us_median"] / base[arm]["attn_us_median"],
                              "speedup_vs_fp16_full": base["fp16"]["full_us_median"] / base[arm]["full_us_median"]})
    verdict = {"mode": "bench", "gpu": torch.cuda.get_device_name(0), "sms": sms, "flush_l2": bool(args.flush_l2),
               "iters": args.iters, "warmup": args.warmup, "rows": rows, "speedup": speed, "guards": guards}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "bench_r3.json").write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    print(f"QI2_R3_BENCH_DONE rows={len(rows)}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["parity", "bench"])
    ap.add_argument("--tqt-lib", default=str(HERE / "build" / "libtqt_kv_dual_attn_r3.so"))
    ap.add_argument("--base-lib", default=str(HERE / "build" / "libfp16_gqa_flash_baseline.so"))
    ap.add_argument("--cap-w", type=float, default=250.0)
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--T-list", dest="T_list", default="")
    ap.add_argument("--arms", default="")
    ap.add_argument("--num-splits", type=int, default=0)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--no-flush-l2", dest="flush_l2", action="store_false")
    args = ap.parse_args()
    others = other_compute_pids(args.gpu_index)
    if others:
        print(f"REFUSE other compute processes on GPU {args.gpu_index}: {others}", flush=True)
        return 4
    for lib in (args.tqt_lib, args.base_lib):
        if not Path(lib).is_file():
            print(f"usage: missing library {lib}", file=sys.stderr)
            return 2
    return run_parity(args) if args.mode == "parity" else run_bench(args)


if __name__ == "__main__":
    raise SystemExit(main())
