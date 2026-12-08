#!/usr/bin/env python3
"""Lean-trust and repository tree-hygiene audit.

Exit 0 with NAMING_AUDIT_OK, else NAMING_AUDIT_FAIL and the findings.

1. Lean trust: in lean/*.lean, with comments removed, no `sorry`, `admit`, `native_decide` or `bv_decide`
   token and no `axiom` declaration. Mentions inside comments are counted and reported, not failed.
2. Tree hygiene: no `__pycache__` / `.pytest_cache` directory, no model weight or checkpoint file
   (by extension), and no file over 4 MiB.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from lean_code_hash import strip_comments  # noqa: E402

SKIP_DIRS = {".git", "build"}
LEAN_FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide|bv_decide)\b")
LEAN_AXIOM_DECL = re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\s", re.MULTILINE)
WEIGHT_EXT = {".gguf", ".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".npz", ".npy", ".onnx", ".h5", ".olean"}
MAX_BYTES = 4 * 1024 * 1024


def main() -> int:
    findings, info = [], []
    files = 0
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.is_dir():
            if p.name in ("__pycache__", ".pytest_cache"):
                findings.append(f"{rel.as_posix()}: cache directory in the tree")
            continue
        files += 1
        if p.suffix.lower() in WEIGHT_EXT:
            findings.append(f"{rel.as_posix()}: weight / checkpoint file type")
        if p.stat().st_size > MAX_BYTES:
            findings.append(f"{rel.as_posix()}: larger than 4 MiB")
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if p.suffix == ".lean" and rel.parts[0] == "lean":
            code = strip_comments(text)
            for m in LEAN_FORBIDDEN.finditer(code):
                findings.append(f"{rel.as_posix()}: `{m.group(1)}` in Lean code")
            for _ in LEAN_AXIOM_DECL.finditer(code):
                findings.append(f"{rel.as_posix()}: `axiom` declaration in Lean code")
            mentions = len(LEAN_FORBIDDEN.findall(text)) - len(LEAN_FORBIDDEN.findall(code))
            info.append(f"{rel.as_posix()}: 0 in code; {mentions} mention(s) inside comments")
    for line in info:
        print(f"  lean {line}")
    if findings:
        for f in findings:
            print(f"  FINDING {f}")
        print(f"NAMING_AUDIT_FAIL ({len(findings)} findings across {files} files)")
        return 1
    print(f"NAMING_AUDIT_OK (0 findings across {files} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
