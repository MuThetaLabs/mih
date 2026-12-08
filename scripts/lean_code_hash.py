#!/usr/bin/env python3
"""Hash the CODE of a Lean 4 file: comments removed, whitespace collapsed.

Two files with the same code hash differ only in comments, doc comments or layout, so the shipped lean/*.lean files can be
checked against the kernel-checked originals (their code hashes are recorded in lean/VERIFICATION.md) without shipping the
originals' internal comment text.

    python scripts/lean_code_hash.py lean/TqtDecodeSpec.lean [more.lean ...]     prints "<code_sha256>  <file>"
    python scripts/lean_code_hash.py --check                                      compares lean/*.lean with VERIFICATION.md

Removed: `--` line comments and `/- ... -/` block comments (nested, including `/-- ... -/` and `/-! ... -/` doc comments).
String literals are kept as written (a `--` inside a string is not a comment).  Standard library only.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def strip_comments(src: str) -> str:
    out, i, n, depth = [], 0, len(src), 0
    in_str = False
    while i < n:
        c = src[i]
        if depth == 0 and not in_str and c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if src.startswith("/-", i):
            depth += 1
            i += 2
            continue
        if depth > 0:
            if src.startswith("-/", i):
                depth -= 1
                i += 2
                if depth == 0:
                    out.append(" ")
            else:
                i += 1
            continue
        if src.startswith("--", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
            continue
        out.append(c)
        i += 1
    return "".join(out)


def code_hash(text: str) -> str:
    code = " ".join(re.split(r"\s+", strip_comments(text).strip()))
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--check":
        table = (ROOT / "lean" / "VERIFICATION.md").read_text(encoding="utf-8")
        want = dict(re.findall(r"\|\s*`(lean/[A-Za-z]+\.lean)`\s*\|[^|]*\|\s*`([0-9a-f]{64})`\s*\|", table))
        bad = 0
        for rel, h in sorted(want.items()):
            got = code_hash((ROOT / rel).read_text(encoding="utf-8"))
            ok = got == h
            bad += not ok
            print(f"{'CODE_HASH_OK  ' if ok else 'CODE_HASH_DIFF'} {rel} {got}")
        if not want:
            print("CODE_HASH_FAIL no code hashes found in lean/VERIFICATION.md")
            return 1
        print("LEAN_CODE_IDENTICAL" if bad == 0 else f"LEAN_CODE_DIFFERS ({bad})")
        return 0 if bad == 0 else 1
    for a in argv:
        print(f"{code_hash(Path(a).read_text(encoding='utf-8'))}  {a}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
