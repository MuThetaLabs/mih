#!/usr/bin/env python3
"""Statement-integrity check of the discharged Lean files against the pre-discharge statements.

For each pair (original, proved) Lean file:
  * every original `theorem` statement (from `theorem NAME` up to its `:=`) must occur byte-for-byte in the proved file;
  * every original `def` (from `def NAME` up to the next blank line) must occur byte-for-byte in the proved file;
  * the proved file must contain no `sorry`, `admit` or `axiom` command outside comments.
Usage: python3 -I -B scripts/check_lean_statements.py ORIG_ROOT PROVED_ROOT   (each root holds lean/TqtDecodeSpec.lean
and lean/TqtFusedGemvSpec.lean; r2: the original layout put TqtDecodeSpec.lean in its own source folder)
Prints STATEMENTS_OK and exits 0, or STATEMENTS_FAIL and exits 1."""
import os
import re
import sys

FILES = ("lean/TqtDecodeSpec.lean", "lean/TqtFusedGemvSpec.lean")


def strip_comments(src):
    out, i, depth = [], 0, 0
    while i < len(src):
        if src.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and src.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif src.startswith("--", i):
            j = src.find("\n", i)
            i = len(src) if j < 0 else j
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def main():
    orig_root, new_root = sys.argv[1], sys.argv[2]
    ok = True
    for rel in FILES:
        orig = open(os.path.join(orig_root, rel), encoding="utf-8").read()
        new = open(os.path.join(new_root, rel), encoding="utf-8").read()
        stmts = re.findall(r"\ntheorem\s+\S+.*?:=", orig, re.S)
        defs = re.findall(r"\ndef\s+\S+.*?\n\n", orig, re.S)
        miss_t = [s.split()[1] for s in stmts if s not in new]
        miss_d = [d.split()[1] for d in defs if d not in new]
        code = strip_comments(new)
        bad = sorted(set(re.findall(r"\b(sorry|admit)\b", code))) + re.findall(r"^\s*axiom\s+\S+", code, re.M)
        good = not miss_t and not miss_d and not bad
        ok &= good
        print(f"[{'PASS' if good else 'FAIL'}] {rel}: {len(stmts)} theorem statements, {len(defs)} defs identical"
              + (f"; MISSING theorems {miss_t}" if miss_t else "") + (f"; CHANGED defs {miss_d}" if miss_d else "")
              + (f"; FORBIDDEN {bad}" if bad else "; no sorry/admit/axiom"))
    print("STATEMENTS_OK" if ok else "STATEMENTS_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
