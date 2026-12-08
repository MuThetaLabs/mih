#!/usr/bin/env python3
"""MANIFEST.json: the sha256 and size of every file in the repository (source, docs, tests, transcripts).

    python scripts/verify_manifest.py           -> MANIFEST_OK (n files), exit 0; MANIFEST_FAIL with the differences, exit 1
    python scripts/verify_manifest.py --write   -> (re)writes MANIFEST.json from the tree

Not listed: MANIFEST.json itself, `.git/`, `build/`, and cache folders.  The repository holds no model weights, caches or
checkpoints (scripts/naming_audit.py refuses them), so nothing here hashes a model.  Standard library only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "MANIFEST.json"
SKIP_DIRS = {".git", "build", "__pycache__", ".pytest_cache"}


def files() -> list[str]:
    out = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if p.is_file() and not (set(rel.parts) & SKIP_DIRS) and rel.as_posix() != "MANIFEST.json":
            out.append(rel.as_posix())
    return sorted(out)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build() -> dict:
    entries = {rel: {"sha256": sha256(ROOT / rel), "bytes": (ROOT / rel).stat().st_size} for rel in files()}
    agg = hashlib.sha256("".join(f"{e['sha256']}  {rel}\n" for rel, e in sorted(entries.items())).encode()).hexdigest()
    return {"schema": "tqt-oss-manifest/1", "file_count": len(entries), "aggregate_sha256": agg, "files": entries}


def main(argv: list[str]) -> int:
    if argv[:1] == ["--write"]:
        doc = build()
        MANIFEST.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"MANIFEST_WRITTEN {doc['file_count']} files, aggregate {doc['aggregate_sha256']}")
        return 0
    try:
        want = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("MANIFEST_FAIL missing or unreadable MANIFEST.json")
        return 1
    now = build()
    bad = []
    for rel in sorted(set(want["files"]) | set(now["files"])):
        a, b = want["files"].get(rel), now["files"].get(rel)
        if a is None:
            bad.append(f"unlisted: {rel}")
        elif b is None:
            bad.append(f"missing: {rel}")
        elif a != b:
            bad.append(f"changed: {rel}")
    if now["aggregate_sha256"] != want.get("aggregate_sha256") and not bad:
        bad.append("aggregate differs")
    if bad:
        for x in bad:
            print(f"  {x}")
        print(f"MANIFEST_FAIL ({len(bad)} differences)")
        return 1
    print(f"MANIFEST_OK ({now['file_count']} files, aggregate {now['aggregate_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
