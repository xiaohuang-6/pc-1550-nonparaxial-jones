#!/usr/bin/env python3
"""SHA-256 manifest generator and strict verifier for PC-1550."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

sys.dont_write_bytecode = True

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "manifest.json"
EXCLUDE_DIRS = {".git", "__pycache__", "build"}
EXCLUDE_FILES = {"manifest.json"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_tracked_files() -> list[Path]:
    out = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS)
        for fn in sorted(files):
            if fn in EXCLUDE_FILES or fn.endswith((".pyc", ".pyo")):
                continue
            p = Path(root) / fn
            out.append(p)
    return sorted(out)


def generate() -> None:
    entries = {}
    for p in iter_tracked_files():
        rel = p.relative_to(REPO).as_posix()
        entries[rel] = sha256_file(p)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump({"schema": "pc1550-manifest/1", "files": entries}, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"MANIFEST GENERATED: {len(entries)} files -> {MANIFEST}")


def verify() -> None:
    if not MANIFEST.exists():
        sys.stderr.write("ERROR: manifest.json missing\n")
        sys.exit(1)
    data = json.load(open(MANIFEST, encoding="utf-8"))
    expected = data.get("files", {})
    actual = {p.relative_to(REPO).as_posix(): sha256_file(p) for p in iter_tracked_files()}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(k for k in (set(expected) & set(actual)) if expected[k] != actual[k])
    if missing or extra or changed:
        sys.stderr.write(f"MANIFEST FAIL: missing={missing} extra={extra} changed={changed}\n")
        sys.exit(1)
    print(f"MANIFEST VERIFIED: {len(expected)} files OK")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "generate":
        generate()
    elif mode == "verify":
        verify()
    else:
        sys.stderr.write(f"Usage: {sys.argv[0]} [generate|verify]\n")
        sys.exit(2)
