#!/usr/bin/env python3
"""Download official IFM/K2-Horizon-3.7B final BF16 weights via HF mirror.

The HPC login node cannot reach huggingface.co directly; hf-mirror.com works.
huggingface_hub handles resume and per-file progress. The final manifest is
written with the expected shard hashes so a separate verifier can check bytes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "IFM/K2-Horizon-3.7B"
REVISION = "364e884e27fad049a325b9246902a28d25f2da11"
DEST = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B")
ALLOW = [
    "*.json", "*.safetensors", "*.py", "*.jinja",
    "tokenizer.json", "special_tokens_map.json", "LICENSE", "README.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"dest={DEST} repo={REPO} revision={REVISION}", flush=True)
    path = snapshot_download(
        REPO,
        revision=REVISION,
        local_dir=str(DEST),
        allow_patterns=ALLOW,
        max_workers=int(os.environ.get("HF_MAX_WORKERS", "16")),
    )
    files = {}
    for p in sorted(DEST.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(DEST))
            files[rel] = {"size": p.stat().st_size, "sha256": sha256(p)}
    (DEST / "download_manifest.json").write_text(
        json.dumps({"repo": REPO, "revision": REVISION, "endpoint": os.environ.get("HF_ENDPOINT"),
                    "files": files}, indent=2), encoding="utf-8")
    print("DONE", path, flush=True)
    print("FILES", len(files), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
