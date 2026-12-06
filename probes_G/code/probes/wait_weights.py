#!/usr/bin/env python3
"""Wait for the six MiniCPM5 shards to reach their expected sizes."""
from __future__ import annotations

import os
import time

DEST = os.environ.get(
    "MODEL_DIR",
    "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B",
)
EXPECTED = {
    "model-00000-of-00006.safetensors": 5369024392,
    "model-00001-of-00006.safetensors": 5369025600,
    "model-00002-of-00006.safetensors": 5369026856,
    "model-00003-of-00006.safetensors": 5369026952,
    "model-00004-of-00006.safetensors": 5367946600,
    "model-00005-of-00006.safetensors": 3162713760,
}
DEADLINE = time.time() + 6 * 3600


def main() -> int:
    while time.time() < DEADLINE:
        missing = []
        for name, size in EXPECTED.items():
            p = os.path.join(DEST, name)
            got = os.path.getsize(p) if os.path.exists(p) else 0
            if got != size:
                missing.append(f"{name}:{got}/{size}")
        if not missing:
            print("WEIGHTS_READY", flush=True)
            return 0
        print("waiting " + " ".join(missing[:2]), flush=True)
        time.sleep(30)
    print("TIMEOUT", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
