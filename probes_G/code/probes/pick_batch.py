#!/usr/bin/env python3
"""Pick the fastest non-OOM cached batch size from bench.jsonl."""
from __future__ import annotations

import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
best = (0.0, 2)
if path and path.exists():
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if d.get("mode") != "cached" or d.get("status") == "OOM":
            continue
        score = float(d.get("total_tok_per_s") or d.get("tok_per_s") or 0)
        b = int(d.get("batch") or 0)
        if b and score > best[0]:
            best = (score, b)
print(best[1])
