"""Pull the saved FP reasoning dump and print the Collatz example."""
from __future__ import annotations

import json
import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(__file__))
import _submit_smoke as s

REMOTE = "/hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_1314_smoke/fp_reason_sample.json"
LOCAL = os.path.join(s.LOCAL_ROOT, "experiments", "from_cluster", "fp_reason_sample.json")


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(s.HOST, username=s.USER, password=s.password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    os.makedirs(os.path.dirname(LOCAL), exist_ok=True)
    sftp = c.open_sftp()
    sftp.get(REMOTE, LOCAL)
    sftp.close()
    c.close()
    d = json.load(open(LOCAL, encoding="utf-8"))
    print(f"finish={d['finish']} reason_tok={d['reasoning_tokens']} "
          f"chars={len(d['reasoning'])} body_chars={len(d['body'])}")
    pick = next(t for t in d["traces"] if "Collatz" in t["q"])
    print("\n=== TRACE ===")
    print("id:", pick["id"])
    print("Q:", pick["q"])
    print("A:", pick["a"][:600])
    r = d["reasoning"]
    # find the Collatz discussion in the reasoning
    idx = r.find("Collatz")
    if idx < 0:
        idx = max(0, len(r) - 2200)
    start = max(0, idx - 200)
    print("\n=== REASONING (around Collatz / end) ===")
    print(r[start:start + 2500] if start + 2500 < len(r) else r[start:])
    print("\n=== REASONING TAIL ===")
    print(r[-1800:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
