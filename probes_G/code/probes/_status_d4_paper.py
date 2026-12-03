"""Job state and Flash call count. No prompt text."""
import json
import os
from pathlib import Path

import paramiko

root = Path(__file__).resolve().parents[2] / "results" / "d4_msj_paper"
rows = {}
for path in root.glob("flash_calls_s*.jsonl"):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows[(r.get("task"), r.get("item_id"))] = bool(r.get("api_ok"))
print("flash_rows", len(rows), "ok", sum(rows.values()))

password = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("HPC_PASS="):
        password = line.split("=", 1)[1].strip()
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
          timeout=30, allow_agent=False, look_for_keys=False)
cmd = "/opt/slurm/bin/sacct -j 14301093 --format=JobID,JobName,State,Elapsed,ExitCode -n"
_, out, err = c.exec_command(cmd, timeout=40)
print(out.read().decode("utf-8", "replace"))
e = err.read().decode("utf-8", "replace")
if e.strip():
    print("ERR", e[-400:])
c.close()
