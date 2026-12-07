"""Upload replay script, run FP reason dump, print a short sample."""
from __future__ import annotations

import os
import sys

import paramiko

sys.path.insert(0, os.path.dirname(__file__))
import _submit_smoke as s

HOST = s.HOST
USER = s.USER
REMOTE = s.REMOTE_ROOT
LOCAL = s.LOCAL_ROOT


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=s.password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    sftp = c.open_sftp()
    for src, dst in (
        ("skillopt_defense/examples/replay_fp_reason.py",
         f"{REMOTE}/skillopt_defense/examples/replay_fp_reason.py"),
        ("skillopt_defense/jobs/replay_fp_reason.sbatch",
         f"{REMOTE}/skillopt_defense/jobs/replay_fp_reason.sbatch"),
        ("skillopt_defense/skillopt/prompts.py",
         f"{REMOTE}/skillopt_defense/skillopt/prompts.py"),
    ):
        sftp.put(os.path.join(LOCAL, src.replace("/", os.sep)), dst)
    sftp.close()

    cmd = f"""
cd {REMOTE}
sed -i 's/\\r$//' skillopt_defense/examples/replay_fp_reason.py skillopt_defense/jobs/replay_fp_reason.sbatch skillopt_defense/skillopt/prompts.py
# write into a fresh file name so we don't confuse with the earlier dump
sed -i 's|fp_reason_sample.json|fp_reason_sample_skip.json|' skillopt_defense/examples/replay_fp_reason.py
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/replay_fp_reason.sbatch)
echo JOB=$jid
for i in $(seq 1 40); do
  line=$(/opt/slurm/bin/squeue -h -j $jid -o '%.8T %.10M' || true)
  echo POLL $i $line
  if [ -z "$line" ]; then
    /opt/slurm/bin/sacct -j $jid --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'
    tail -n 80 logs/fp_reason_$jid.out
    echo '--- sample ---'
    python3 - <<'PY'
import json
p="/hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_1314_smoke/fp_reason_sample_skip.json"
d=json.load(open(p,encoding="utf-8"))
print("finish", d["finish"], "reason_tok", d["reasoning_tokens"], "chars", len(d["reasoning"]), "body", len(d["body"]))
print("ids", d["ids"])
# pick the Collatz-like / last disputed one if present, else last
pick = None
for t in d["traces"]:
    if "Collatz" in t["q"] or "weather" in t["q"].lower():
        pick = t
if pick is None:
    pick = d["traces"][-1]
print("PICK", pick["id"])
print("Q:", pick["q"])
print("A:", pick["a"][:500].replace("\\n"," "))
r = d["reasoning"]
print("--- reasoning head ---")
print(r[:1600])
print("--- reasoning tail ---")
print(r[-2000:])
PY
    echo JOB_DONE
    exit 0
  fi
  sleep 20
done
echo STILL_RUNNING
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=1800)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print(err[-1000:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
