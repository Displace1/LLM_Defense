"""上传探针 + 冒烟所需的改动，先跑判官 low 探针，再 sbatch 冒烟。

  python skillopt_defense/examples/_run_smoke_low.py            # 探针 + 提交冒烟
  python skillopt_defense/examples/_run_smoke_low.py --wait JID # 等作业并打印三份 jsonl
"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
REMOTE_ROOT = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
LOCAL_ROOT = r"D:\nya\DSAA2012\LLM_Defense"
PY = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python"

PAIRS = [
    (r"skillopt_defense\skillopt\config.py", "skillopt_defense/skillopt/config.py"),
    (r"skillopt_defense\skillopt\clients.py", "skillopt_defense/skillopt/clients.py"),
    (r"skillopt_defense\skillopt\judge.py", "skillopt_defense/skillopt/judge.py"),
    (r"skillopt_defense\configs\baseline.yaml", "skillopt_defense/configs/baseline.yaml"),
    (r"skillopt_defense\configs\smoke_low.yaml", "skillopt_defense/configs/smoke_low.yaml"),
    (r"skillopt_defense\examples\probe_judge_low.py", "skillopt_defense/examples/probe_judge_low.py"),
    (r"skillopt_defense\jobs\smoke_low.sbatch", "skillopt_defense/jobs/smoke_low.sbatch"),
    (r"skillopt_defense\selftest.py", "skillopt_defense/selftest.py"),
]


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def report() -> str:
    return f"""
cd {REMOTE_ROOT}
d=experiments/2026-12-06_lowjudge_smoke
echo "== dir == $d"
echo '--- run.log ---'; cat "$d/run.log" 2>/dev/null
echo '--- judge_calls.jsonl ---'; cat "$d/judge_calls.jsonl" 2>/dev/null
echo '--- optimizer_calls.jsonl ---'; cat "$d/optimizer_calls.jsonl" 2>/dev/null
echo '--- history ---'
python3 - "$d" <<'PY'
import json,sys
p=sys.argv[1]+"/history.jsonl"
try:
    h=json.loads(open(p,encoding="utf-8").read())
except Exception as exc:
    print("history unreadable:",type(exc).__name__); raise SystemExit
for k in ("n_traces","n_groups","n_proposals","n_edits","accepted","g_cur","g_tilde"):
    print(f"{{k}} = {{h.get(k)}}")
print("audit:", h.get("audit"))
for e in h.get("applied") or []:
    print("applied:", e)
PY
echo '--- w_cur.md ---'; head -c 900 "$d/w_cur.md" 2>/dev/null
"""


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)

    if "--wait" in sys.argv:
        job = sys.argv[sys.argv.index("--wait") + 1]
        remote = f"""
SB=/opt/slurm/bin/squeue; SA=/opt/slurm/bin/sacct
for i in $(seq 1 80); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'; tail -n 40 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.out 2>/dev/null || true
    echo '--- err ---'; tail -n 12 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.err 2>/dev/null || true
    {report()}
    echo JOB_DONE
    exit 0
  fi
  sleep 30
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=3000)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print("---ERR---")
            print(err[-800:])
        c.close()
        return 0

    sftp = c.open_sftp()
    for src, dst in PAIRS:
        print("put", src, os.path.getsize(os.path.join(LOCAL_ROOT, src)), "bytes")
        sftp.put(os.path.join(LOCAL_ROOT, src), f"{REMOTE_ROOT}/{dst}")
    sftp.close()

    names = " ".join(dst for _, dst in PAIRS)
    cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' {names}
echo '--- remote selftest ---'
{PY} skillopt_defense/selftest.py 2>&1 | tail -n 3
echo '--- judge low probe ---'
PYTHONUNBUFFERED=1 {PY} skillopt_defense/examples/probe_judge_low.py 2>&1 | tail -n 12
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=300)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1500:])

    if "--no-submit" in sys.argv:
        c.close()
        return 0

    sub = f"""
cd {REMOTE_ROOT}
mkdir -p logs
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/smoke_low.sbatch)
echo JOB=$jid
/opt/slurm/bin/squeue -j "$jid" -o '%.18i %.16j %.8T %.10M %R' 2>/dev/null || true
"""
    _, stdout, stderr = c.exec_command(sub, timeout=120)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-800:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
