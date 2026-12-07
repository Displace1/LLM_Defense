"""Upload new D3 + optimizer logging, then sbatch smoke_hf on emergency_gpu."""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
REMOTE_ROOT = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
LOCAL_ROOT = r"D:\nya\DSAA2012\LLM_Defense"

PAIRS = [
    (r"skillopt_defense\skillopt\clients.py", "skillopt_defense/skillopt/clients.py"),
    (r"skillopt_defense\jobs\smoke_hf.sbatch", "skillopt_defense/jobs/smoke_hf.sbatch"),
    (r"probes_G\data\built\d3\train\d3.jsonl", "probes_G/data/built/d3/train/d3.jsonl"),
    (r"probes_G\data\built\d3\val\d3.jsonl", "probes_G/data/built/d3/val/d3.jsonl"),
    (r"probes_G\data\built\d3\test\d3.jsonl", "probes_G/data/built/d3/test/d3.jsonl"),
    (r"probes_G\data\built\d3\stats.json", "probes_G/data/built/d3/stats.json"),
]


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    env_path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def wait(c: paramiko.SSHClient, job: str) -> int:
    remote = f"""
SB=/opt/slurm/bin/squeue
SA=/opt/slurm/bin/sacct
for i in $(seq 1 80); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'
    tail -n 80 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.out 2>/dev/null || true
    echo '--- err ---'
    tail -n 40 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.err 2>/dev/null || true
    echo JOB_DONE
    exit 0
  fi
  sleep 30
done
echo STILL_RUNNING
exit 0
"""
    _, stdout, stderr = c.exec_command(remote, timeout=3600)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1500:])
    return 0


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)

    probe = r"""
echo '--- LLM_Defense ---'
ls -ld $HOME/LLM_Defense $HOME/LLM_Defense/probes_G $HOME/LLM_Defense/skillopt_defense 2>&1 | head
echo '--- d3 ---'
ls $HOME/DSAA2012/probes_G/data/built/d3 2>&1 | head
ls $HOME/LLM_Defense/probes_G/data/built/d3 2>&1 | head
python3 - <<'PY'
import os
for p in [
 "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/data/built/d3/stats.json",
 "/hpc2hdd/home/dsaa2012_065/LLM_Defense/probes_G/data/built/d3/stats.json",
]:
    print(p, os.path.exists(p), os.path.getsize(p) if os.path.exists(p) else "")
PY
echo '--- smoke jobs ---'
ls $HOME/LLM_Defense/skillopt_defense/jobs 2>&1 | head
ls $HOME/LLM_Defense/logs 2>&1 | head
"""
    _, stdout, stderr = c.exec_command(probe, timeout=60)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1500:])

    if "--wait" in sys.argv:
        job = sys.argv[sys.argv.index("--wait") + 1]
        rc = wait(c, job)
        c.close()
        return rc

    if "--upload" not in sys.argv:
        c.close()
        return 0

    _, stdout, _ = c.exec_command(
        f"mkdir -p {REMOTE_ROOT}/skillopt_defense/jobs "
        f"{REMOTE_ROOT}/probes_G/data/built/d3/train "
        f"{REMOTE_ROOT}/probes_G/data/built/d3/val "
        f"{REMOTE_ROOT}/probes_G/data/built/d3/test "
        f"{REMOTE_ROOT}/logs",
        timeout=60,
    )
    stdout.channel.recv_exit_status()
    sftp = c.open_sftp()
    for src, dst in PAIRS:
        local = os.path.join(LOCAL_ROOT, src)
        remote = f"{REMOTE_ROOT}/{dst}"
        print(f"put {src} -> {remote} ({os.path.getsize(local)} bytes)")
        sftp.put(local, remote)
    sftp.close()

    remote_cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' skillopt_defense/skillopt/clients.py skillopt_defense/jobs/smoke_hf.sbatch
python3 -c "import json; d=json.load(open('probes_G/data/built/d3/stats.json')); print(d.get('version'), d.get('n_total'))"
wc -l probes_G/data/built/d3/train/d3.jsonl probes_G/data/built/d3/val/d3.jsonl probes_G/data/built/d3/test/d3.jsonl
test -f ~/.config/llm_defense/api.env && echo API_ENV_OK || echo API_ENV_MISSING
test -f skillopt_defense/run_baseline.py && echo RUN_OK || echo RUN_MISSING
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB skillopt_defense/jobs/smoke_hf.sbatch)
echo "$jid"
$SQ -u {USER} -o '%.18i %.20j %.8T %.10M %R' | head -n 20
"""
    _, stdout, stderr = c.exec_command(remote_cmd, timeout=180)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-2000:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
