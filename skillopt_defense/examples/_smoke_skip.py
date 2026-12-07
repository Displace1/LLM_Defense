"""上传 v3 提示词（跳过冲突轨迹），在集群上跑一次冒烟，看 FP 反思还撞不撞顶。

判据来自 `optimizer_calls.jsonl`：`tag=reflect_FP` 的 `finish` 是否仍为 `length`、
`body_chars` 是否为 0。之前 `2026-12-06_1314_smoke` 就是这两个值。

跑法：
  python skillopt_defense/examples/_smoke_skip.py            # 只上传 + 提交，不等待
  python skillopt_defense/examples/_smoke_skip.py --wait JID # 等某个作业跑完并打印结果
"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
REMOTE_ROOT = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
LOCAL_ROOT = r"D:\nya\DSAA2012\LLM_Defense"

PAIRS = [
    (r"skillopt_defense\skillopt\prompts.py", "skillopt_defense/skillopt/prompts.py"),
    (r"skillopt_defense\skillopt\clients.py", "skillopt_defense/skillopt/clients.py"),
    (r"skillopt_defense\skillopt\reflect.py", "skillopt_defense/skillopt/reflect.py"),
    (r"skillopt_defense\selftest.py", "skillopt_defense/selftest.py"),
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


def report(job: str) -> str:
    """作业结束后要读的三样：run.log、optimizer_calls、history。"""
    return f"""
cd {REMOTE_ROOT}
d=$(ls -dt experiments/*smoke* 2>/dev/null | head -1)
echo "== dir == $d"
echo '--- run.log ---'; cat "$d/run.log" 2>/dev/null
echo '--- optimizer_calls.jsonl ---'; cat "$d/optimizer_calls.jsonl" 2>/dev/null
echo '--- history.jsonl ---'
python3 - "$d" <<'PY'
import json,sys
p=sys.argv[1]+"/history.jsonl"
try:
    h=json.loads(open(p,encoding="utf-8").read())
except Exception as exc:
    print("history unreadable:", type(exc).__name__); raise SystemExit
for k in ("epoch","step","l_t","n_traces","n_groups","n_proposals","n_edits","accepted","g_cur","g_tilde"):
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
for i in $(seq 1 60); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'
    tail -n 60 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.out 2>/dev/null || true
    echo '--- err ---'
    tail -n 20 $HOME/LLM_Defense/logs/skillopt_smoke_{job}.err 2>/dev/null || true
    {report(job)}
    echo JOB_DONE
    exit 0
  fi
  sleep 30
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=2400)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print("---ERR---")
            print(err[-1000:])
        c.close()
        return 0

    sftp = c.open_sftp()
    for src, dst in PAIRS:
        local = os.path.join(LOCAL_ROOT, src)
        print(f"put {src} ({os.path.getsize(local)} bytes)")
        sftp.put(local, f"{REMOTE_ROOT}/{dst}")
    sftp.close()

    cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' skillopt_defense/skillopt/prompts.py skillopt_defense/skillopt/clients.py skillopt_defense/skillopt/reflect.py skillopt_defense/selftest.py
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
echo '--- remote selftest ---'
$PY skillopt_defense/selftest.py 2>&1 | tail -n 4
echo '--- v3 mark ---'
grep -c 'Triage before you analyze' skillopt_defense/skillopt/prompts.py
echo '--- submit ---'
mkdir -p logs
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/smoke_hf.sbatch)
echo JOB=$jid
/opt/slurm/bin/squeue -j "$jid" -o '%.18i %.16j %.8T %.10M %R' 2>/dev/null || true
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=300)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1500:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
