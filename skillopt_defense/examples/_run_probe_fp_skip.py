"""上传 probe_fp_skip 并在 emergency_gpu 上跑，作业结束后把 json 拉回本地。

  python skillopt_defense/examples/_run_probe_fp_skip.py            # 提交 + 等待
  python skillopt_defense/examples/_run_probe_fp_skip.py --pull     # 只拉结果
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
    (r"skillopt_defense\examples\probe_fp_skip.py", "skillopt_defense/examples/probe_fp_skip.py"),
    (r"skillopt_defense\jobs\probe_fp_skip.sbatch", "skillopt_defense/jobs/probe_fp_skip.sbatch"),
]
REMOTE_JSON = f"{REMOTE_ROOT}/experiments/from_cluster/fp_skip_probe.json"
LOCAL_JSON = os.path.join(LOCAL_ROOT, "experiments", "from_cluster", "fp_skip_probe.json")


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def pull(c: paramiko.SSHClient) -> None:
    os.makedirs(os.path.dirname(LOCAL_JSON), exist_ok=True)
    sftp = c.open_sftp()
    sftp.get(REMOTE_JSON, LOCAL_JSON)
    sftp.close()
    print("pulled", LOCAL_JSON, os.path.getsize(LOCAL_JSON), "bytes")


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)

    if "--pull" in sys.argv:
        pull(c)
        c.close()
        return 0

    sftp = c.open_sftp()
    for src, dst in PAIRS:
        print("put", src)
        sftp.put(os.path.join(LOCAL_ROOT, src), f"{REMOTE_ROOT}/{dst}")
    sftp.close()

    cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' skillopt_defense/examples/probe_fp_skip.py skillopt_defense/jobs/probe_fp_skip.sbatch
mkdir -p logs experiments/from_cluster
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/probe_fp_skip.sbatch)
echo JOB=$jid
SB=/opt/slurm/bin/squeue; SA=/opt/slurm/bin/sacct
for i in $(seq 1 80); do
  line=$($SB -h -j "$jid" -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j "$jid" --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'; tail -n 70 logs/fp_skip_$jid.out 2>/dev/null || true
    echo '--- err ---'; tail -n 20 logs/fp_skip_$jid.err 2>/dev/null || true
    echo JOB_DONE
    exit 0
  fi
  sleep 30
done
echo STILL_RUNNING
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=3000)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1200:])
    try:
        pull(c)
    except Exception as exc:                            # noqa: BLE001
        print("pull 失败（作业可能没跑到写文件）：", type(exc).__name__, exc)
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
