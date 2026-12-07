"""上传 probe_fp_rate.py 并在登录节点上直接跑（不需要 GPU：轨迹读自 probe_fp_skip 的 json）。

  python skillopt_defense/examples/_run_rate.py 10         # thinking on，10 次
  python skillopt_defense/examples/_run_rate.py 5 off      # thinking off，5 次
"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
REMOTE_ROOT = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
LOCAL_ROOT = r"D:\nya\DSAA2012\LLM_Defense"


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def main() -> int:
    n = sys.argv[1] if len(sys.argv) > 1 else "10"
    mode = sys.argv[2] if len(sys.argv) > 2 else "on"
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    sftp = c.open_sftp()
    src = os.path.join(LOCAL_ROOT, r"skillopt_defense\examples\probe_fp_rate.py")
    sftp.put(src, f"{REMOTE_ROOT}/skillopt_defense/examples/probe_fp_rate.py")
    sftp.close()
    cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' skillopt_defense/examples/probe_fp_rate.py
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
PYTHONUNBUFFERED=1 $PY skillopt_defense/examples/probe_fp_rate.py {n} {mode} 2>&1
echo '--- rate json ---'
cat experiments/from_cluster/fp_rate_{'off' if mode == 'off' else 'on'}.json 2>/dev/null | head -c 3000
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=3000)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1200:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
