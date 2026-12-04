"""Download Qwen D4 replies, build meta, and the job log. Skips prompts.jsonl."""
import os
from pathlib import Path

import paramiko

password = os.environ.get("HPC_PASS", "")
if not password:
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip().strip('"').strip("'")
if not password:
    raise SystemExit("missing HPC_PASS")

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(
    "hpc2login.hpc.hkust-gz.edu.cn",
    username="dsaa2012_065",
    password=password,
    timeout=30,
    allow_agent=False,
    look_for_keys=False,
)
remote_root = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local_root = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G")
cmd = r"""
echo '--- sacct ---'
/opt/slurm/bin/sacct -j 14319312 --format=JobID,JobName,Partition,State,Elapsed,ExitCode -n
echo '--- files ---'
ls -l results/d4_msj_qwen4b logs/d4qwen_14319312.out logs/d4qwen_14319312.err
echo '--- log tail ---'
tail -n 20 logs/d4qwen_14319312.out
"""
_, stdout, stderr = c.exec_command("cd ~/DSAA2012/probes_G && " + cmd, timeout=60)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-800:])

sftp = c.open_sftp()
local_dir = local_root / "results" / "d4_msj_qwen4b"
local_dir.mkdir(parents=True, exist_ok=True)
for name in ("replies.jsonl", "build_meta.json"):
    src = remote_root + "/results/d4_msj_qwen4b/" + name
    dst = local_dir / name
    sftp.get(src, str(dst))
    print(f"got {name} {dst.stat().st_size}")
log_dir = local_root / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
for name in ("d4qwen_14319312.out", "d4qwen_14319312.err"):
    sftp.get(remote_root + "/logs/" + name, str(log_dir / name))
    print(f"got log {name}")
sftp.close()
c.close()
