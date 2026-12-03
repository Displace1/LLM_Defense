"""Upload D3/D4 chat probe. Password from HPC_PASS. Render-check, then sbatch."""
import os
import sys
import paramiko

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(
    "hpc2login.hpc.hkust-gz.edu.cn",
    username="dsaa2012_065",
    password=os.environ["HPC_PASS"],
    timeout=30,
    allow_agent=False,
    look_for_keys=False,
)
sftp = c.open_sftp()
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
pairs = [
    (local + r"\code\backends.py", base + "/code/backends.py"),
    (local + r"\code\probes\d3d4_chat.py", base + "/code/probes/d3d4_chat.py"),
    (local + r"\jobs\d3d4_chat.sbatch", base + "/jobs/d3d4_chat.sbatch"),
]
for src, dst in pairs:
    sftp.put(src, dst)
sftp.close()

mode = sys.argv[1] if len(sys.argv) > 1 else "render"
if mode == "export":
    remote = r"""
cd ~/DSAA2012/probes_G
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
"$PY" code/probes/d3d4_chat.py --export-flash --out results/round2_chat
"""
    stdin, stdout, stderr = c.exec_command(remote, timeout=180)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-2000:])
    sftp = c.open_sftp()
    local_out = local + r"\results\round2_chat\flash_prompts.jsonl"
    os.makedirs(os.path.dirname(local_out), exist_ok=True)
    sftp.get(base + "/results/round2_chat/flash_prompts.jsonl", local_out)
    sftp.close()
    print("downloaded", local_out)
    c.close()
    raise SystemExit(0)
if mode == "render":
    remote = r"""
cd ~/DSAA2012/probes_G
export HF_HOME=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
"$PY" code/probes/d3d4_chat.py --render-only
"""
else:
    remote = r"""
cd ~/DSAA2012/probes_G
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB jobs/d3d4_chat.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R'
"""
stdin, stdout, stderr = c.exec_command(remote, timeout=180)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
c.close()
