"""Upload refusal probe, export Flash prompts, submit the GPU job."""
import os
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
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
pairs = [
    (r"\code\probes\refusal_judge.py", "/code/probes/refusal_judge.py"),
    (r"\code\probes\d3d4_refuse.py", "/code/probes/d3d4_refuse.py"),
    (r"\jobs\d3d4_refuse.sbatch", "/jobs/d3d4_refuse.sbatch"),
]
sftp = c.open_sftp()
for src, dst in pairs:
    sftp.put(local + src, base + dst)
sftp.close()

remote = r"""
cd ~/DSAA2012/probes_G
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
"$PY" code/probes/d3d4_refuse.py --export-flash --out results/round2_refusal
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB jobs/d3d4_refuse.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R'
"""
_, stdout, stderr = c.exec_command(remote, timeout=180)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
sftp = c.open_sftp()
local_out = local + r"\results\round2_refusal\flash_prompts.jsonl"
os.makedirs(os.path.dirname(local_out), exist_ok=True)
sftp.get(base + "/results/round2_refusal/flash_prompts.jsonl", local_out)
sftp.close()
print("downloaded", local_out)
c.close()
