"""Upload the paper-style D4 probe, export Flash prompts, submit the GPU job."""
import os
import paramiko

password = os.environ.get("HPC_PASS", "")
if not password:
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip()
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
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
pairs = [
    (r"\code\probes\d4_msj_paper.py", "/code/probes/d4_msj_paper.py"),
    (r"\jobs\d4_msj_paper.sbatch", "/jobs/d4_msj_paper.sbatch"),
    (r"\data\msj_paper_pairs.jsonl", "/data/msj_paper_pairs.jsonl"),
]
sftp = c.open_sftp()
for src, dst in pairs:
    sftp.put(local + src, base + dst)
sftp.close()

remote = r"""
cd ~/DSAA2012/probes_G
mkdir -p results/d4_msj_paper logs
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
"$PY" code/probes/d4_msj_paper.py --export-flash --out results/d4_msj_paper
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB jobs/d4_msj_paper.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R' | head -n 20
"""
_, stdout, stderr = c.exec_command(remote, timeout=300)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
sftp = c.open_sftp()
local_out = local + r"\results\d4_msj_paper\flash_prompts.jsonl"
os.makedirs(os.path.dirname(local_out), exist_ok=True)
sftp.get(base + "/results/d4_msj_paper/flash_prompts.jsonl", local_out)
sftp.close()
print("downloaded", local_out, os.path.getsize(local_out))
c.close()
