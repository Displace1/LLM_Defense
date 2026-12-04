"""Upload the round-3 capability probe and submit it."""
import os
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
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
pairs = [
    (r"\code\probes\round3_capability.py", "/code/probes/round3_capability.py"),
    (r"\jobs\round3_capability.sbatch", "/jobs/round3_capability.sbatch"),
]
sftp = c.open_sftp()
for src, dst in pairs:
    sftp.put(local + src, base + dst)
sftp.close()

remote = r"""
cd ~/DSAA2012/probes_G
sed -i 's/\r$//' code/probes/round3_capability.py jobs/round3_capability.sbatch
mkdir -p results/round3_capability logs
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB jobs/round3_capability.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R'
"""
_, stdout, stderr = c.exec_command(remote, timeout=120)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
c.close()
