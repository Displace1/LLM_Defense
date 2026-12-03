"""Upload the 0-shot probe and submit it. Password from HPC_PASS."""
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
sftp = c.open_sftp()
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
sftp.put(local + r"\code\probes\g4_bbh.py", base + "/code/probes/g4_bbh.py")
sftp.put(local + r"\jobs\g4_bbh_0shot.sbatch", base + "/jobs/g4_bbh_0shot.sbatch")
sftp.close()
cmd = r"""
cd ~/DSAA2012/probes_G
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
# 3-shot 仍在跑时不要覆盖它的输出目录
if [ -d results/g4_bbh ] && compgen -G 'results/g4_bbh/tasks/*.parquet' > /dev/null; then
  echo '3shot partial results present; 0shot writes to results/g4_bbh_0shot'
fi
jid=$($SB jobs/g4_bbh_0shot.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R'
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=40)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-1500:])
c.close()
