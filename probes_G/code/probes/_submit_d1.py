"""Find sbatch, submit the letter job, download the prompt jsonl."""
import os
import paramiko

password = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("HPC_PASS="):
        password = line.split("=", 1)[1].strip()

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
cmd = r"""
bash -lc 'echo PATH=$PATH; type sbatch || true; ls /opt/slurm*/bin/sbatch /usr/bin/sbatch 2>/dev/null; find /opt /usr/local -name sbatch -type f 2>/dev/null | head'
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=40)
print(stdout.read().decode("utf-8", "replace"))
print(stderr.read().decode("utf-8", "replace")[-800:])

sftp = c.open_sftp()
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat\d1\d1_ceiling_prompts.jsonl"
os.makedirs(os.path.dirname(local), exist_ok=True)
sftp.get(
    "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/round2_chat/d1/d1_ceiling_prompts.jsonl",
    local,
)
print("downloaded", os.path.getsize(local))
sftp.close()
c.close()
