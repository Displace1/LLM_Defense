import os
import paramiko

password = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("HPC_PASS="):
        password = line.split("=", 1)[1].strip()

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(
    "hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
    timeout=30, allow_agent=False, look_for_keys=False,
)
cmd = "bash -lc 'cd ~/DSAA2012/probes_G && sbatch jobs/g4_mmlu_letter.sbatch && squeue -u dsaa2012_065'"
stdin, stdout, stderr = c.exec_command(cmd, timeout=40)
print(stdout.read().decode("utf-8", "replace"))
print(stderr.read().decode("utf-8", "replace")[-600:])
c.close()
