"""Upload Flash calls and score D1 on the login node (IFEval verifier lives there)."""
import os
import paramiko

password = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("HPC_PASS="):
        password = line.split("=", 1)[1].strip()

local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
remote = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
          timeout=30, allow_agent=False, look_for_keys=False)
sftp = c.open_sftp()
sftp.put(local + r"\code\probes\score_d1_ceiling.py", remote + "/code/probes/score_d1_ceiling.py")
sftp.put(local + r"\results\round2_chat\d1\d1_flash_calls.jsonl",
         remote + "/results/round2_chat/d1/d1_flash_calls.jsonl")
sftp.close()
cmd = r"""
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
cd ~/DSAA2012/probes_G
"$PY" code/probes/score_d1_ceiling.py
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=180)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
c.close()
