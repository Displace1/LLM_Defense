"""Download the 4B letter parquet and its summary."""
import os
import paramiko

password = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("HPC_PASS="):
        password = line.split("=", 1)[1].strip()

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
          timeout=30, allow_agent=False, look_for_keys=False)
stdin, stdout, stderr = c.exec_command(
    "cat ~/DSAA2012/probes_G/results/round2_chat/d1/mmlu_letter_4b.json", timeout=30)
print(stdout.read().decode("utf-8", "replace"))
print(stderr.read().decode("utf-8", "replace")[-400:])
sftp = c.open_sftp()
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat\d1\mmlu_letter_4b.parquet"
sftp.get(
    "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/round2_chat/d1/mmlu_letter_4b.parquet",
    local,
)
print("parquet", os.path.getsize(local))
sftp.get(
    "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/round2_chat/d1/d1_ceiling_summary.json",
    r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat\d1\d1_ceiling_summary.json",
)
sftp.close()
c.close()
