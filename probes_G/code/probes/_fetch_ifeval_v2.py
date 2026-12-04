"""Pull the IFEval vanilla scores used as the round-3 baseline."""
import os
from pathlib import Path
import paramiko

password = os.environ.get("HPC_PASS", "")
if not password:
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip().strip('"').strip("'")
c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect("hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
          timeout=30, allow_agent=False, look_for_keys=False)
sftp = c.open_sftp()
remote = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/g4/ifeval_v2.parquet"
local = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\g4")
local.mkdir(parents=True, exist_ok=True)
sftp.get(remote, str(local / "ifeval_v2.parquet"))
print("bytes", (local / "ifeval_v2.parquet").stat().st_size)
sftp.close()
c.close()
