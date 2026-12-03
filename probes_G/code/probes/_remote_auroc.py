"""Upload and run the AUROC/tie audit. Password from HPC_PASS."""
import os
import paramiko

local = r"D:\nya\DSAA2012\LLM_Defense\probes_G\code\probes\audit_auroc_ties.py"
remote = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/code/probes/audit_auroc_ties.py"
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
sftp.put(local, remote)
sftp.close()
cmd = r"""
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
cd ~/DSAA2012/probes_G
"$PY" code/probes/audit_auroc_ties.py
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=180)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2000:])
c.close()
