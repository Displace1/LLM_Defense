"""Print the current BBH job log. Password from HPC_PASS."""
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
cmd = r"""
squeue -u dsaa2012_065 -o '%.18i %.12j %.10M %R' -h
echo '-----'
tail -n 40 ~/DSAA2012/probes_G/logs/bbh_14292265.out
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=30)
print(stdout.read().decode("utf-8", "replace"))
c.close()
