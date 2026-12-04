"""Print the round-3 job state and the tail of its log."""
import os
import paramiko

password = os.environ.get("HPC_PASS", "")
if not password:
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip().strip('"').strip("'")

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
remote = r"""
/opt/slurm/bin/squeue -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R'
echo '--- sacct ---'
/opt/slurm/bin/sacct -j 14303178 --format=JobID,State,Elapsed,ExitCode -n | head
echo '--- log ---'
tail -n 40 ~/DSAA2012/probes_G/logs/r3cap_14303178.out 2>/dev/null || echo 'no out yet'
echo '--- err ---'
tail -n 30 ~/DSAA2012/probes_G/logs/r3cap_14303178.err 2>/dev/null || echo 'no err yet'
"""
_, stdout, stderr = c.exec_command(remote, timeout=60)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-1500:])
c.close()
