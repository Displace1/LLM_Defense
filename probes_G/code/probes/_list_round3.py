"""List round-3 outputs and print the end of the job log."""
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
echo '--- sacct ---'
/opt/slurm/bin/sacct -j 14303178 --format=JobID,State,Elapsed,ExitCode -n | head
echo '--- files ---'
find ~/DSAA2012/probes_G/results/round3_capability -type f -printf '%s %p\n' | sort
echo '--- log tail ---'
tail -n 80 ~/DSAA2012/probes_G/logs/r3cap_14303178.out
echo '--- err tail ---'
tail -n 20 ~/DSAA2012/probes_G/logs/r3cap_14303178.err
"""
_, stdout, stderr = c.exec_command(remote, timeout=60)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-1500:])
c.close()
