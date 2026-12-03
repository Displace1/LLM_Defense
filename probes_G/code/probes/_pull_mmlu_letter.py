"""Locate g4_mmlu_letter on the cluster and print paths. Password from HPC_PASS."""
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
echo '===== sacct ====='
sacct -u dsaa2012_065 --starttime 2026-12-03 -o JobID,JobName%24,State,ExitCode,Elapsed,End -n | grep -i -E 'mmlu|letter' || true
echo '===== find ====='
find ~/DSAA2012/probes_G -iname '*mmlu*letter*' -o -iname '*letter*mmlu*' 2>/dev/null | head -n 80
echo '===== results tree ====='
find ~/DSAA2012/probes_G/results -maxdepth 2 -type d -name '*mmlu*' -o -name '*letter*' 2>/dev/null
echo '===== logs ====='
ls -lt ~/DSAA2012/probes_G/logs 2>/dev/null | head -n 25
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=60)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-1500:])
c.close()
