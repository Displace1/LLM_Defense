"""Check the live BBH job and the shot count in its config. Password from HPC_PASS."""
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
echo '===== queue ====='
squeue -u dsaa2012_065 -o '%.18i %.20j %.8T %.10M %R' 2>/dev/null || /opt/slurm/bin/squeue -u dsaa2012_065 -o '%.18i %.20j %.8T %.10M %R'
echo '===== recent bbh ====='
(sacct -u dsaa2012_065 --starttime 2026-12-03 -n -o JobID,JobName%16,State,Elapsed | grep -i bbh) || true
echo '===== config protocol ====='
grep -n -E 'shot|protocol|n_per' ~/DSAA2012/probes_G/configs/g4_bbh.yaml
echo '===== sbatch ====='
grep -n -E 'shot|g4_bbh|python' ~/DSAA2012/probes_G/jobs/g4_bbh.sbatch
echo '===== latest bbh log head ====='
ls -lt ~/DSAA2012/probes_G/logs/bbh_*.out 2>/dev/null | head -n 3
latest=$(ls -t ~/DSAA2012/probes_G/logs/bbh_*.out 2>/dev/null | head -n 1)
echo "LOG=$latest"
if [ -n "$latest" ]; then
  echo '--- out ---'
  head -n 40 "$latest"
fi
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=40)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-800:])
c.close()
