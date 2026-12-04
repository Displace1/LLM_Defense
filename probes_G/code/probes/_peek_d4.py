"""See how far the running D4 paper job is, to estimate when round 3 can start."""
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
    "hpc2login.hpc.hkust-gz.edu.cn", username="dsaa2012_065", password=password,
    timeout=30, allow_agent=False, look_for_keys=False,
)
remote = r"""
echo '--- sbatch time ---'
grep -E 'time|SBATCH -t' ~/DSAA2012/probes_G/jobs/d4_msj_paper.sbatch | head
echo '--- out tail ---'
ls -1 ~/DSAA2012/probes_G/logs/d4*.out ~/DSAA2012/probes_G/logs/*14301093* 2>/dev/null | head
tail -n 25 ~/DSAA2012/probes_G/logs/*14301093*.out 2>/dev/null | tail -n 25
echo '--- parquet ---'
ls -l ~/DSAA2012/probes_G/results/d4_msj_paper/d4/*.parquet 2>/dev/null
"""
_, stdout, _ = c.exec_command(remote, timeout=60)
print(stdout.read().decode("utf-8", "replace"))
c.close()
