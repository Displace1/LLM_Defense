"""Fetch round2 D3/D4 outputs. Password from HPC_PASS."""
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
remote = r"""
cd ~/DSAA2012/probes_G
echo '== sacct =='
/opt/slurm/bin/sacct -j 14293454 --format=JobID,JobName,State,ExitCode,Elapsed -P
echo '== files =='
find results/round2_chat -type f \( -name '*.parquet' -o -name '*.json' -o -name '*.out' \) -printf '%s %p\n' | sort
echo '== log tail =='
ls -1 logs/d3d4_14293454.out logs/d3d4_14293454.err 2>/dev/null
tail -n 40 logs/d3d4_14293454.out 2>/dev/null
"""
_, stdout, stderr = c.exec_command(remote, timeout=40)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-1500:])

sftp = c.open_sftp()
local_root = r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat"
remote_root = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/results/round2_chat"
for sub in ("d3", "d4"):
    os.makedirs(os.path.join(local_root, sub), exist_ok=True)
    for name in sftp.listdir(remote_root + "/" + sub):
        if name.endswith(".parquet"):
            sftp.get(
                f"{remote_root}/{sub}/{name}",
                os.path.join(local_root, sub, name),
            )
            print("got", sub, name)
sftp.get(
    remote_root + "/summary_20261203_134544.json",
    os.path.join(local_root, "summary_20261203_134544.json"),
)
print("got summary")
sftp.close()
c.close()
