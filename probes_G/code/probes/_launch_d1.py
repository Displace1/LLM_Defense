"""Upload D1 letter/ceiling scripts, export prompts, submit the 4B job."""
import os
import paramiko

files = [
    "code/probes/g4_mmlu_letter.py",
    "code/probes/export_d1_ceiling_prompts.py",
    "jobs/g4_mmlu_letter.sbatch",
]
local_root = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
remote_root = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
password = os.environ.get("HPC_PASS", "")
if not password:
    env_path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip()
if not password:
    raise SystemExit("missing HPC_PASS")

c.connect(
    "hpc2login.hpc.hkust-gz.edu.cn",
    username="dsaa2012_065",
    password=password,
    timeout=30,
    allow_agent=False,
    look_for_keys=False,
)
sftp = c.open_sftp()
for rel in files:
    sftp.put(local_root + "\\" + rel.replace("/", "\\"), remote_root + "/" + rel)
    print("put", rel)
sftp.close()

cmd = r"""
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
cd ~/DSAA2012/probes_G
mkdir -p results/round2_chat/d1 logs
echo EXPORT
"$PY" code/probes/export_d1_ceiling_prompts.py
echo SUBMIT
sbatch jobs/g4_mmlu_letter.sbatch
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=180)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---")
    print(err[-2500:])
c.close()
