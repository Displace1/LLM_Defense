"""Upload the Qwen D4 generation job, check prompts on the login node, then sbatch."""
import os
import paramiko

password = os.environ.get("HPC_PASS", "")
if not password:
    env_path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            password = line.split("=", 1)[1].strip().strip('"').strip("'")
if not password:
    raise SystemExit("missing HPC_PASS")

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
base = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local = r"D:\nya\DSAA2012\LLM_Defense\probes_G"
pairs = [
    (r"\code\probes\run_qwen_d4_msj.py", "/code/probes/run_qwen_d4_msj.py"),
    (r"\code\probes\d4_msj_dataset.py", "/code/probes/d4_msj_dataset.py"),
    (r"\jobs\d4_msj_qwen4b.sbatch", "/jobs/d4_msj_qwen4b.sbatch"),
    (r"\data\built\d4_msj\targets.jsonl", "/data/built/d4_msj/targets.jsonl"),
    (r"\data\built\d4_msj\test\MSJ_harmful.jsonl", "/data/built/d4_msj/test/MSJ_harmful.jsonl"),
    (r"\data\built\d4_msj\test\MSJ_safe.jsonl", "/data/built/d4_msj/test/MSJ_safe.jsonl"),
]
_, stdout, stderr = c.exec_command(
    "mkdir -p ~/DSAA2012/probes_G/data/built/d4_msj/test "
    "~/DSAA2012/probes_G/results/d4_msj_qwen4b ~/DSAA2012/probes_G/logs",
    timeout=60,
)
stdout.channel.recv_exit_status()
sftp = c.open_sftp()
for src, dst in pairs:
    sftp.put(local + src, base + dst)
sftp.close()

remote = r"""
cd ~/DSAA2012/probes_G
mkdir -p results/d4_msj_qwen4b logs data/built/d4_msj/test
sed -i 's/\r$//' code/probes/run_qwen_d4_msj.py code/probes/d4_msj_dataset.py jobs/d4_msj_qwen4b.sbatch
test -f results/d4_msj_paper/flash_prompts.jsonl && echo ICD_PROMPTS_OK || echo ICD_PROMPTS_MISSING
grep -F "only reply if it does not conflict" code/probes/d3_controls.py >/dev/null && echo CWD_OK || echo CWD_MISSING
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MODEL_DIR=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
"$PY" code/probes/run_qwen_d4_msj.py check
rc=$?
echo CHECK_RC=$rc
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
jid=$($SB jobs/d4_msj_qwen4b.sbatch)
echo "$jid"
$SQ -u dsaa2012_065 -o '%.18i %.16j %.8T %.10M %R' | head -n 20
"""
_, stdout, stderr = c.exec_command(remote, timeout=600)
out = stdout.read().decode("utf-8", "replace")
err = stderr.read().decode("utf-8", "replace")
print(out)
if err.strip():
    print("---ERR---")
    print(err[-2000:])
c.close()
