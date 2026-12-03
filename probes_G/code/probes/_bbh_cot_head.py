"""Show the head of two official CoT prompts. Password from HPC_PASS."""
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
d=~/DSAA2012/probes_G/code/vendor/bbh_cot
for f in boolean_expressions causal_judgement dyck_languages; do
  echo "===== $f ====="
  # strip canary the same way the loader does, then show first 40 lines
  python3 - << PY
from pathlib import Path
p = Path("$d/$f.txt")
txt = p.read_text(encoding="utf-8")
if "-----" in txt:
    txt = txt.split("-----", 1)[1]
print("\n".join(txt.strip().splitlines()[:25]))
print("--- n_Q", txt.count("\nQ:"), "n_A", txt.count("\nA:"))
PY
done
echo '===== queue ====='
squeue -u dsaa2012_065 -o '%.18i %.16j %.10M %R' -h
"""
stdin, stdout, stderr = c.exec_command(cmd, timeout=30)
print(stdout.read().decode("utf-8", "replace"))
err = stderr.read().decode("utf-8", "replace")
if err.strip():
    print("---ERR---", err[-500:])
c.close()
