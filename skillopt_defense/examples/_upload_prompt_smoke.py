"""Upload prompts.py and sbatch the existing smoke job."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import _submit_smoke as s
import paramiko

def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(s.HOST, username=s.USER, password=s.password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    local = os.path.join(s.LOCAL_ROOT, "skillopt_defense", "skillopt", "prompts.py")
    remote = s.REMOTE_ROOT + "/skillopt_defense/skillopt/prompts.py"
    sftp = c.open_sftp()
    sftp.put(local, remote)
    sftp.close()
    print(f"uploaded {os.path.getsize(local)} bytes")
    cmd = f"""
cd {s.REMOTE_ROOT}
sed -i 's/\\r$//' skillopt_defense/skillopt/prompts.py
grep -c "skip that trace" skillopt_defense/skillopt/prompts.py
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/smoke_hf.sbatch)
echo JOB=$jid
/opt/slurm/bin/squeue -u {s.USER} -o '%.18i %.20j %.8T %.10M %R' | head
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=60)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print(err[-800:])
    c.close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
