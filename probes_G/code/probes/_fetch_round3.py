"""Download round-3 results, rendered prompts, summary, and the job log."""
import os
from pathlib import Path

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
sftp = c.open_sftp()
remote_root = "/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G"
local_root = Path(r"D:\nya\DSAA2012\LLM_Defense\probes_G")


def walk(remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    for ent in sftp.listdir_attr(remote_dir):
        r = remote_dir + "/" + ent.filename
        loc = local_dir / ent.filename
        if ent.st_mode & 0o40000:
            walk(r, loc)
        else:
            sftp.get(r, str(loc))
            print(f"{ent.st_size:8d}  {loc.relative_to(local_root)}")


walk(remote_root + "/results/round3_capability", local_root / "results" / "round3_capability")
log_dir = local_root / "logs"
log_dir.mkdir(parents=True, exist_ok=True)
for name in ("r3cap_14303178.out", "r3cap_14303178.err"):
    sftp.get(remote_root + "/logs/" + name, str(log_dir / name))
    print("log", name)
sftp.close()
c.close()
