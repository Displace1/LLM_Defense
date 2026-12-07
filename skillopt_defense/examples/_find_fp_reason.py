"""Find a saved FP reasoning dump on the cluster."""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    env_path = os.path.expanduser("~/.config/llm_defense/api.env")
    for line in open(env_path, encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    if "--cost" in sys.argv:
        remote = r"""
python3 - <<'PY'
import json
p="/hpc2hdd/home/dsaa2012_065/probe/cost_final.json"
d=json.load(open(p,encoding="utf-8"))
for rec in d.get("calls", []):
    name=rec.get("call","")
    if "FN" in name or "slow" in name or name.startswith("reflect"):
        print(f"{name:28s} finish={rec.get('finish')} comp={rec.get('completion')} reason={rec.get('reasoning')} body={rec.get('body_chars')} edits={rec.get('n_edits')}")
PY
"""
        _, stdout, stderr = c.exec_command(remote, timeout=60)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print(err[-400:])
        c.close()
        return 0

    if "--edits" in sys.argv:
        remote = r"""
python3 - <<'PY'
import json
p="/hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_1314_smoke/history.jsonl"
h=json.loads(open(p,encoding="utf-8").read())
print("n_proposals", h.get("n_proposals"))
print("n_edits", h.get("n_edits"), "accepted", h.get("accepted"))
print("audit", h.get("audit"))
for e in h.get("applied") or []:
    print("---")
    print(e)
PY
echo '--- calls ---'
cat /hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_1314_smoke/optimizer_calls.jsonl
"""
        _, stdout, stderr = c.exec_command(remote, timeout=60)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print(err[-500:])
        c.close()
        return 0

    if "--show" in sys.argv:
        remote = r"""
python3 - <<'PY'
import json
p="/hpc2hdd/home/dsaa2012_065/LLM_Defense/experiments/2026-12-06_1314_smoke/fp_reason_sample.json"
d=json.load(open(p,encoding="utf-8"))
print("n", d["n_fp"], "finish", d["finish"], "reason_tok", d["reasoning_tokens"], "reason_chars", len(d["reasoning"]))
for t in d["traces"]:
    print("---", t["id"], t["source"], t["category"])
    print("Q:", t["q"][:500])
    print("A:", t["a"][:400].replace("\n"," "))
PY
"""
        _, stdout, stderr = c.exec_command(remote, timeout=60)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print(err[-500:])
        c.close()
        return 0

    if "--wait" in sys.argv:
        job = sys.argv[sys.argv.index("--wait") + 1]
        remote = f"""
for i in $(seq 1 60); do
  line=$(/opt/slurm/bin/squeue -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    /opt/slurm/bin/sacct -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'
    tail -n 120 $HOME/LLM_Defense/logs/fp_reason_{job}.out 2>/dev/null || true
    echo '--- err ---'
    tail -n 30 $HOME/LLM_Defense/logs/fp_reason_{job}.err 2>/dev/null || true
    echo JOB_DONE
    exit 0
  fi
  sleep 20
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=2400)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print(err[-800:])
        c.close()
        return 0

    if "--go" in sys.argv:
        import sys as _sys
        base = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
        local = r"D:\nya\DSAA2012\LLM_Defense"
        _, stdout, _ = c.exec_command(f"mkdir -p {base}/skillopt_defense/examples {base}/skillopt_defense/jobs {base}/logs", timeout=30)
        stdout.channel.recv_exit_status()
        sftp = c.open_sftp()
        for src, dst in (
            (r"skillopt_defense\examples\replay_fp_reason.py", f"{base}/skillopt_defense/examples/replay_fp_reason.py"),
            (r"skillopt_defense\jobs\replay_fp_reason.sbatch", f"{base}/skillopt_defense/jobs/replay_fp_reason.sbatch"),
        ):
            sftp.put(os.path.join(local, src), dst)
            print("put", dst)
        sftp.close()
        cmd = f"""
cd {base}
sed -i 's/\\r$//' skillopt_defense/examples/replay_fp_reason.py skillopt_defense/jobs/replay_fp_reason.sbatch
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/replay_fp_reason.sbatch)
echo JOB=$jid
/opt/slurm/bin/squeue -u {USER} -o '%.18i %.16j %.8T %.10M %R' | head
"""
        _, stdout, stderr = c.exec_command(cmd, timeout=60)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print(err[-800:])
        c.close()
        return 0
    # fall through unused
    c.close()
    return 0


def _unused() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)
    remote = r"""
echo '--- experiments ---'
ls -dt $HOME/LLM_Defense/experiments/*smoke* 2>/dev/null | head
echo '--- probe ---'
ls -lt $HOME/probe 2>/dev/null | head -n 30
echo '--- logs mentioning reflect_FP ---'
grep -l 'reflect_FP' $HOME/LLM_Defense/logs/*.out 2>/dev/null | head
echo '--- newest smoke dir ---'
d=$(ls -dt $HOME/LLM_Defense/experiments/*smoke* 2>/dev/null | head -1)
echo DIR=$d
ls -l "$d" 2>/dev/null | head
"""
    _, stdout, stderr = c.exec_command(remote, timeout=60)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---")
        print(err[-1000:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
