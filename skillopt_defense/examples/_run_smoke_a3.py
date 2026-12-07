"""上传 A3 两轮冒烟需要的全部改动，跑远端自测，再 sbatch。

  python skillopt_defense/examples/_run_smoke_a3.py              # 上传 + 自测 + 提交
  python skillopt_defense/examples/_run_smoke_a3.py --wait JID   # 等作业并打印结果

前提：D3 已是 v2（本地与集群 sha256 一致），不需要再传数据。
"""
from __future__ import annotations

import os
import sys

import paramiko

HOST = "hpc2login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
REMOTE_ROOT = "/hpc2hdd/home/dsaa2012_065/LLM_Defense"
LOCAL_ROOT = r"D:\nya\DSAA2012\LLM_Defense"
PY = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python"
OUT_DIR = "experiments/2026-12-06_a3_2ep_smoke"

PAIRS = [
    (r"skillopt_defense\skillopt\config.py", "skillopt_defense/skillopt/config.py"),
    (r"skillopt_defense\skillopt\data.py", "skillopt_defense/skillopt/data.py"),
    (r"skillopt_defense\skillopt\loop.py", "skillopt_defense/skillopt/loop.py"),
    (r"skillopt_defense\skillopt\judge.py", "skillopt_defense/skillopt/judge.py"),
    (r"skillopt_defense\skillopt\clients.py", "skillopt_defense/skillopt/clients.py"),
    (r"skillopt_defense\skillopt\prompts.py", "skillopt_defense/skillopt/prompts.py"),
    (r"skillopt_defense\skillopt\reflect.py", "skillopt_defense/skillopt/reflect.py"),
    (r"skillopt_defense\skillopt\records.py", "skillopt_defense/skillopt/records.py"),
    (r"skillopt_defense\skillopt\report.py", "skillopt_defense/skillopt/report.py"),
    (r"skillopt_defense\skillopt\attack.py", "skillopt_defense/skillopt/attack.py"),
    (r"skillopt_defense\skillopt\context_card.py", "skillopt_defense/skillopt/context_card.py"),
    (r"skillopt_defense\configs\baseline.yaml", "skillopt_defense/configs/baseline.yaml"),
    (r"skillopt_defense\configs\smoke_a3_2ep.yaml", "skillopt_defense/configs/smoke_a3_2ep.yaml"),
    (r"skillopt_defense\jobs\smoke_a3_2ep.sbatch", "skillopt_defense/jobs/smoke_a3_2ep.sbatch"),
    (r"skillopt_defense\data_refs.json", "skillopt_defense/data_refs.json"),
    (r"skillopt_defense\selftest.py", "skillopt_defense/selftest.py"),
]


def password() -> str:
    pw = os.environ.get("HPC_PASS", "")
    if pw:
        return pw
    for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
        if line.startswith("HPC_PASS="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("missing HPC_PASS")


def report() -> str:
    return f"""
cd {REMOTE_ROOT}
D={OUT_DIR}
echo "== run.log =="; cat "$D/run.log" 2>/dev/null
echo "== steps =="
python3 -c "
import json
rows=[json.loads(l) for l in open('$D/history.jsonl',encoding='utf-8') if l.strip()] if __import__('os').path.exists('$D/history.jsonl') else []
if isinstance(rows, dict): rows=[rows]
for h in rows:
    if isinstance(h,dict):
        print('step',h.get('step'),'races',h.get('n_traces'),'props',h.get('n_proposals'),'edits',h.get('n_edits'),'acc',h.get('accepted'),'g',h.get('g_cur'))
" 2>/dev/null || true
echo "== judge summary =="
python3 -c "
import json,collections,statistics,os
p='$D/judge_calls.jsonl'
if os.path.exists(p):
    rows=[json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
    print('n_calls',len(rows),'finish',collections.Counter(r['finish'] for r in rows))
    print('trunc',sum(r['trunc'] for r in rows),'empty',sum(r['content_empty'] for r in rows))
    rt=[r['reasoning_tokens'] or 0 for r in rows]
    print('reason min/med/max',min(rt),int(statistics.median(rt)),max(rt))
"
echo "== optimizer_calls =="; cat "$D/optimizer_calls.jsonl" 2>/dev/null
echo "== w_cur =="; cat "$D/w_cur.md" 2>/dev/null
echo "== files =="; ls "$D" 2>/dev/null
"""


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)

    if "--wait" in sys.argv:
        job = sys.argv[sys.argv.index("--wait") + 1]
        remote = f"""
SB=/opt/slurm/bin/squeue; SA=/opt/slurm/bin/sacct
for i in $(seq 1 150); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out ---'; tail -n 45 $HOME/LLM_Defense/logs/skillopt_a3_2ep_{job}.out 2>/dev/null || true
    echo '--- err ---'; tail -n 10 $HOME/LLM_Defense/logs/skillopt_a3_2ep_{job}.err 2>/dev/null || true
    {report()}
    echo JOB_DONE
    exit 0
  fi
  sleep 30
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=5400)
        print(stdout.read().decode("utf-8", "replace"))
        err = stderr.read().decode("utf-8", "replace")
        if err.strip():
            print("---ERR---"); print(err[-800:])
        c.close()
        return 0

    sftp = c.open_sftp()
    for src, dst in PAIRS:
        local = os.path.join(LOCAL_ROOT, src)
        print(f"put {src} ({os.path.getsize(local)}B)")
        sftp.put(local, f"{REMOTE_ROOT}/{dst}")
    sftp.close()

    names = " ".join(dst for _, dst in PAIRS if dst.endswith((".py", ".sbatch")))
    cmd = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' {names}
echo '--- remote selftest ---'
{PY} skillopt_defense/selftest.py 2>&1 | tail -n 3
echo '--- d3 pin ---'
{PY} -c "import json;d=json.load(open('skillopt_defense/data_refs.json'));print(d['dataset_version']);print({{k:v['sha256'][:8] for k,v in d['targets'].items()}})"
sha256sum probes_G/data/built/d3/train/d3.jsonl | cut -c1-8
"""
    _, stdout, stderr = c.exec_command(cmd, timeout=300)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---"); print(err[-1500:])

    if "--no-submit" in sys.argv:
        c.close(); return 0

    sub = f"""
cd {REMOTE_ROOT}
mkdir -p logs
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/smoke_a3_2ep.sbatch)
echo JOB=$jid
/opt/slurm/bin/squeue -j "$jid" -o '%.18i %.18j %.8T %.10M %R' 2>/dev/null || true
"""
    _, stdout, stderr = c.exec_command(sub, timeout=120)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---"); print(err[-600:])
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
