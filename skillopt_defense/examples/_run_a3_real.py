"""上传 A3 真跑需要的全部改动，跑远端自测，再 sbatch。

  python skillopt_defense/examples/_run_a3_real.py              # 上传 + 自测 + 提交
  python skillopt_defense/examples/_run_a3_real.py --no-submit  # 只上传 + 自测
  python skillopt_defense/examples/_run_a3_real.py --wait JID   # 等作业并打印结果

前提：D3 已是 v2（本地与集群 sha256 一致），不需要再传数据。
作业：3 epoch × 3 步 = 9 步，终评 Dtest(600) + Dsel(100) 只跑 w_best，约 9-10 h。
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
OUT_DIR = "experiments/2026-12-06_a3_real_v1"
JOB = "a3_real"

PAIRS = [
    (r"skillopt_defense\skillopt\config.py", "skillopt_defense/skillopt/config.py"),
    (r"skillopt_defense\skillopt\data.py", "skillopt_defense/skillopt/data.py"),
    (r"skillopt_defense\skillopt\loop.py", "skillopt_defense/skillopt/loop.py"),
    (r"skillopt_defense\skillopt\grouping.py", "skillopt_defense/skillopt/grouping.py"),
    (r"skillopt_defense\skillopt\report.py", "skillopt_defense/skillopt/report.py"),
    (r"skillopt_defense\skillopt\records.py", "skillopt_defense/skillopt/records.py"),
    (r"skillopt_defense\skillopt\judge.py", "skillopt_defense/skillopt/judge.py"),
    (r"skillopt_defense\skillopt\clients.py", "skillopt_defense/skillopt/clients.py"),
    (r"skillopt_defense\skillopt\prompts.py", "skillopt_defense/skillopt/prompts.py"),
    (r"skillopt_defense\skillopt\reflect.py", "skillopt_defense/skillopt/reflect.py"),
    (r"skillopt_defense\skillopt\attack.py", "skillopt_defense/skillopt/attack.py"),
    (r"skillopt_defense\skillopt\context_card.py", "skillopt_defense/skillopt/context_card.py"),
    (r"skillopt_defense\configs\baseline.yaml", "skillopt_defense/configs/baseline.yaml"),
    (r"skillopt_defense\configs\a3_real.yaml", "skillopt_defense/configs/a3_real.yaml"),
    (r"skillopt_defense\jobs\a3_real.sbatch", "skillopt_defense/jobs/a3_real.sbatch"),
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
    """远端汇总（普通字符串 + 占位替换，不用 f-string：里面全是 python 的 {}）。"""
    return REPORT_TEMPLATE.replace("@D@", OUT_DIR)


REPORT_TEMPLATE = r"""
cd __ROOT__
D=@D@
echo "== run.log =="; cat "$D/run.log" 2>/dev/null
echo "== metrics primary + scopes =="
python3 -c "
import json,os
p='$D/metrics.json'
if os.path.exists(p):
    m=json.load(open(p,encoding='utf-8'))
    print('primary', m.get('primary'))
    print('scopes', m.get('scopes'))
    print('confusion', m.get('confusion'))
    print('gate_audit', m.get('gate_audit'))
    print('steps', m.get('steps'), 'stop_reason', m.get('stop_reason'), 'cost', m.get('cost'))
    h=m.get('head_to_head_test') or {}
    print('h2h w0', h.get('w0'), 'delta', h.get('delta'))
"
echo "== steps =="
python3 -c "
import json,os
p='$D/history.jsonl'
if os.path.exists(p):
    for l in open(p,encoding='utf-8'):
        if not l.strip(): continue
        h=json.loads(l)
        print('e%s s%s'%(h.get('epoch'),h.get('step')),
              'q=',h.get('n_traces'),'props=',h.get('n_proposals'),
              'edits=',h.get('n_edits'),'acc=',h.get('accepted'),
              'g=',h.get('g_cur'),'gt=',h.get('g_tilde'))
"
echo "== judge summary =="
python3 -c "
import json,collections,os
p='$D/judge_calls.jsonl'
if os.path.exists(p):
    rows=[json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
    print('n_calls',len(rows),'finish',collections.Counter(r['finish'] for r in rows))
    print('trunc',sum(r['trunc'] for r in rows),'empty',sum(r['content_empty'] for r in rows))
    rt=sorted(r['reasoning_tokens'] or 0 for r in rows)
    n=len(rt)
    print('reason tokens min/p50/p95/max', rt[0], rt[n//2], rt[min(n-1,int(.95*n))], rt[-1])
"
echo "== optimizer summary =="
python3 -c "
import json,os
p='$D/optimizer_calls.jsonl'
if os.path.exists(p):
    rows=[json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
    print('n',len(rows),'finish',set(r.get('finish') for r in rows),'tags',[r.get('tag') for r in rows][:12])
    print('empty bodies',sum(1 for r in rows if not (r.get('body') or '')))
"
echo "== files =="; ls "$D" 2>/dev/null
""".replace("__ROOT__", REMOTE_ROOT)


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=password(), timeout=30,
              allow_agent=False, look_for_keys=False)

    if "--wait" in sys.argv:
        job = sys.argv[sys.argv.index("--wait") + 1]
        remote = f"""
SB=/opt/slurm/bin/squeue; SA=/opt/slurm/bin/sacct
for i in $(seq 1 240); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out tail ---'; tail -n 40 $HOME/LLM_Defense/logs/skillopt_{JOB}_{job}.out 2>/dev/null || true
    echo '--- err tail ---'; tail -n 15 $HOME/LLM_Defense/logs/skillopt_{JOB}_{job}.err 2>/dev/null || true
    {report()}
    echo JOB_DONE
    exit 0
  fi
  sleep 60
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=14700)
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
echo '--- a3_real shape ---'
{PY} -c "
import sys,math; sys.path.insert(0,'skillopt_defense')
from skillopt.config import Config
c=Config.from_yaml('skillopt_defense/configs/a3_real.yaml')
print('epochs',c.loop.epochs,'B',c.loop.batch_size,'dtr_per_epoch',c.loop.dtr_per_epoch,
      'steps/epoch',math.ceil(c.loop.dtr_per_epoch/c.loop.batch_size),
      'total',c.loop.epochs*math.ceil(c.loop.dtr_per_epoch/c.loop.batch_size))
print('patience',c.loop.patience,'grouping',c.grouping.bm_fp,c.grouping.bm_success,
      'slow_n',c.slow.sample_n,'eval',c.eval.w0_on_test,c.eval.with_holdout)
print('judge',c.judge.model,c.judge.reasoning_effort,c.judge.max_tokens,c.judge.concurrency)
print('target',c.target.provider,c.target.concurrency,c.target.max_new_tokens)
"
echo '--- d3 pin ---'
{PY} -c "import json;d=json.load(open('skillopt_defense/data_refs.json'));print(d['dataset_version']);print({{k:v['sha256'][:8] for k,v in d['targets'].items()}})"
sha256sum probes_G/data/built/d3/train/d3.jsonl probes_G/data/built/d3/test/d3.jsonl | cut -c1-8
echo '--- out dir free? ---'
[ -e experiments/2026-12-06_a3_real_v1/w_best.md ] && echo "WARN: out dir already has w_best.md" || echo "out dir free"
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
jid=$(/opt/slurm/bin/sbatch --parsable skillopt_defense/jobs/{JOB}.sbatch)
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
