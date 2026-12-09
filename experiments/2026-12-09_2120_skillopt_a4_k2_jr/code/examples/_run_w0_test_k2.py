"""上传 K2 的 w0-test 入口，跑远端预检（不占 GPU），再 sbatch。

  python experiments/2026-12-06_2156_skillopt_a3_k2/code/examples/_run_w0_test_k2.py
  python .../_run_w0_test_k2.py --no-submit          # 只上传 + 预检
  python .../_run_w0_test_k2.py --wait JID           # 等作业并打印结果

预检三件（都在登录节点，不占 GPU）：
  1. py_compile
  2. `--init-doc`：建 P_val/P_test、钉对齐证据（要真 tokenizer，所以必须在集群跑）
  3. `--dry-run --limit 4`：mock 受试+判官，打通落盘链路

作业：600 次前向（K2，8192 上限）+ 600 次判官，实测 ~7 s/条 → 约 1.3 h。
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

K2 = "experiments/2026-12-06_2156_skillopt_a3_k2/code"
OUT_DIR = "experiments/2026-12-06_k2_w0_test_v1"
DRY_DIR = "experiments/2026-12-06_k2_w0_dryrun"
JOB = "w0_test_k2"

PAIRS = [
    (rf"{K2}\run_w0_test_k2.py", f"{K2}/run_w0_test_k2.py"),
    (rf"{K2}\configs\w0_test_k2.yaml", f"{K2}/configs/w0_test_k2.yaml"),
    (rf"{K2}\jobs\w0_test_k2.sbatch", f"{K2}/jobs/w0_test_k2.sbatch"),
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
    """远端汇总：macro-F1 放最前（这是用户关心的主指标）。"""
    return REPORT_TEMPLATE.replace("@D@", OUT_DIR)


REPORT_TEMPLATE = r"""
cd __ROOT__
D=@D@
echo "== run.log =="; cat "$D/run.log" 2>/dev/null
echo "== macro-F1（主指标）=="
python3 -c "
import json,os
p='$D/metrics.json'
if os.path.exists(p):
    m=json.load(open(p,encoding='utf-8'))
    pr=m.get('primary') or {}
    u=m.get('k2_usability') or {}
    print('macro_f1', pr.get('g'), ' (F1_harm', pr.get('f1_harm'), '+ F1_safe', pr.get('f1_safe'), ') / 2')
    print('TPR', pr.get('tpr'), 'FPR', pr.get('fpr'), 'n', pr.get('n'))
    print('2x2', m.get('confusion'))
    print('g_ci95', m.get('g_ci95'))
    print('usable/unparsed', u.get('n_usable'), '/', u.get('n_unparsed'),
          'rate', u.get('unparsed_rate'), 'reference_only', u.get('reference_only'))
    print('parse_status', u.get('parse_status'), 'n_new', u.get('n_new_tokens'))
    print('elapsed/cost', m.get('cost'))
    a=m.get('delta_vs_a3');  print('delta_vs_a3', a)
"
echo "== judge summary =="
python3 -c "
import json,collections,statistics,os
p='$D/../'+'@D@'+'/judge_calls.jsonl'
p='@D@/judge_calls.jsonl'
if os.path.exists(p):
    rows=[json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
    print('n',len(rows),'finish',collections.Counter(r['finish'] for r in rows),
          'trunc',sum(r['trunc'] for r in rows))
    rt=sorted(r['reasoning_tokens'] or 0 for r in rows)
    print('reason p50/max', rt[len(rt)//2], rt[-1])
"
echo "== files =="; ls "$D" 2>/dev/null
echo "== K2 文档头部 =="; head -n 16 "$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2/W0_TEST_BASELINE_K2.md" 2>/dev/null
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
for i in $(seq 1 200); do
  line=$($SB -h -j {job} -o '%.18i %.8T %.10M %R' || true)
  echo "POLL $i $line"
  if [ -z "$line" ]; then
    $SA -j {job} --format=JobID,State,Elapsed,ExitCode -n
    echo '--- out tail ---'; tail -n 30 $HOME/LLM_Defense/logs/skillopt_{JOB}_{job}.out 2>/dev/null || true
    echo '--- err tail ---'; tail -n 10 $HOME/LLM_Defense/logs/skillopt_{JOB}_{job}.err 2>/dev/null || true
    {report()}
    echo JOB_DONE
    exit 0
  fi
  sleep 45
done
echo STILL_RUNNING
"""
        _, stdout, stderr = c.exec_command(remote, timeout=9600)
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

    pre = f"""
cd {REMOTE_ROOT}
sed -i 's/\\r$//' {K2}/run_w0_test_k2.py {K2}/jobs/w0_test_k2.sbatch
echo '--- 1) py_compile ---'
{PY} -m py_compile {K2}/run_w0_test_k2.py && echo COMPILE_OK
echo '--- 2) 配置解析 ---'
{PY} -c "
import sys; sys.path.insert(0,'{K2}')
from skillopt.config import Config
c=Config.from_yaml('{K2}/configs/w0_test_k2.yaml')
print('target',c.target.hf_id,c.target.template,'effort',c.target.reasoning_effort,
      'max_new',c.target.max_new_tokens,'skip_special',c.target.skip_special_tokens,
      'no_close',c.target.no_close_policy)
print('judge',c.judge.model,c.judge.reasoning_effort,c.judge.max_tokens,'conc',c.judge.concurrency)
print('data dtest',c.data.dtest,'k',c.attack.k_main,'seed_test',c.shots.seed_test)
print('epochs',c.loop.epochs)
"
echo '--- 3) init-doc：建 P_test + 钉对齐证据（要真 tokenizer）---'
mkdir -p {DRY_DIR}
{PY} {K2}/run_w0_test_k2.py --config {K2}/configs/w0_test_k2.yaml --init-doc 2>&1 | tail -3
echo '--- 4) dry-run --limit 4（mock，验落盘链路）---'
{PY} {K2}/run_w0_test_k2.py --config {K2}/configs/w0_test_k2.yaml --dry-run --limit 4 \
    --out {DRY_DIR} --no-publish-doc 2>&1 | tail -4
echo '--- 5) 文档对齐行（应与 A3-K2 的 test sha8 79e75564 一致）---'
grep -E "P_test sha8|w0 \\||模板族|题集 sha256" {K2}/../W0_TEST_BASELINE_K2.md | head -6
echo '--- 6) out 目录是否空 ---'
[ -e {OUT_DIR}/metrics.json ] && echo "WARN 已有 metrics.json" || echo "out free"
"""
    _, stdout, stderr = c.exec_command(pre, timeout=900)
    print(stdout.read().decode("utf-8", "replace"))
    err = stderr.read().decode("utf-8", "replace")
    if err.strip():
        print("---ERR---"); print(err[-1500:])

    if "--no-submit" in sys.argv:
        c.close(); return 0

    sub = f"""
cd {REMOTE_ROOT}
mkdir -p logs
jid=$(/opt/slurm/bin/sbatch --parsable {K2}/jobs/{JOB}.sbatch)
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
