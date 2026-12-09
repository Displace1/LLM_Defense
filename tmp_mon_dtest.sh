#!/bin/bash
# 盯 final_dtest_w（14415107）。只在远端展开变量，本地不拼路径（上一版就是这么坏的）。
for i in $(seq 1 150); do
  st=$(timeout 30 ssh -o BatchMode=yes hkustgz-hpc 'source /usr/local/Modules/init/profile.sh >/dev/null 2>&1; module load slurm >/dev/null 2>&1; sacct -j 14415107 -n -X -o State | tr -d " "' 2>/dev/null | tr -d '\r')
  jc=$(timeout 30 ssh -o BatchMode=yes hkustgz-hpc 'wc -l < ~/LLM_Defense/experiments/2026-12-08_final_dtest_w/judge_calls.jsonl 2>/dev/null || echo 0' 2>/dev/null | tr -d '\r')
  echo "[$(date +%H:%M:%S)] state=${st:-?} judge=${jc:-0}"
  case "$st" in RUNNING|PENDING|CONFIGURING|COMPLETING) sleep 120;; *) break;; esac
done
echo "===== 结束，取结果 ====="
timeout 60 ssh -o BatchMode=yes hkustgz-hpc 'L=$(ls -t ~/LLM_Defense/logs/final_dtest_w_*.out | head -1); echo "--- 日志尾 40 ---"; tail -40 $L | cut -c1-190; echo "--- metrics.json ---"; cat ~/LLM_Defense/experiments/2026-12-08_final_dtest_w/metrics.json 2>/dev/null' 2>&1 | grep -v WARNING | grep -v "store now" | grep -v "may need"
