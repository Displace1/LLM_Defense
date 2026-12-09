#!/bin/bash
# 盯 skillopt_a4_k2_w（14412051）：一出现 s6 判定行 = 已进入终评，
# 立刻快照全部产物、scancel、再跑一次 dry-run（不占 GPU）确认 w_best 重建正确。
JOB=14412051
LOG=$HOME/LLM_Defense/logs/skillopt_a4_k2_w_14412051.out
RUN=$HOME/LLM_Defense/experiments/2026-12-08_a4_k2_1ep_b200_w
for i in $(seq 1 200); do
  out=$(timeout 30 ssh -o BatchMode=yes hkustgz-hpc "source /usr/local/Modules/init/profile.sh >/dev/null 2>&1; module load slurm >/dev/null 2>&1; st=\$(sacct -j $JOB -n -X -o State 2>/dev/null | tr -d ' '); hit=\$(grep -c -e '\[e1 s6/6\]' -e '\[stop\]' $LOG 2>/dev/null); hit=\${hit:-0}; jc=\$(wc -l < $RUN/judge_calls.jsonl 2>/dev/null); echo \"\$st|\$hit|\$jc\"" 2>/dev/null | tr -d '\r')
  st=${out%%|*}; rest=${out#*|}; hit=${rest%%|*}; jc=${rest##*|}
  echo "[$(date +%H:%M:%S)] state=${st:-?} s6line=${hit:-0} judge=${jc:-0}"
  if [ "${hit:-0}" -ge 1 ] 2>/dev/null; then
    echo "=== REACHED FINAL EVAL：快照 + scancel ==="
    timeout 180 ssh -o BatchMode=yes hkustgz-hpc "SNAP=\$HOME/LLM_Defense/experiments/_snapshots/w_pre_final_\$(date +%H%M); mkdir -p \$SNAP/traces; cp -a $RUN/*.jsonl $RUN/*.json \$SNAP/ 2>/dev/null; cp -a $RUN/traces/. \$SNAP/traces/ 2>/dev/null; cp -a $LOG \$SNAP/w_14412051.out 2>/dev/null; echo SNAPDIR=\$SNAP; ls -la \$SNAP | head -14; echo '--- 快照条数 ---'; wc -l \$SNAP/*.jsonl 2>/dev/null | tail -5; source /usr/local/Modules/init/profile.sh >/dev/null 2>&1; module load slurm >/dev/null 2>&1; echo '--- scancel ---'; scancel $JOB; sleep 8; sacct -j $JOB -o JobID%12,State,Elapsed,ExitCode 2>/dev/null | head -4; echo '--- 原目录资产仍在 ---'; ls -la $RUN | head -8" 2>&1 | grep -v WARNING | grep -v "store now" | grep -v "may need"
    echo "=== dry-run 确认 w_best ==="
    timeout 300 ssh -o BatchMode=yes hkustgz-hpc 'cd ~/LLM_Defense && PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python; $PY experiments/2026-12-08_1757_skillopt_a4_k2_w/code/final_dtest_only.py --config experiments/2026-12-08_1757_skillopt_a4_k2_w/code/configs/a4_k2_1ep_b200.yaml --run-dir experiments/2026-12-08_a4_k2_1ep_b200_w --log logs/skillopt_a4_k2_w_14412051.out --out /tmp/_dry_final --dry-run 2>&1 | tail -16' 2>&1 | grep -v WARNING | grep -v "store now" | grep -v "may need"
    echo "=== DONE_KILL_SEQUENCE ==="
    break
  fi
  case "$st" in RUNNING|PENDING|CONFIGURING|COMPLETING) sleep 60;; *) echo "JOB_ENDED=$st"; break;; esac
done
