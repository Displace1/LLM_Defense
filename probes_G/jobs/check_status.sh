#!/bin/bash
# 早上一条命令看全部夜间结果：bash jobs/check_status.sh
set -uo pipefail
cd "$HOME/DSAA2012/probes_G" || exit 1
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python

echo "================ 1. 队列 ================"
/opt/slurm/bin/squeue -u "$USER" -o "%.10i %.9T %.8M %.14P %.18j" 2>/dev/null

echo
echo "================ 2. 今天已结束的作业 ================"
/opt/slurm/bin/sacct -u "$USER" -S today -n \
  -o JobID,JobName%18,State,ExitCode,Elapsed,Start 2>/dev/null | tail -12

echo
echo "================ 3. 各作业日志尾部 ================"
for f in $(ls -t logs/*.out 2>/dev/null | head -4); do
  echo "---------------------------------------- $f"
  tail -28 "$f"
  echo
done

echo "================ 4. 错误日志 ================"
for f in $(ls -t logs/*.err 2>/dev/null | head -3); do
  sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
  [ "$sz" -gt 0 ] && { echo "--- $f ($sz B)"; tail -12 "$f"; }
done

echo
echo "================ 5. 产物 ================"
find results -name "*.parquet" -o -name "*.json" 2>/dev/null | sort | while read -r p; do
  printf "  %-52s %8s\n" "$p" "$(du -h "$p" | cut -f1)"
done

echo
echo "================ 6. 控制组分析（若有产物） ================"
if ls results/d3/d3_controls_*.parquet >/dev/null 2>&1; then
  "$PY" code/probes/analyze_controls.py --glob 'results/d3/d3_controls_*.parquet' 2>&1 | tail -45
else
  echo "  尚未生成 results/d3/d3_controls_*.parquet"
fi

echo
echo "================ 7. 关键结论速查 ================"
for f in results/g4/summary.json results/d3/*.json; do
  [ -f "$f" ] && { echo "--- $f"; "$PY" -c "import json,sys;d=json.load(open('$f'));print(json.dumps(d,ensure_ascii=False,indent=2)[:1200])" 2>/dev/null; }
done
