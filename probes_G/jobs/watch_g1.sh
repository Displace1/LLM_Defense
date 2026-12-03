#!/bin/bash
# 等 Qwen2.5-7B 下载完成后自动提交 G-1。
PROJ="$HOME/DSAA2012/probes_G"
LOG="$HOME/dl_7b.log"
for i in $(seq 1 120); do
  if grep -q "DL_MS_OK" "$LOG" 2>/dev/null; then
    echo "$(date) weights ready, submitting G-1"
    cd "$PROJ" && /opt/slurm/bin/sbatch jobs/g1.sbatch
    exit 0
  fi
  if ! pgrep -u "$USER" -f "dl_ms.py Qwen/Qwen2.5-7B-Instruct" > /dev/null 2>&1; then
    echo "$(date) downloader gone but no DL_MS_OK; tail:"
    tail -4 "$LOG"
    exit 1
  fi
  sleep 60
done
echo "$(date) timeout"
exit 1
