#!/bin/bash
# 登录节点看门脚本：等权重下齐 -> 提交 smoke -> 成功后提交 G-4。
# 用法（登录节点）：nohup bash jobs/watch_then_run.sh > logs/watch.log 2>&1 &
set -uo pipefail
cd "$HOME/DSAA2012/probes_G" || exit 1
source jobs/env.sh
SB=/opt/slurm/bin/sbatch
SQ=/opt/slurm/bin/squeue
mkdir -p logs

log() { echo "[$(date +%H:%M:%S)] $*"; }

log "watching for model readiness: $MODEL_ID"
for i in $(seq 1 288); do            # 最多 24h（每 5 分钟一次）
    if "$PY" code/model_ready.py; then
        log "model ready"
        break
    fi
    sleep 300
done
"$PY" code/model_ready.py || { log "TIMEOUT waiting for weights"; exit 1; }

log "submitting smoke"
SJ=$($SB jobs/smoke.sbatch | awk '{print $NF}')
log "smoke job=$SJ"
while $SQ -j "$SJ" -h 2>/dev/null | grep -q .; do sleep 60; done
if ! grep -q SMOKE_OK "logs/smoke_${SJ}.out" 2>/dev/null; then
    log "SMOKE FAILED — 不提交 G-4，请先看 logs/smoke_${SJ}.out / .err"
    exit 2
fi
log "smoke OK"

log "submitting G-4 (full)"
GJ=$($SB jobs/g4.sbatch | awk '{print $NF}')
log "g4 job=$GJ"
while $SQ -j "$GJ" -h 2>/dev/null | grep -q .; do sleep 120; done
log "g4 finished; summary:"
tail -40 "logs/g4_${GJ}.out" 2>/dev/null
log "DONE"
