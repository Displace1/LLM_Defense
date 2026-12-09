#!/bin/bash
# K2 冒烟（v0.7 单次反思版）· debug/A40：只验链路，不产指标、也不验速度。
#
# 背景：emergency_gpu 上的同一份冒烟（14398960）排队 37 分钟后被管理员取消，从未开始。
# debug 分区墙钟上限 30 分钟、QOS 允许每用户 10 个运行作业，是更省事的验证通道。
#
# 规模（configs/smoke_k2_1ep_a40.yaml）：1 步 × 8 条 + 6 门控 + 6 g_e ≈ 26 次前向。
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:29:00
#SBATCH -J skillopt_k2_1ep_a40
#SBATCH -o logs/skillopt_k2_1ep_a40_%j.out
#SBATCH -e logs/skillopt_k2_1ep_a40_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
CONFIG="$RUN_DIR/code/configs/smoke_k2_1ep_a40.yaml"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== selfcheck (no GPU) =="
SELFTEST_LOG="logs/k2_1ep_a40_selftest_${SLURM_JOB_ID:-local}.log"
"$PY" "$RUN_DIR/code/selftest_k2.py" > "$SELFTEST_LOG" 2>&1 \
  || { echo "selftest failed, see $SELFTEST_LOG"; exit 2; }
echo "selftest: ALL PASS"

echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$CONFIG" \
  || { echo "template check failed"; exit 3; }

OUT="$HOME/LLM_Defense/experiments/2026-12-08_k2_1ep_smoke_a40_v1"
if [ -e "$OUT/metrics.json" ]; then echo "REFUSE: $OUT/metrics.json 已存在（只增不改）"; exit 4; fi
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" --config "$CONFIG" --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
