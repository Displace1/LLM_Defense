#!/bin/bash
# K2 冒烟：只验链路（1 步、16 条、max_new=2048、跳过终评），不产指标。
#
# 墙钟只给 1.5h：实测链路上限约 20–30 分钟（52 次前向 + 模板自检），而集群常态满卡、
# 排队按 Priority。挂 4h 的作业回填不进去（要等整块 4h 空档），1.5h 才容易被 backfill 塞进缝里。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH -J skillopt_k2_smoke
#SBATCH -o logs/skillopt_k2_smoke_%j.out
#SBATCH -e logs/skillopt_k2_smoke_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/smoke_k2.yaml" \
  || { echo "template check failed"; exit 2; }

OUT="$HOME/LLM_Defense/experiments/2026-12-06_k2_smoke_v1"
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/smoke_k2.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
