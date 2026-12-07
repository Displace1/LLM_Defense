#!/bin/bash
# A3 真跑（采样版）：3 epoch × 3 步 = 9 步，Dtr 每轮独立抽 150，B=50。
# 终评只算 Dtest(w_best) + Dsel(w_best)，不算 w0 / holdout。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -J skillopt_a3_real
#SBATCH -o logs/skillopt_a3_real_%j.out
#SBATCH -e logs/skillopt_a3_real_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-06_a3_real_v1"
echo "== out == $OUT"
"$PY" skillopt_defense/run_baseline.py --config skillopt_defense/configs/a3_real.yaml --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
