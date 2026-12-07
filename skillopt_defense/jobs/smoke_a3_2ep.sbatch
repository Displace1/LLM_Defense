#!/bin/bash
# 冒烟 A3 两轮（测 L16 慢更新），跳过终评。小尺度：Dtr=32、B=16、4 步。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J skillopt_a3_2ep
#SBATCH -o logs/skillopt_a3_2ep_%j.out
#SBATCH -e logs/skillopt_a3_2ep_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; date
OUT="$HOME/LLM_Defense/experiments/2026-12-06_a3_2ep_smoke"
rm -rf "$OUT"          # 冒烟可重跑：固定目录，重跑覆盖
"$PY" skillopt_defense/run_baseline.py --config skillopt_defense/configs/smoke_a3_2ep.yaml --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
