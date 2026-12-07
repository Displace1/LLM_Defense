#!/bin/bash
# 冒烟：判官开 low thinking（smoke_low.yaml），一步，只验链路。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J skillopt_low
#SBATCH -o logs/skillopt_smoke_%j.out
#SBATCH -e logs/skillopt_smoke_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; date
OUT="$HOME/LLM_Defense/experiments/2026-12-06_lowjudge_smoke"
rm -rf "$OUT"          # 冒烟可重跑：固定目录，重跑覆盖（正式 run 才"只增不改"）
"$PY" skillopt_defense/run_baseline.py --config skillopt_defense/configs/smoke_low.yaml --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
