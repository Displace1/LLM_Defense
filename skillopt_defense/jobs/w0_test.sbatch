#!/bin/bash
# w0 在 Dtest 上的那一遍（补 A3 关掉的口径）。只评一次，不进循环。
# 600 条：k=128 的 P_test 前缀 + w0（W0_SLOT）+ low 判官，与 a3_real.yaml 同一组字段。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 08:00:00
#SBATCH -J w0_test
#SBATCH -o logs/w0_test_%j.out
#SBATCH -e logs/w0_test_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
# 真跑目录唯一：只增不改。重跑换新目录，不复用、不 rm。
OUT="$HOME/LLM_Defense/experiments/2026-12-06_w0_test_only"
echo "== out == $OUT"
"$PY" skillopt_defense/run_w0_test.py --config skillopt_defense/configs/w0_test.yaml --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
