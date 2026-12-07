#!/bin/bash
# FP 反思撞顶归因：v3 提示词下同一批轨迹问三次（4096 / 关思考 / 8192）。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J fp_skip
#SBATCH -o logs/fp_skip_%j.out
#SBATCH -e logs/fp_skip_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"
cd "$HOME/LLM_Defense" || exit 1
echo "== node =="; hostname; date
"$PY" skillopt_defense/examples/probe_fp_skip.py
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
