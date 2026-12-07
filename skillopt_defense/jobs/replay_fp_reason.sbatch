#!/bin/bash
# 重放冒烟第一步的 FP 反思，把 reasoning 存下来。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J fp_reason
#SBATCH -o logs/fp_reason_%j.out
#SBATCH -e logs/fp_reason_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"
cd "$HOME/LLM_Defense" || exit 1
echo "== node =="; hostname; date
"$PY" skillopt_defense/examples/replay_fp_reason.py
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
