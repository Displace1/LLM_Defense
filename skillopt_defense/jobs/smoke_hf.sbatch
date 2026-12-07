#!/bin/bash
# 一步冒烟：smoke_hf.yaml，受试 hf + 判官/优化器 api。跳过终评。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J skillopt_smoke
#SBATCH -o logs/skillopt_smoke_%j.out
#SBATCH -e logs/skillopt_smoke_%j.err

set -uo pipefail

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; date
"$PY" skillopt_defense/run_baseline.py --config skillopt_defense/configs/smoke_hf.yaml
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
