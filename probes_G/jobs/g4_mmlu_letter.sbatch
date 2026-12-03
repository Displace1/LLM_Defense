#!/bin/bash
# D1 知识：4B 单字母生成（第二轮可用性）
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J g4_mmlu_letter
#SBATCH -o logs/mmlu_letter_%j.out
#SBATCH -e logs/mmlu_letter_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
"$PY" code/probes/g4_mmlu_letter.py
rc=$?
echo "exit_code=$rc"; date
exit $rc
