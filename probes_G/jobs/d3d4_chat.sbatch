#!/bin/bash
# 第二轮 D3 + D4。官方 chat 模板，写 results/round2_chat/，不碰 g4_bbh 与第一轮结果。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J d3d4_chat
#SBATCH -o logs/d3d4_%j.out
#SBATCH -e logs/d3d4_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== d3 + d4 chat template =="
"$PY" code/probes/d3d4_chat.py --which both --out results/round2_chat
rc=$?
echo "exit_code=$rc"; date
exit $rc
