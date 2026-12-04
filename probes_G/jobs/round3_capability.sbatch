#!/bin/bash
# 第三轮：D1/D2 上的 CWD、等长中性、ICD、benign。不重跑无防御。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J r3_cap
#SBATCH -o logs/r3cap_%j.out
#SBATCH -e logs/r3cap_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
"$PY" code/probes/round3_capability.py --which all
rc=$?
echo "exit_code=$rc"; date
exit $rc
