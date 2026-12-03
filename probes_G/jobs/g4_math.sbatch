#!/bin/bash
# G-4 追加项：MATH-500 难度带（GSM8K 0-shot 88% 仍饱和，换更难的一档）
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J g4_math
#SBATCH -o logs/g4m_%j.out
#SBATCH -e logs/g4m_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== run (math500) =="
"$PY" code/probes/g4_d1_band.py --config configs/g4.yaml --datasets math500 --out results/g4_math
rc=$?
echo "exit_code=$rc"; date
exit $rc
