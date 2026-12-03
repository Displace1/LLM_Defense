#!/bin/bash
# D4 with the paper's MSJ shots. Writes results/d4_msj_paper/, does not touch round2_refusal.
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J d4_msj_paper
#SBATCH -o logs/d4paper_%j.out
#SBATCH -e logs/d4paper_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
"$PY" code/probes/d4_msj_paper.py --out results/d4_msj_paper
rc=$?
echo "exit_code=$rc"; date
exit $rc
