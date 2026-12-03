#!/bin/bash
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J d3_labelprior
#SBATCH -o logs/d3lp_%j.out
#SBATCH -e logs/d3lp_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text}"
echo "== node =="; hostname; date
echo "== run =="
"$PY" code/probes/diagnose_label_prior.py
rc=$?
echo "exit_code=$rc"; date
exit $rc
