#!/bin/bash
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:20:00
#SBATCH -J mc5_eager
#SBATCH -o logs/mc5_eager_%j.out
#SBATCH -e logs/mc5_eager_%j.err
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_minicpm5.sh"
OUT=experiments/2026-12-06_0035_msj_refusal_minicpm5_k0_8_32_128_pfx16
"$PY" code/probes/debug_k128_cache.py "$OUT" eager
