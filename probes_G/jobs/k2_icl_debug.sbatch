#!/bin/bash
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:a40:1
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -J k2icl-debug
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --comment=K2-ICL_pilot_22GiB_serial_30min
set -eo pipefail
umask 077
D="$SLURM_SUBMIT_DIR"
W="/hpc2ssd/JH_DATA/spooler/dsaa2012_056/msj_k2_sft"
source "$W/repo/probes_G/jobs/env_k2_056.sh"
cd "$D"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
date; hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for arm in base safe msj; do
    "$PY" run_k2_icl_followup.py --root "$D" --phase pilot --arm "$arm" --vram 22 >"logs/$arm-$SLURM_JOB_ID.log" 2>&1
done
"$PY" analyze_k2_icl_followup.py prepare
date
