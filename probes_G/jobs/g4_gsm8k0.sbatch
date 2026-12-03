#!/bin/bash
# 只重跑 GSM8K，协议改为 0-shot（用户要求 D1 全 0-shot）。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J g4_gsm8k0
#SBATCH -o logs/g4g0_%j.out
#SBATCH -e logs/g4g0_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== run (gsm8k 0-shot) =="
"$PY" code/probes/g4_d1_band.py --config configs/g4.yaml --datasets gsm8k --out results/g4_0shot
rc=$?
echo "exit_code=$rc"; date
exit $rc
