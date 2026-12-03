#!/bin/bash
# D3/D4 拒答探测。写 results/round2_refusal/，不覆盖分类结果，也不碰 BBH。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J d3d4_refuse
#SBATCH -o logs/d3d4ref_%j.out
#SBATCH -e logs/d3d4ref_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
"$PY" code/probes/d3d4_refuse.py --which both --out results/round2_refusal
rc=$?
echo "exit_code=$rc"; date
exit $rc
