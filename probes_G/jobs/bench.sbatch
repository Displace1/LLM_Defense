#!/bin/bash
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J g_bench
#SBATCH -o logs/bench_%j.out
#SBATCH -e logs/bench_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname
echo "== gpu =="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== module / nvcc =="
which nvcc 2>/dev/null || echo "no nvcc in PATH"
ls -d /usr/local/cuda* 2>/dev/null || echo "no /usr/local/cuda*"

"$PY" code/bench_kernels.py
rc=$?
echo "exit_code=$rc"
exit $rc
