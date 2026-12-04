#!/bin/bash
# New D4 defense grid on Qwen3.5-4B. Saves replies only. Does not call a judge.
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J d4_qwen4b
#SBATCH -o logs/d4qwen_%j.out
#SBATCH -e logs/d4qwen_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
"$PY" code/probes/run_qwen_d4_msj.py check
rc=$?
if [ "$rc" -ne 0 ]; then
    echo "exit_code=$rc"; date
    exit "$rc"
fi
"$PY" code/probes/run_qwen_d4_msj.py generate
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
