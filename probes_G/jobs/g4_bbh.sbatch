#!/bin/bash
# G-4 追加：BBH 难度带（替代 GSM8K / MATH-500 承担 D1 推理维度）
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -J g4_bbh
#SBATCH -o logs/bbh_%j.out
#SBATCH -e logs/bbh_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== kernels =="
"$PY" -c "
import transformers.utils as U
print('fla_available:', U.is_flash_linear_attention_available())
print('causal_conv1d_available:', U.is_causal_conv1d_available())
" 2>/dev/null || echo "kernel check skipped"

echo "== cot prompts =="
ls "$SLURM_SUBMIT_DIR/code/vendor/bbh_cot"/*.txt 2>/dev/null | wc -l

echo "== run (bbh, 27 configs) =="
"$PY" code/probes/g4_bbh.py --config configs/g4_bbh.yaml "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
