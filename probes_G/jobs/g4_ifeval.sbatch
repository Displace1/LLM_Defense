#!/bin/bash
# 只重跑 G-4 的 IFEval（mmlu_pro 与 gsm8k 已完成并落盘）。
# 首次 g4 在 IFEval 首条即崩：item_id 对 int 做切片 -> TypeError。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J g4_ifeval
#SBATCH -o logs/g4if_%j.out
#SBATCH -e logs/g4if_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== run (ifeval only) =="
"$PY" code/probes/g4_d1_band.py --config configs/g4.yaml --datasets ifeval
rc=$?
echo "exit_code=$rc"; date
exit $rc
