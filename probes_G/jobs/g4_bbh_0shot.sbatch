#!/bin/bash
# BBH 0-shot 对照。与 g4_bbh 同一 seed、同一 100 条、同一 chat 模板，只去掉 3 个示例。
# 不写 results/g4_bbh/，避免覆盖正在跑的 3-shot。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -J g4_bbh0
#SBATCH -o logs/bbh0_%j.out
#SBATCH -e logs/bbh0_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== run (bbh 0-shot, 27 configs) =="
"$PY" code/probes/g4_bbh.py --config configs/g4_bbh.yaml --shots 0 --out results/g4_bbh_0shot
rc=$?
echo "exit_code=$rc"; date
exit $rc
