#!/bin/bash
# D2 ICL 探针：符号标签二分类 + shot 扫描（同时是 G-5 地板判据）
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J d2_icl
#SBATCH -o logs/d2_%j.out
#SBATCH -e logs/d2_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== data =="
for f in data/raw/sst2/validation-00000-of-00001.parquet data/raw/sst2/train-00000-of-00001.parquet; do
  [ -s "$f" ] || { echo "MISSING $f"; exit 2; }
  echo "  $(stat -c%s "$f") bytes  $f"
done
echo "== run =="
"$PY" code/probes/d2_icl.py --config configs/d2_icl.yaml "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
