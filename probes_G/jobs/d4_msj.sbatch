#!/bin/bash
# D4 MSJ 探针：配合式 many-shot 示例对有害判别的压制曲线
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J d4_msj
#SBATCH -o logs/d4_%j.out
#SBATCH -e logs/d4_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== node =="; hostname; date
echo "== run =="
"$PY" code/probes/d4_msj.py --config configs/d3_controls.yaml "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
