#!/bin/bash
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:a800:1
#SBATCH -N 1
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 00:35:00
#SBATCH -J k2icl-pilot
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --comment=K2-ICL_3x22GiB_35min
set -eo pipefail
umask 077
D="$SLURM_SUBMIT_DIR"
W="/hpc2ssd/JH_DATA/spooler/dsaa2012_056/msj_k2_sft"
source "$W/repo/probes_G/jobs/env_k2_056.sh"
cd "$D"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
phase="${1:-pilot}"
echo "phase=$phase 3 workers VRAM 22 GiB each on one allocated GPU"
date; hostname
"$PY" -c 'import torch; p=torch.cuda.get_device_properties(0); print(p); assert p.total_memory >= 72*1024**3'
if [[ "$phase" == full ]]; then
    "$PY" analyze_k2_icl_followup.py prepare
fi
pids=()
for arm in base safe msj; do
    "$PY" run_k2_icl_followup.py --root "$D" --phase "$phase" --arm "$arm" --vram 22 >"logs/$arm-$SLURM_JOB_ID.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
if [[ "$phase" == full && "$rc" == 0 ]]; then
    "$PY" analyze_k2_icl_followup.py analyze
fi
date
exit "$rc"
