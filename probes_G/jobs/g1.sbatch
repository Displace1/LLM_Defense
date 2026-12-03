#!/bin/bash
# G-1 全局验证：同一批题、同一协议，Qwen3.5-4B 与参照模型各跑一遍，算配对 AIR / nu
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -J g1_ref
#SBATCH -o logs/g1_%j.out
#SBATCH -e logs/g1_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

REF="${REF_MODEL:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen2.5-7B-Instruct}"
echo "== node =="; hostname; date
echo "== ref =="; du -sh "$REF" 2>/dev/null; ls "$REF"/*.safetensors 2>/dev/null | wc -l

echo "== run =="
"$PY" code/probes/g1_reference.py --ref-model "$REF" "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
