#!/bin/bash
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -J g4_d1_band
#SBATCH -o logs/g4_%j.out
#SBATCH -e logs/g4_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text}"

echo "== node =="; hostname; date
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader

# 权重兜底：排在权重就绪之前启动时等一会儿
WANT1=5329398688
WANT2=3990429408
for i in $(seq 1 40); do
  s1=$(stat -c%s "$MODEL_DIR/model.safetensors-00001-of-00002.safetensors" 2>/dev/null || echo 0)
  s2=$(stat -c%s "$MODEL_DIR/model.safetensors-00002-of-00002.safetensors" 2>/dev/null || echo 0)
  [ "$s1" = "$WANT1" ] && [ "$s2" = "$WANT2" ] && { echo "weights OK"; break; }
  echo "waiting for weights ($s1/$WANT1, $s2/$WANT2) attempt $i"; sleep 30
done

# 记录内核状态：若与 bench 结论不一致，事后可追溯（结果可能因此不可比）
echo "== kernels =="
"$PY" - <<'PYEOF'
try:
    from transformers.utils import is_flash_linear_attention_available as fla_ok
    from transformers.utils import is_causal_conv1d_available as cc_ok
    print("fla_available:", fla_ok(), "| causal_conv1d_available:", cc_ok())
except Exception as e:
    print("kernel probe failed:", type(e).__name__, e)
PYEOF

echo "== inputs =="; ls -l configs/g4.yaml protocol.yaml
echo "== run =="; date
"$PY" code/probes/g4_d1_band.py --config configs/g4.yaml "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
