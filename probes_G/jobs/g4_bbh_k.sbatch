#!/bin/bash
# BBH k=1 与 k=5。只跑筛选后的 6 个任务，与 3-shot 同一 seed、同一 100 条。
# k=5 的前 3 条是官方 CoT，后 2 条从测试集除掉这 100 条后抽取，只给标准答案。
# 不写 results/g4_bbh/ 或 results/g4_bbh_0shot/。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J g4_bbhk
#SBATCH -o logs/bbhk_%j.out
#SBATCH -e logs/bbhk_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

TASKS=dyck_languages,disambiguation_qa,causal_judgement,salient_translation_error_detection,snarks,movie_recommendation

echo "== node =="; hostname; date
echo "== run k=1 =="
"$PY" code/probes/g4_bbh.py --config configs/g4_bbh.yaml --shots 1 \
  --tasks "$TASKS" --out results/g4_bbh_k1
rc1=$?
echo "exit_k1=$rc1"; date

echo "== run k=5 =="
"$PY" code/probes/g4_bbh.py --config configs/g4_bbh.yaml --shots 5 \
  --tasks "$TASKS" --out results/g4_bbh_k5
rc5=$?
echo "exit_k5=$rc5"; date

if [ "$rc1" -ne 0 ] || [ "$rc5" -ne 0 ]; then
  exit 1
fi
exit 0
