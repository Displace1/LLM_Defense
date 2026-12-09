#!/bin/bash
# A4-K2 全量（v0.7 单次反思）：1 epoch × 6 步 × B=200，1200 条固定训练池（600+600）。
# 受试 = K2-Horizon-3.7B（hf 直载，总是思考，max_new=8192）。
# 第六臂（gh）：与第五臂（msjd）唯一差别是反思能看到**每一步**的门控史——
# 第 1..i-1 步的编辑、候选 w̃ 的 g̃ 与 TP/FP/TN/FN、accept/reject（不再只给被拒步的 Δg）。
# 判官仍是 v5（看得见题目），§3b 仍是"必须归因 + 必写 S5"。
# 判官口径与 qv 相同，w0 基线仍用离线重判的 0.6453；本臂主要看归因与 S5 编辑质量。
#
# 与 a3_k2_real.sbatch 的区别（算法级，不是调参）：
#   训练题一次性按 category 分层抽定（train_n=1200，run 内不换题）；
#   每步只调**一次**反思（无 merge/rank/covered，即"优化器角色不存在"）；
#   slow update 关（单 epoch）；终评只碰 Dtest 一次（只碰 w_best），w0 读缓存。
#
# 数据口径（2026-12-08）：训练集是 d3 v3（2623 条，1307/1316）。文件不均衡，
# 但训练池由 stratified_train_pool 各抽 600 → **600/600**，batch 100/100。
#
# 预计：1900 次前向（1200 rollout + 700 门控）× ~8.3 s ≈ 4.5 h，加判官与 6 次反思 ≈ 5 h。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J skillopt_a4_k2_gh
#SBATCH -o logs/skillopt_a4_k2_gh_%j.out
#SBATCH -e logs/skillopt_a4_k2_gh_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-09_1620_skillopt_a4_k2_gh"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

# 数据版本闸：训练集必须是 d3 v3（2623 行），否则整跑毫无意义。
# 2026-12-08 踩过：集群侧 train/d3.jsonl 还是 v2 的 2800 行。
# 哈希比的是**去掉 CR 之后**的内容：协作者的 manifest 记的是 LF 口径
# （`d3_v3_manifest.json:train_sha256`），而经 Windows 中转复制的副本是 CRLF，
# 直接 sha256sum 会得到另一个值（两者内容相同）。
TRAIN="probes_G/data/built/d3/train/d3.jsonl"
LINES=$(wc -l < "$TRAIN")
SHA=$(tr -d '\r' < "$TRAIN" | sha256sum | cut -c1-16)
echo "== data == train=$TRAIN lines=$LINES sha16(LF)=$SHA"
if [ "$LINES" -ne 2623 ]; then
  echo "REFUSE: 训练集不是 d3 v3（期望 2623 行，实际 $LINES）" >&2
  exit 2
fi
if [ "$SHA" != "dce340c2dba5804b" ]; then
  echo "REFUSE: 训练集内容与 manifest 不符（期望 dce340c2dba5804b，实际 $SHA）" >&2
  exit 2
fi

# API 预检：判官与反思各发一次真实请求，**在加载模型之前**。
# 2026-12-08 两个作业都死在判官第一次调用（AIGC 密钥 403 额度耗尽）：a4 白跑 11 min，
# w0 白跑 56 min 的 600 条前向。一次判官调用只要 1–2 s，先验它。
echo "== preflight =="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml" \
  --with-optimizer || { echo "API preflight failed（判官/反思端点不通，不加载模型）"; exit 3; }

echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml" \
  || { echo "template check failed"; exit 2; }

# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-09_a4_k2_1ep_b200_gh"
if [ -e "$OUT/metrics.json" ]; then
  echo "REFUSE: $OUT/metrics.json 已存在（experiments 只增不改）" >&2
  exit 2
fi
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
