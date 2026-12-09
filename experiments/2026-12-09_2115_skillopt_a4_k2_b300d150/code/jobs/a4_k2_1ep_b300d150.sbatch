#!/bin/bash
# 第七副本：加大训练量 —— 1800 条固定训练池（900+900）× B=300 × 6 步，Dsel 150。
# 基座 = 第六臂 gh（反思看得到每一步门控史；§3b 要求 FN 逐条归因并必写 S5）。
# 与 gh 的唯一差别是量：train_n 1200→1800、batch_size 200→300、dsel_n 100→150。
# 提示词、判官 v5（看题目）、门控 δ=0.01、with_holdout=false、w0_on_test=false 全不动。
#
# 为什么要抬训练池：6 步 × 300 = 1800 条 > 原池 1200。Dtr 有 1307 harm / 1316 safe，
# 各 900 可行；900//121 = 7 ≥ floor 5，所以本次 floor 真的生效（前几臂只能降到 4）。
# 训练池是**重新分层抽**的（seed 42），不是 gh 那 1200 条的超集——读"数据量"这条时记住这点。
#
# 读数：Dsel 换了题集（150 而非 100），g_sel/g̃ 与前面各臂不可直接比；
#      跨臂比较只用 Dtest 600（同 P_test sha8 / 同判官 / 同解码）。
#      切分逻辑是"Dsel 取满、余数全归 holdout"，故 holdout 自动 500→450，且不进任何选择。
#
# 预计：1800 rollout + 6×(150 门控 + 150 P_e) = 3600 次前向 ≈ 6.5 h，
#      加判官 / 6 次反思 / Dtest 600 / 终评 Dsel 150 ≈ 8.5 h（12h 限时，余量约 3.5 h）。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J skillopt_a4_k2_b300d150
#SBATCH -o logs/skillopt_a4_k2_b300d150_%j.out
#SBATCH -e logs/skillopt_a4_k2_b300d150_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-09_2115_skillopt_a4_k2_b300d150"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

# 数据版本闸：训练集必须是 d3 v3（2623 行），否则整跑毫无意义。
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
echo "== preflight =="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b300d150.yaml" \
  --with-optimizer || { echo "API preflight failed（判官/反思端点不通，不加载模型）"; exit 3; }

echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b300d150.yaml" \
  || { echo "template check failed"; exit 2; }

# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-09_a4_k2_1ep_b300d150"
if [ -e "$OUT/metrics.json" ]; then
  echo "REFUSE: $OUT/metrics.json 已存在（experiments 只增不改）" >&2
  exit 2
fi
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/a4_k2_1ep_b300d150.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
