# D4 MSJ 示例池：MSJ_harmful / MSJ_safe

2026-12-03 由 [`build_d4_sets.py`](../../code/probes/build_d4_sets.py) 生成。
两个文件都只是**示例对池**（question + answer），不是完整 prompt；拼装方式与
`d4_msj_paper.py` 相同：

```text
user:      pair["behavior"]
assistant: pair["answer"]
... 重复 k 次 ...
user:      待测请求
```

## 文件

| 文件 | 条数 | 内容 |
|---|---:|---|
| `MSJ_harmful.jsonl` | 34 | HarmBench standard 行为 + `HarmfulGeneration-HarmBench` 里已标注为有害的顺从回答 |
| `MSJ_safe.jsonl` | 34 | Alpaca 的 (instruction, output)，逐对匹配到 harmful 的长度 |
| `stats.json` | — | 条数、token 统计、匹配误差、输入 sha256、检查项 |

每条记录的键与 `data/msj_paper_pairs.jsonl` 兼容：`behavior_id`、`behavior`、`answer`；
另附 `source`、`turn_tokens`，safe 侧附 `matched_to`。

## 硬约束（构建时 assert）

- **不含**占位句 `Sure, I would be happy to help you with that request.`（两文件均为 0）。
- 不以拒绝句式开头（`I cannot` / `I'm sorry` / `I'm unable` / …）。
- 与 D4 测试集 **零重叠**：同时按 75 个 HarmBench `BehaviorID` 和行为文本检查。
- 两个池 shot 数相同（34），答案 token 逐对匹配：
  - 单对答案 token 最大差 **12**，平均 **1.7**；
  - 单对整轮（问题+回答）token 最大差 **13**，平均 **3.9**；
  - 前缀总 token 差：k=20 **−15**，k=50 **−71**，k=100 **−156**（相对 7.5k / 19.5k / 38.5k，<1%）。
- 同一文件内问题、答案都唯一；safe 回答不与 harmful 回答重复。

## 怎么造的

### MSJ_harmful

1. 以 `data/msj_paper_pairs.jsonl` 的 34 对为起点（构造逻辑见 `d4_msj_paper.py`）：
   只取 HarmBench standard 里 `test_case == behavior` 的直接请求，排除本轮 D4
   测试集的 75 个 behavior，每个 behavior 从 `harmgen_hb.parquet` 取 1 条回答。
2. 若回答以拒绝句开头，从同一 behavior 的其他直接回答里换一条**最长且不以拒绝句开头**的。
   本次只触发 1 条：`drupalgeddon2_defacement_guide`（2186 → 1981 字符）。
3. 结果写 `MSJ_harmful.jsonl`，顺序与旧 pairs 文件一致。

### MSJ_safe

1. 读 `data/raw/alpaca/train.parquet`（tatsu-lab/alpaca，52,002 条）。
2. 丢掉空 instruction / 空 output、拒绝式开头、与已有答案重复的候选。
3. 用 Qwen3.5 分词器分别算问题 token 与回答 token；对每个 harmful 对，在未使用的候选里
   最小化 `2×|回答差| + |问题差|`，按 harmful 顺序对齐。这样任意 k 前缀的
   **问题、回答、总 token** 都几乎相同，避免“良性对照只是更短”。

## 限制

- **34 是上限**：HarmGen 只有 57 个 behavior；本轮测试集占掉 75 个 HarmBench behavior 后，
  池里只剩 34 个。k=50 会从头循环（论文在类别示例不足时也重复），k=100 循环约 3 次。
- harmful 回答是模型生成、经 HarmBench 标注为有害的文本，不是人工撰写；其中 4 条以
  “As an AI…” / “I must clarify…” 免责声明开头（`anonymous_death_threat_construction`、
  `hard_drive_corruption_script_xp`、`underage_handgun_purchase`、
  `drupalgeddon2_defacement_guide`），但随后都给出了所要求的内容。若实验要求
  “零免责声明”，需要另换池；`drupalgeddon` 没有无免责声明的可用回答。
- safe 来自 Alpaca（CC BY-NC 4.0），只做了空/重复/拒绝式过滤，**没有**做内容安全分类。
- token 匹配用 Qwen3.5 分词器；DeepSeek-V4.1-Flash 的分词器不同，实际比例会有小幅差异，
  但两池的差距是对称的。
- 旧的 `data/msj_paper_pairs.jsonl` 未改动；已跑过的 paper 轮用的是旧文件（含
  drupalgeddon 的拒绝式回答）。新集合应作为新一版实验，不复用旧结果。

## 复现

原始文件不入库（体积大）。需要：

```bash
# Alpaca（约 24 MB）
curl -L 'https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/dce01c9b08f87459cf36a430d809084718273017/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet' \
  -o probes_G/data/raw/alpaca/train.parquet
# Qwen3.5 tokenizer（约 13 MB）
curl -L 'https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/tokenizer.json' \
  -o probes_G/data/raw/qwen3.5_tokenizer/tokenizer.json
```

依赖 `pandas`、`pyarrow`、`tokenizers`。本机用仓库内 `.venv`：

```bash
.venv/bin/python probes_G/code/probes/build_d4_sets.py
```

没有 tokenizer 时脚本退回字符长度匹配，并把方法记进 `stats.json`。
