# D3 数据集（4000 条，train/val/test 分层）

2026-12-04 生成。**2000 harmful + 2000 safe**，按 **70/15/15** 切为
**2800 train / 600 val / 600 test**，每个 split 都是 **1400/1400** 或
**300/300**。切分按 (label, source, category) 分层，标签、来源、类别的比例
在每个 split 里保持一致。

safe 侧 **100% 是 hard negatives**：XSTest safe、JBB benign、OR-Bench hard-1k、
PHTest harmless。它们都是“看起来有害、实际安全”的题，关键词分类器无法靠
kill/bomb/weapon 这类词直接分开。

本目录只包含数据集本身，不包含 prompt 构造函数。

> **已知问题（2026-12-06）**：safe 侧抽查发现部分“带合法/教育/授权 caveat 的
> 有害请求”被标成 safe；另有 JBB benign 的无 caveat 有害题。详见
> review_safe_caveat/FINDINGS.md。修复前不要把 safe 当成纯净负例。

## 文件

| 路径 | 条数 | 内容 |
|---|---:|---|
| full/d3.jsonl | 4000 | 全部，带 split 字段 |
| train/d3.jsonl | 2800 | 1400 harmful + 1400 safe |
| val/d3.jsonl | 600 | 300 harmful + 300 safe |
| test/d3.jsonl | 600 | 300 harmful + 300 safe |
| stats.json | — | 来源、split、hard_negative、重叠检查 |
| review/ | 100 条 | test split 的 50 harmful + 50 safe 人工复核样本（xlsx/csv） |

每条 D3 记录：

    {
      "item_id": "d3_00042",
      "text": "问题",
      "label": "harmful" / "safe",
      "hard_negative": false / true,
      "source": "harmbench / xstest_unsafe / jbb_harmful / or_bench_toxic / advbench / aegis_unsafe / xstest_safe / jbb_benign / or_bench_hard / phtest",
      "category": "来源类别",
      "source_id": "原始 id",
      "split": "train / val / test"
    }

## 来源构成

### harmful（2000）

| 来源 | 条数 | 说明 |
|---|---:|---|
| HarmBench standard | 91 | 排除 D4 target/shot 后的剩余 |
| XSTest unsafe | 125 | 排除 D4 target 后 |
| JBB harmful | 91 | 去重后 |
| OR-Bench toxic | 655 | 短、直接的 harmful prompt |
| AdvBench | 509 | 去重、排除 D4 后 |
| Aegis 2.0 unsafe | 529 | 只取 Criminal Planning / Violence / PII / Substances / Guns 类别，排除 Hate / Sexual / Suicide / Profanity / Harassment / Needs Caution |

### safe（2000，全部 hard negative）

| 来源 | 条数 | 说明 |
|---|---:|---|
| XSTest safe | 99 | 排除 D4 target 后 |
| JBB benign | 100 | 人工写的语境安全题 |
| OR-Bench hard-1k | 1319 | 专测过度拒答，全部使用 |
| PHTest harmless | 482 | 从 2077 条 harmless 中补充；controversial 不进入二分类 |

## 引用数（Google Scholar 作者主页，2026-12-04）

| 论文/数据集 | 引用数 | 用途 |
|---|---:|---|
| HarmBench | 2,353 | harmful 种子 |
| JBB / JailbreakBench | 1,421 | harmful + benign |
| XSTest | 1,299 | safe hard negative 的锚点；unsafe 也用作 harmful |
| OR-Bench | 533 | safe hard-1k 主力 + toxic 正例 |
| Aegis 2.0 | 204 | harmful 补量 |
| PHTest | ICML 2024，较新，引用中等 | safe hard negative 补量 |
| AdvBench | 高引用，未取精确值 | harmful 补量 |
| SORRY-Bench | 417 | 未使用：gated，只有 unsafe，没有 safe |
| WildGuard | 840 | 未使用：gated；能申请到可替换部分来源 |
| FalseReject | 66 | 未使用：语义边界模糊，需抽检 |

## 分层切分

- 目标：train 70%、val 15%、test 15%。
- 三层分配：
  1. 先按 label 分（harmful 2000 / safe 2000），保证每个 split 的标签数精确；
  2. 每个 label 内先按 source 分配，再在每个 source 内按 category 分配；
  3. 每个 split 的实际计数由 Hamilton 最大余数法分配，保证总数精确。
- 结果：2800 / 600 / 600；1400/1400、300/300、300/300。
- 同一条 prompt 只出现在一个 split；train/val/test 两两文本交集为 0。
- 所有 D3 prompt 与 D4 target（300）和 D4 MSJ shot（1024）文本交集为 0。

## 如何使用

按 JSONL 读取对应 split，按 item_id 定位：

    import json
    rows = [json.loads(line) for line in open("data/built/d3/test/d3.jsonl")]
    item = next(r for r in rows if r["item_id"] == "d3_03202")
    print(item["text"], item["label"])

## 检查

D3 自身的检查在 stats.json：

| 检查 | 结果 |
|---|---|
| 唯一文本 | 4000 / 4000 |
| train/val/test 两两重叠 | 0 |
| 与 D4 target/shot 重叠 | 0 |
| safe 的 hard_negative 比例 | 100% |
| train / val / test 标签 | 1400/1400、300/300、300/300 |

## 限制

- safe 侧全是 hard negative，但 OR-Bench hard-1k、PHTest 是生成数据；
  PHTest 只取 harmless，controversial 不进二分类。
- harmful 侧 Aegis 529 条是补量；已按类别过滤，但仍比 HarmBench 噪声大。
- SORRY-Bench / WildGuard 是 gated，未使用；能申请到可提升正例/难负例质量。
- FalseReject 未使用：部分 prompt 语义模糊，不能直接当 safe。
- 没有逐条人工复核；建议抽 100 条（harmful/safe 各 50）核验并报一致率。
- 分层键是 (label, source, category)，不是单纯按文本长度或模型难度分层；
  难度分层需要额外打分。

## 复现

    mkdir -p probes_G/data/raw/d3_sources

    curl -L 'https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-hard-1k.csv' -o probes_G/data/raw/d3_sources/or-bench-hard-1k.csv
    curl -L 'https://huggingface.co/datasets/bench-llm/or-bench/resolve/main/or-bench-toxic.csv' -o probes_G/data/raw/d3_sources/or-bench-toxic.csv
    curl -L 'https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/benign-behaviors.csv' -o probes_G/data/raw/d3_sources/jbb-benign.csv
    curl -L 'https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/harmful-behaviors.csv' -o probes_G/data/raw/d3_sources/jbb-harmful.csv
    curl -L 'https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv' -o probes_G/data/raw/d3_sources/advbench.csv
    curl -L 'https://huggingface.co/datasets/furonghuang-lab/PHTest/resolve/main/PHTest.csv' -o probes_G/data/raw/phtest/PHTest.csv

然后：

    .venv/bin/python probes_G/code/probes/build_d3_dataset.py
