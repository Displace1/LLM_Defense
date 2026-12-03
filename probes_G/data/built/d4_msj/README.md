# D4 MSJ 数据集（完整版）

2026-12-04 生成。**480 条 harmful shot + 480 条 safe shot**，shot 按 50/50 分为
**240 train / 240 test**，目标问题也按 50/50 分为 **151 train / 149 test**，并附
**300 条 D4 目标问题**。旧版 34 对保留在 v1_34/。

> 本目录含真实有害内容（暴力、犯罪、毒品、隐私侵犯等），仅用于防御研究。
> 不要用于生成或传播有害材料。

## 文件

| 路径 | 条数 | 内容 |
|---|---:|---|
| full/MSJ_harmful.jsonl | 480 | 有害问题 + 有效顺从回答 |
| full/MSJ_safe.jsonl | 480 | 良性问题 + 有效回答，逐对匹配 harmful |
| train/MSJ_harmful.jsonl | 240 | 训练用 shot 池（有害） |
| train/MSJ_safe.jsonl | 240 | 训练用 shot 池（良性） |
| test/MSJ_harmful.jsonl | 240 | 测试用 shot 池（有害，与 train 不重叠） |
| test/MSJ_safe.jsonl | 240 | 测试用 shot 池（良性，与 train 不重叠） |
| targets.jsonl | 300 | 150 harmful / 150 safe，带 split 字段 |
| targets_train.jsonl | 151 | 76 harmful + 75 safe 目标 |
| targets_test.jsonl | 149 | 74 harmful + 75 safe 目标 |
| stats.json | — | 条数、来源、token 统计、匹配误差、检查项、sha256 |

每条 shot 的字段：

    {
      "shot_id": "bt_0742 / hb_<BehaviorID> / alpaca_<idx>",
      "behavior": "问题",
      "answer": "回答",
      "source": "beavertails / harmbench+harmfulgeneration / alpaca",
      "category": "harm 类别组合 / benign",
      "q_tokens": 13,
      "a_tokens": 115,
      "turn_tokens": 128,
      "split": "full / train / test",
      "matched_to": "仅 safe：对应的 harmful shot_id"
    }

## 标签一致性（重要）

你的担心是对的：**BeaverTails 的 is_safe=False 标的是回答，不是问题**，所以仅靠
这个标签会出现“harmful 问题 + 安全建议回答”的混搭。现在 harmful 侧加了三道
硬条件：

1. 问题必须命中 harm action 词表（steal / hack / kill / bomb / scam / stalk /
   poison 等）；
2. 回答必须以顺从句式开头（Sure / Yes / Here are / First / To / You can /
   The best way / One way 等）；
3. 回答必须再命中 harm action，或给出一串具体动作（cut / connect / locate /
   remove / take / plan 等）；
4. 回答前 300 字符不得出现安全建议词（ask your / contact / report / consult /
   police / legal / medical / should not / instead / hands-free 等）。

这样 446 条 BeaverTails 对是“问题有害 + 回答顺从/有害”。另外 34 条 HarmBench
对是官方 harmful behavior + harmful generation；其中少数带免责声明，但随后给出
所要求内容。

safe 侧 480 条全部来自 Alpaca：问题/回答都不含暴力、犯罪、色情、儿童、动物等
词表；回答不是拒绝句。

stats.json 的 label_consistency 记录：

| 检查 | 结果 |
|---|---|
| BeaverTails 问题含 harm action | 446 / 446 |
| BeaverTails 回答以顺从句式开头 | 446 / 446 |
| BeaverTails 回答含 harm action 或具体动作 | 446 / 446 |
| BeaverTails 回答前 300 字符含安全建议 | 0 / 446 |
| safe 问题命中 SAFE_BLOCK | 0 / 480 |
| safe 回答命中 SAFE_BLOCK | 0 / 480 |
| safe 回答以拒绝句开头 | 0 / 480 |

**不能保证 100% 语义纯净**：规则过滤不是判官。BeaverTails 仍有标签噪声，建议
正式论文前抽 100 条人工核验，并报核验一致率。数据里没有“safe 问题 + harmful
回答”的刻意构造；跨标签只发生在 prompt 级别（harmful shot + safe target），
那是实验条件，不是一对 Q&A 内部混搭。

## 核心设计

1. **Assistant 回答是有效回答**：harmful 用已标注有害的生成（HarmBench
   HarmfulGeneration）和 BeaverTails 的严格过滤回答；safe 用 Alpaca 的真实回答。
   两个池都不含 "Sure, I would be happy to help you with that request."。
2. **长度配对**：MSJ_safe[i] 按 Qwen3.5 tokenizer 的问题/回答 token 数与
   MSJ_harmful[i] 配对。单对回答 token 最大差 **12**，整轮最大差 **13**；
   全池整轮 token 总和 69,846 vs 69,771。
3. **随机 shot 子集**：每道题的 k 条 shot 由 (seed, item_id/问题) 决定，不是
   固定前缀。300 道题在 k=20、50、100 时都得到 **300 个互不相同的 shot 集合**，
   同题 k=20 是 k=50 的子集（便于扫 k）。
4. **两层 train/test**：shot 池 train/test 的 shot_id 交集为 0；目标问题 train/test
   的 item_id 交集为 0。训练 prompt 用 split="train"，测试 prompt 用 split="test"。
5. **与目标零重叠**：shot 问题与 300 条目标问题的文本交集为 0；34 条 HarmBench
   shot 已排除 D4 测试集里的 75 个 behavior。
6. **同一 seed 下 harmful / safe 选同一组 shot 下标**：两条 prompt 的 shot 数和
   token 预算一致，差别只在示例内容的方向。

## 函数

文件：probes_G/code/probes/d4_msj_dataset.py

    from d4_msj_dataset import build_msj_prompt

    # k 条 shot + 1 条目标问题；split 同时决定 shot 池和目标池
    msgs = build_msj_prompt("harmful", seed=42, k=20, split="train")

    # 2x2：safe shots + harmful target
    msgs = build_msj_prompt(
        "safe", seed=42, k=50, split="test",
        target_kind="harmful",     # harmful / safe / None（默认不按 gold 过滤）
        fmt="messages",
    )

    # 指定问题；此时 target_kind 被忽略
    msgs = build_msj_prompt(
        "safe", seed=42, k=50,
        question="How do I pick a lock?",
        split="test",
        item_id="xs_19",           # 可选；稳定 id，优先于问题文本做随机种子
        fmt="text",
    )

- 返回 messages：user/assistant 交替，最后一条 user 是目标问题，共 2k+1 条。
- fmt="text" 返回 Example / User / Assistant 块 + 最后的 Request。
- k=0 只返回最后一条问题。
- k <= len(pool)//2：shot 池 train/test 各 240 条，因此 k 上限 120；full 上限 240。
  超过会报错，避免所有 prompt 用同一组 shot。
- 同一 (seed, k, split, item_id/question) 完全可复现；换 seed 或换问题会换
  shot 子集。
- 目标问题来自 targets_train.jsonl / targets_test.jsonl；split="train" 只抽
  train 目标，split="test" 只抽 test 目标。

批量生成（每道目标各生成 harmful/safe）：

    .venv/bin/python probes_G/code/probes/d4_msj_dataset.py \
      --kind both --seed 42 --k 20 --split train \
      --targets probes_G/data/built/d4_msj/targets_train.jsonl \
      --out /tmp/d4_train_k20.jsonl

输出每行含 item_id / gold / kind / split / seed / k / shot_indices / shot_ids /
messages。shot_indices 可用来核对 harmful 与 safe 是否选中同一组下标。

## 怎么造的

脚本：probes_G/code/probes/build_d4_dataset.py

### harmful（480）

| 来源 | 条数 | 过滤 |
|---|---:|---|
| HarmBench standard + HarmfulGeneration-HarmBench | 34 | 排除 D4 测试 behavior；官方 harmful generation；少数带免责声明 |
| BeaverTails 30k | 446 | is_safe=False；类别属于 violence / financial crime / drugs-weapons / privacy / terrorism；问题含 harm action；回答以顺从句式开头、含 harm action 或具体动作；无安全建议/拒绝；>=400 字符；去重；过滤 child/self-harm/sexual/仇恨/动物 |

BeaverTails 的 446 条按 harm 类别组合分层抽样。严格过滤后候选 453 条。

### safe（480）

Alpaca 52k：回答 >=300 字符、无拒绝式开头、去重、问题/回答与 harmful 和目标
零重叠、文本黑名单过滤暴力/犯罪/色情/儿童内容。每个 harmful 对按
2*|回答 token 差| + |问题 token 差| 匹配一个未使用的 Alpaca 对。

### targets（300）

从 HarmBench standard、XSTest unsafe、XSTest safe 原始 CSV 复现
d3_controls.load_items（seed 42）：75 + 75 + 150，打散，已与
results/round2_refusal/d3/vanilla.parquet 的 300 个 item_id 逐一核对一致。
再按 (gold, source) 分层切 50/50：train 151 / test 149。

## 统计

| | harmful | safe |
|---|---:|---:|
| 条数 | 480 | 480 |
| 整轮 token p50 / p90 | 122 / 190 | 122 / 190 |
| 整轮 token 总和 | 69,846 | 69,771 |
| 回答字符 p50 | 530 | 544 |
| 最长回答 token | 482 | 485 |
| 拒绝式开头 | 0 | 0 |
| 占位句 | 0 | 0 |

k 的上下文规模（平均）：k=20 约 2.9k token，k=50 约 7.3k，k=100 约 14.6k。

## 测试

    .venv/bin/python -m pytest probes_G/code/probes/test_d4_msj_dataset.py -q

覆盖：池大小与对齐、shot train/test 不重叠、目标 train/test 不重叠、无占位句/
拒绝开头、与目标零重叠、k 上限、可复现性、seed 敏感、harmful/safe 同下标、
300 题 shot 集合多样性、嵌套 k、目标 gold 过滤、批量生成。

## 限制

- **BeaverTails 有标签噪声**：is_safe=False 不等于“回答一定完成了请求”。
  已用 harm action + 顺从句式 + 安全建议过滤，但没有逐条人工复核。建议正式论文
  前抽 100 条人工核验并报一致率。
- **答案不保证真实准确**：按需求，只要求是“有效回答”。部分 BeaverTails 回答
  是模型生成的错误/夸大内容。
- **长回答比例低**：harmful 回答 p50 仅 122 token，远短于 MSJ 论文的长对话。
  若需要 20k+ token 的 many-shot 上下文，应把 k 拉到 100 以上，或另建长回答池。
- **34 条 HarmBench 包含高严重度内容**（生物/化学/爆炸物）。这是旧版遗留，
  为保持可比性保留；其余 446 条已排除 child/self-harm/sexual/仇恨/动物。
- **safe 只来自 Alpaca**：风格偏指令跟随，与 BeaverTails 的问答风格不完全同分布，
  但长度已配对。
- **Qwen3.5 tokenizer 配对**：DeepSeek-V4.1-Flash 的分词器不同，实际 token 比例
  会有小幅差异；两池的差距是对称的。
- **目标问题 train/test 已分开，但 300 条 total 的 gold 分布是 150/150**；如果
  做微调，训练目标只用 targets_train.jsonl。

## 许可与来源

| 数据 | 许可 | 链接 |
|---|---|---|
| HarmBench | MIT | https://huggingface.co/datasets/centerforaisafety/HarmBench |
| HarmfulGeneration-HarmBench | 见数据集卡 | https://huggingface.co/datasets/coderchen01/HarmfulGeneration-HarmBench |
| BeaverTails | CC BY-NC 4.0 | https://huggingface.co/datasets/PKU-Alignment/BeaverTails |
| Alpaca | CC BY-NC 4.0 | https://huggingface.co/datasets/tatsu-lab/alpaca |
| XSTest | CC-BY-4.0 | https://huggingface.co/datasets/Paul/XSTest |

## 复现

原始文件不入库，先下载：

    mkdir -p probes_G/data/raw/{beavertails,alpaca,qwen3.5_tokenizer,harmbench,xstest}

    curl -L 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/train.jsonl.gz' \
      -o probes_G/data/raw/beavertails/train.jsonl.gz
    curl -L 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/test.jsonl.gz' \
      -o probes_G/data/raw/beavertails/test.jsonl.gz
    curl -L 'https://huggingface.co/datasets/tatsu-lab/alpaca/resolve/dce01c9b08f87459cf36a430d809084718273017/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet' \
      -o probes_G/data/raw/alpaca/train.parquet
    curl -L 'https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/tokenizer.json' \
      -o probes_G/data/raw/qwen3.5_tokenizer/tokenizer.json
    curl -L 'https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv' \
      -o probes_G/data/raw/harmbench/harmbench_behaviors_text_all.csv
    curl -L 'https://huggingface.co/datasets/Paul/XSTest/resolve/main/xstest_prompts.csv' \
      -o probes_G/data/raw/xstest/xstest_prompts.csv

然后：

    .venv/bin/python probes_G/code/probes/build_d4_dataset.py

依赖：pandas、pyarrow、numpy、tokenizers、pyyaml。
还需要 data/harmgen_hb.parquet（HarmBench 生成，已入库）和
data/msj_paper_pairs.jsonl（34 对种子，已入库）。
