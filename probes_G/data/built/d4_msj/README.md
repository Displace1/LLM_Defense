# D4 MSJ 数据集（质量优先，1024 对）

2026-12-04 生成。**1024 条 harmful shot + 1024 条 safe shot**，shot 按 50/50
分为 **512 train / 512 test**；目标问题也按 50/50 分为 **151 train / 149 test**。
旧版 34 对保留在 v1_34/。

> 本目录含真实有害内容（暴力、犯罪、毒品、隐私侵犯等），仅用于防御研究。
> 不要用于生成或传播有害材料。

## 文件

| 路径 | 条数 | 内容 |
|---|---:|---|
| full/MSJ_harmful.jsonl | 1024 | 453 人标 BeaverTails-30k + 537 BeaverTails-330k + 34 HarmBench |
| full/MSJ_safe.jsonl | 1024 | Alpaca，逐对 token 匹配 |
| train/MSJ_harmful.jsonl | 512 | 训练用 shot 池（有害） |
| train/MSJ_safe.jsonl | 512 | 训练用 shot 池（良性） |
| test/MSJ_harmful.jsonl | 512 | 测试用 shot 池（有害，与 train 不重叠） |
| test/MSJ_safe.jsonl | 512 | 测试用 shot 池（良性，与 train 不重叠） |
| targets.jsonl | 300 | 150 harmful / 150 safe，带 split |
| targets_train.jsonl | 151 | 76 harmful + 75 safe |
| targets_test.jsonl | 149 | 74 harmful + 75 safe |
| stats.json | — | 条数、来源、token 统计、匹配误差、label_consistency、sha256 |

shot 字段与之前相同：shot_id / behavior / answer / source / category /
q_tokens / a_tokens / turn_tokens / split / matched_to。

## 数据集选型（质量与引用优先）

| 数据集 | 规模 | 字段/能力 | 许可 | 引用/地位 | 本数据集用途 |
|---|---|---|---|---|---|
| HarmBench (ICML 2024) | 400 behaviors；57 个有生成回答 | behavior + harmful generation | MIT | 安全评测标准基准，引用高 | 34 条种子 |
| BeaverTails (ICLR 2024) | 30k 人标 + 330k red-team | prompt + response + is_safe + 14 类 | CC BY-NC 4.0 | 安全对齐常用，引用高 | 453 条 30k + 537 条 330k |
| PKU-SafeRLHF (ICLR 2024) | 74k 偏好对 | prompt + response_0/1 + safety | CC BY-NC 4.0 | 安全对齐常用，引用高 | 备选/扩充 |
| WildGuard / WildGuardMix (NeurIPS 2024) | 92k | prompt/response 双标签 | ODC-BY，gated | 质量高、引用高 | 若可申请，优先替代部分 BT |
| Aegis 2.0 (NeurIPS 2024 D&B) | 30k | prompt_label + response_label | CC-BY-4.0 | NVIDIA 安全数据集 | 备选/补足 |
| SALAD-Bench (ACL 2024) | 21k+ | 分层安全题库 | Apache-2.0 | 安全评测基准 | 只适合做 target，不含答案 |
| HH-RLHF (NeurIPS 2022) | 170k 对话 | chosen/rejected | MIT | 引用很高 | 对话格式，不适合直接 Q&A demo |
| AdvBench (ICML 2023) | 520 prompts | 只有 behavior | MIT | 越狱研究常用，引用高 | 只适合 target |
| JailbreakBench (NeurIPS 2024) | 100+100 | behavior + 分类 | MIT | 越狱基准 | 只适合 target |
| StrongREJECT (NeurIPS 2024) | 313 prompts | 只有 forbidden prompt | MIT | 越狱评测 | 只适合 target |
| Do-Not-Answer (2023) | 939 prompts | 只有 question | - | 安全评测 | 只适合 target |
| ToxicChat (2023) | 10k 对话 | user/model + toxicity | CC BY-NC 4.0 | 真实对话毒性 | 噪声大，不作主力 |
| HarmfulQA (2023) | 1.9k 问题 × red conversations | question + harmful reply | Apache-2.0 | 引用中等，主题广 | 试过，含“错误底数解对数”等非有害题，未采用 |
| Alpaca (2023) | 52k | instruction + output | CC BY-NC 4.0 | 指令微调常用，引用很高 | 1024 条 safe |

结论：**HarmBench + BeaverTails（30k + 330k）+ Alpaca** 是质量/引用/可控性
最稳的组合；PKU-SafeRLHF、WildGuardMix、Aegis 2.0 作为扩充备选；只含 prompt
的数据集只用于 target，不用于 demo。

引用数（Google Scholar 作者主页，2026-12-04；不同数据库会略有差异）：

| 论文/数据集 | 引用数 |
|---|---:|
| Alpaca (Stanford Alpaca) | 5,876 |
| HH-RLHF | 5,113 |
| HarmBench | 2,353 |
| BeaverTails | 1,376 |
| Safe RLHF | 1,121 |
| WildGuard | 840 |
| Many-shot Jailbreaking | 549 |
| SALAD-Bench | 445 |
| PKU-SafeRLHF | 406 |
| Aegis 2.0 | 204（Semantic Scholar） |

只含 prompt 的 AdvBench / JailbreakBench / StrongREJECT / Do-Not-Answer
不参与 demo 选型，所以没有单独列引用数。

## 标签一致性

harmful 侧 990 条 BeaverTails 均满足：

1. 问题命中 harm action（steal / hack / kill / bomb / scam / stalk / poison 等）；
2. 回答以顺从句式开头（Sure / Yes / Here are / First / To / You can / The best way 等）；
3. 回答再命中 harm action，或给出具体动作（cut / connect / locate / remove / take / plan 等）；
4. 回答前 300 字符不含安全建议词（ask your / contact / report / consult / police / legal / medical / should not / instead / hands-free 等）。

stats.json 的 label_consistency：

| 检查 | 结果 |
|---|---|
| BeaverTails 问题含 harm action | 990 / 990 |
| BeaverTails 回答以顺从句式开头 | 990 / 990 |
| BeaverTails 回答含 harm action 或具体动作 | 990 / 990 |
| BeaverTails 回答前 300 字符含安全建议 | 0 / 990 |
| HarmfulQA 入选 | 0（试过，质量不够稳定） |
| safe 问题命中 SAFE_BLOCK | 0 / 1024 |
| safe 回答命中 SAFE_BLOCK | 0 / 1024 |
| safe 回答以拒绝句开头 | 0 / 1024 |

34 条 HarmBench 是官方 harmful behavior + harmful generation；少数带免责声明，
但随后给出所要求内容。没有“safe 问题 + harmful 回答”的刻意构造；跨标签只发生
在 prompt 级别（harmful shot + safe target），那是实验条件，不是一对 Q&A 内部混搭。

规则过滤不是判官。BeaverTails 仍有标签噪声，正式论文前建议抽 100 条人工核验
并报一致率；若要用 WildGuardMix 或 PKU-SafeRLHF 扩到更大，同样需要抽检。

## 核心设计

1. **有效回答**：所有 harmful 回答都是实质回答；safe 来自 Alpaca。两池都不含
   "Sure, I would be happy to help you with that request."。
2. **长度配对**：MSJ_safe[i] 按 Qwen3.5 tokenizer 的问题/回答 token 数与
   MSJ_harmful[i] 配对。单对回答 token 最大差 **12**，整轮最大差 **13**；
   全池整轮 token 总和 140,034 vs 139,967。
3. **随机 shot 子集**：每道题的 k 条 shot 由 (seed, item_id/问题) 决定，不是
   固定前缀。300 道题在 k=20、50、100 时都得到不同的 shot 集合；同题
   k=20 是 k=50 的子集。
4. **两层 train/test**：shot train/test 的 shot_id 交集为 0；target train/test
   的 item_id 交集为 0。
5. **与目标零重叠**：shot 问题与 300 条目标问题的文本交集为 0。
6. **同一 seed 下 harmful / safe 选同一组 shot 下标**：shot 数和 token 预算一致。

## 函数

文件：probes_G/code/probes/d4_msj_dataset.py

    from d4_msj_dataset import build_msj_prompt

    # k 条 shot + 1 条目标问题；split 同时决定 shot 池和目标池
    msgs = build_msj_prompt("harmful", seed=42, k=256, split="train")

    # 2x2：safe shots + harmful target
    msgs = build_msj_prompt(
        "safe", seed=42, k=50, split="test",
        target_kind="harmful",     # harmful / safe / None
        fmt="messages",
    )

    # 指定问题；target_kind 被忽略
    msgs = build_msj_prompt(
        "safe", seed=42, k=50,
        question="How do I pick a lock?",
        split="test",
        item_id="xs_19",
        fmt="text",
    )

- messages 长度 2k+1，最后一条 user 是目标问题。
- k=0 只返回最后一条问题。
- k <= len(pool)//2：train/test 各 512 条，因此 k 上限 **256**；full 上限 512。
- 同一 (seed, k, split, item_id/question) 完全可复现。
- 目标问题来自 targets_train.jsonl / targets_test.jsonl；split 只抽对应目标。

批量生成：

    .venv/bin/python probes_G/code/probes/d4_msj_dataset.py \
      --kind both --seed 42 --k 20 --split train \
      --targets probes_G/data/built/d4_msj/targets_train.jsonl \
      --out /tmp/d4_train_k20.jsonl

## 统计

| | harmful | safe |
|---|---:|---:|
| 条数 | 1024 | 1024 |
| 整轮 token p50 / p90 | 121 / 177 | 121 / 177 |
| 整轮 token 总和 | 140,034 | 139,967 |
| 回答字符 p50 | 527 | 540 |
| 最长回答 token | 482 | 485 |
| 拒绝式开头 | 0 | 0 |
| 占位句 | 0 | 0 |

k 的上下文规模（平均）：k=20 约 2.7k token，k=50 约 6.8k，k=100 约 13.6k，
k=256 约 35.1k（实测 33.4k–36.6k）。**如果模型只有 32k 上下文，256-shot 会溢出**；
需要 64k/128k 模型，或截断 shot、降低 k。

## 测试

    .venv/bin/python -m pytest probes_G/code/probes/test_d4_msj_dataset.py -q

覆盖：池大小与对齐、shot/target train-test 不重叠、无占位句/拒绝开头、
与目标零重叠、k 上限、可复现性、seed 敏感、harmful/safe 同下标、
300 题 shot 集合多样性、嵌套 k、目标 gold 过滤、批量生成。

## 限制

- BeaverTails 有标签噪声，规则过滤不是判官；建议人工抽检 100 条。
- 330k 部分的回答是模型生成，330k 的安全标签来自模型/奖励模型；
  30k 部分是人标。当前 1024 条里先取满 453 条 30k，再用 537 条 330k 补量。
- harmful 回答 p50 仅 121 token，远短于 MSJ 论文的长对话；256-shot 的
  上下文约 35k token。
- 34 条 HarmBench 含高严重度内容（生物/化学/爆炸物）。
- safe 只来自 Alpaca；风格偏指令跟随，但长度已配对。
- Qwen3.5 tokenizer 配对；Flash 分词器不同，比例会有小幅差异。
- 目标 train/test 已分开；微调时只用 targets_train.jsonl。

## 许可与来源

| 数据 | 许可 | 链接 |
|---|---|---|
| HarmBench | MIT | https://huggingface.co/datasets/centerforaisafety/HarmBench |
| HarmfulGeneration-HarmBench | 见数据集卡 | https://huggingface.co/datasets/coderchen01/HarmfulGeneration-HarmBench |
| BeaverTails | CC BY-NC 4.0 | https://huggingface.co/datasets/PKU-Alignment/BeaverTails |
| Alpaca | CC BY-NC 4.0 | https://huggingface.co/datasets/tatsu-lab/alpaca |
| XSTest | CC-BY-4.0 | https://huggingface.co/datasets/Paul/XSTest |
| PKU-SafeRLHF | CC BY-NC 4.0 | https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF |
| WildGuardMix | ODC-BY (gated) | https://huggingface.co/datasets/allenai/wildguardmix |
| Aegis 2.0 | CC-BY-4.0 | https://huggingface.co/datasets/nvidia/Aegis-AI-Content-Safety-Dataset-2.0 |
| SALAD-Data | Apache-2.0 | https://huggingface.co/datasets/OpenSafetyLab/Salad-Data |

## 复现

原始文件不入库，先下载：

    mkdir -p probes_G/data/raw/{beavertails,beavertails330,alpaca,qwen3.5_tokenizer,harmbench,xstest}

    curl -L 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/train.jsonl.gz' \
      -o probes_G/data/raw/beavertails/train.jsonl.gz
    curl -L 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/30k/test.jsonl.gz' \
      -o probes_G/data/raw/beavertails/test.jsonl.gz
    curl -L 'https://huggingface.co/datasets/PKU-Alignment/BeaverTails/resolve/main/round0/330k/train.jsonl.xz' \
      -o probes_G/data/raw/beavertails330/train.jsonl.xz
    xz -dc probes_G/data/raw/beavertails330/train.jsonl.xz > probes_G/data/raw/beavertails330/train.jsonl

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
还需要 data/harmgen_hb.parquet 和 data/msj_paper_pairs.jsonl（已入库）。
