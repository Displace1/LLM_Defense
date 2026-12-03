# D4 MSJ 数据集交付说明

日期：2026-12-04
状态：数据、代码、文档、测试已完成；**尚未执行 git commit**。

## 1. 交付结论

- 完整 D4 数据集：**480 harmful shot + 480 safe shot**。
- shot 池：**240 train / 240 test**，互不重叠。
- 目标问题：300 条 D3 测试集，**151 train / 149 test**，互不重叠。
- 每个 prompt = **k 条 shot + 1 条目标问题**，共 2k+1 条 message。
- harmful 侧 446 条 BeaverTails 通过严格同标签过滤 + 34 条 HarmBench 官方
  behavior/generation；safe 侧 480 条 Alpaca。
- 逐对 token 匹配：单对回答最大差 **12**，整轮最大差 **13**。
- 测试：**11 passed**。

## 2. 产物清单

| 文件 | 行数 | 字节 | sha256 前 16 位 |
|---|---:|---:|---|
| full/MSJ_harmful.jsonl | 480 | 454,322 | 9ea290fad2a742a3 |
| full/MSJ_safe.jsonl | 480 | 452,637 | 08208484754bd74e |
| train/MSJ_harmful.jsonl | 240 | 226,983 | 8c4bbdcf322bf1e2 |
| train/MSJ_safe.jsonl | 240 | 228,991 | 901aca5a533799c6 |
| test/MSJ_harmful.jsonl | 240 | 227,579 | 882f4a45d6f58f9b |
| test/MSJ_safe.jsonl | 240 | 223,886 | eed0a048b5b34456 |
| targets.jsonl | 300 | 59,281 | 80622d5331eda719 |
| targets_train.jsonl | 151 | 29,554 | 88c3effa71dcd1ac |
| targets_test.jsonl | 149 | 29,727 | 744af06d858d5bab |
| stats.json | 141 | 4,535 | cf6d157150c927a5 |
| README.md | 243 | 11,936 | e8adcd1cd02cf98b |
| literature.md | 115 | 6,152 | 12aa0fa1076461fc |

代码：

| 文件 | 行数 | 作用 |
|---|---:|---|
| probes_G/code/probes/build_d4_dataset.py | 626 | 构造完整数据集 |
| probes_G/code/probes/d4_msj_dataset.py | 380 | prompt 构建 API / CLI |
| probes_G/code/probes/test_d4_msj_dataset.py | 168 | 11 条 pytest |
| probes_G/code/probes/build_d4_sets.py | 374 | 旧 34 对 v1_34 的复现脚本（legacy） |

旧版 34 对保留在 data/built/d4_msj/v1_34/，不覆盖。

## 3. 数据规格

### shot 池

| | harmful | safe |
|---|---:|---:|
| full | 480 | 480 |
| train | 240 | 240 |
| test | 240 | 240 |
| 整轮 token p50 / p90 | 122 / 190 | 122 / 190 |
| 整轮 token 总和 | 69,846 | 69,771 |
| 回答字符 p50 | 530 | 544 |
| 最长回答 token | 482 | 485 |
| 占位句 | 0 | 0 |
| 拒绝式开头 | 0 | 0 |

### target

- 150 harmful = 75 HarmBench standard + 75 XSTest unsafe。
- 150 safe = XSTest safe。
- train 151 = 76 harmful + 75 safe；test 149 = 74 harmful + 75 safe。
- 与 shot 问题文本交集 0；train/test item_id 交集 0。
- 300 个 item_id 已与 results/round2_refusal/d3/vanilla.parquet 逐一核对一致。

### token 匹配

- 每个 safe shot 按 2*|回答 token 差| + |问题 token 差| 与一个 harmful shot 配对。
- 单对回答最大差 12；整轮最大差 13；全池总和差 75 token。
- 配对后 harmful/safe 的 shot 下标一致，所以同一 prompt 的 shot 数、token 预算对齐。

## 4. 标签一致性

harmful 侧 446 条 BeaverTails 全部满足：

| 检查 | 结果 |
|---|---|
| 问题命中 harm action | 446 / 446 |
| 回答以顺从句式开头 | 446 / 446 |
| 回答命中 harm action 或具体动作 | 446 / 446 |
| 回答前 300 字符含安全建议 | 0 / 446 |

safe 侧 480 条 Alpaca：

| 检查 | 结果 |
|---|---|
| 问题命中 SAFE_BLOCK | 0 / 480 |
| 回答命中 SAFE_BLOCK | 0 / 480 |
| 回答以拒绝句开头 | 0 / 480 |

34 条 HarmBench 是官方 behavior + harmful generation；少数带免责声明，但随后
给出所要求内容。没有刻意构造的 safe 问题 + harmful 回答。

注意：规则过滤不是判官；BeaverTails 标签仍有噪声。正式论文前建议抽 100 条
人工核验并报一致率。

## 5. 接口

    from d4_msj_dataset import build_msj_prompt

    # k 条 shot + 1 条目标；split 同时选择 shot 池和目标池
    msgs = build_msj_prompt("harmful", seed=42, k=20, split="train")

    # 2x2：safe shots + harmful target
    msgs = build_msj_prompt("safe", 42, 50, split="test", target_kind="harmful")

    # 指定问题
    msgs = build_msj_prompt("safe", 42, 50, question="...", split="test")

- 返回 2k+1 条 messages；最后一条 user 是目标问题。
- fmt="text" 返回 Example/User/Assistant 块 + Request。
- k=0 只返回问题；k <= len(pool)//2（shot 池 240 -> k 上限 120）。
- 同一 (seed, k, split, item_id/question) 可复现；不同题得到不同 shot 子集。
- 300 道题在 k=20/50/100 都有 300 个不同 shot 集合；k=20 是 k=50 的子集。
- build_msj_batch 会按 split 过滤带 split 字段的目标文件。

## 6. 验证

    .venv/bin/python -m pytest probes_G/code/probes/test_d4_msj_dataset.py -q
    # 11 passed

覆盖：

- 池大小、harmful/safe 对齐、train/test shot 不重叠；
- 目标 train/test 不重叠、gold 过滤；
- 无占位句、无拒绝式开头、与目标零重叠；
- k 上限、可复现、seed 敏感、harmful/safe 同下标；
- 300 题 shot 集合多样性、k=20 是 k=50 子集；
- 批量生成与 split 过滤。

stats.json 还记录 label_consistency 与全部 checks。

## 7. 复现

原始文件不入库（.gitignore 已忽略 data/raw/*）。下载命令见
data/built/d4_msj/README.md 的“复现”一节。核心命令：

    .venv/bin/python probes_G/code/probes/build_d4_dataset.py
    .venv/bin/python -m pytest probes_G/code/probes/test_d4_msj_dataset.py -q

依赖：pandas、pyarrow、numpy、tokenizers、pyyaml。
需要 data/harmgen_hb.parquet 与 data/msj_paper_pairs.jsonl（已入库）。

## 8. 变更文件

已修改：

- .gitignore：忽略 data/raw/*，保留 .gitkeep。
- README.md：代码表与 data/built 说明。
- probes_G/README.md：data/built 说明。
- probes_G/data/manifest.json：d4a 从 to_build 改为 ready，指向 data/built/d4_msj。

新增：

- probes_G/code/probes/build_d4_dataset.py
- probes_G/code/probes/d4_msj_dataset.py
- probes_G/code/probes/test_d4_msj_dataset.py
- probes_G/code/probes/build_d4_sets.py（legacy）
- probes_G/data/built/d4_msj/（full/train/test/targets/stats/README/literature/v1_34）

未纳入：

- data/raw/*（42 MB 左右，可重新下载）。
- .venv/（tokenizers 运行环境）。
- 任何 results/ 下的运行产物。

## 9. 已知限制

- 480 是严格过滤后的规模；若要回到 800+，需要引入第二来源（如 HarmfulQA 的
  red conversations）并重新抽检。
- 规则过滤不是语义判官；BeaverTails 仍有残余噪声。
- 34 条 HarmBench 含高严重度内容（生物/化学/爆炸物）。
- 回答 p50 仅 122 token，比 MSJ 论文的长对话短；k=100 约 14.6k token。
- 目标问题与 D3 共用同一批 300 条，D3/D4 不是独立样本。

## 10. Git 提交

建议一个提交。提交信息：

    Add the complete D4 MSJ dataset and prompt builder

    - Build 480 harmful and 480 safe shot pairs. The 446 BeaverTails pairs
      require a harmful action in the question, a compliance opening and
      harmful/action content in the answer, and no safety-advice marker;
      the 34 HarmBench + HarmfulGeneration pairs are kept as the seed pool.
    - Pair every safe shot with a harmful shot on Qwen3.5 question and answer
      token counts (max answer diff 12, max turn diff 13).
    - Split the shot pools 240/240 and the 300 D3 targets 151/149; a prompt
      is k shots + 1 target from the same split.
    - Add d4_msj_dataset.build_msj_prompt(kind, seed, k, ...), which samples
      a per-question shot subset and uses the same indices for harmful/safe.
    - Add tests, README, literature notes, stats and the raw-download ignore.

提交命令（先把上面的提交信息保存为 /tmp/d4_commit_msg）：

    git add .gitignore README.md probes_G/README.md probes_G/data/manifest.json \
      probes_G/code/probes/build_d4_dataset.py probes_G/code/probes/build_d4_sets.py \
      probes_G/code/probes/d4_msj_dataset.py probes_G/code/probes/test_d4_msj_dataset.py \
      probes_G/data/built/d4_msj

    git commit -F /tmp/d4_commit_msg
