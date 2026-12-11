# LLM Defense
> Archived development snapshot. The [project homepage](../README.md) summarizes the final report. Paths in the historical inventory reflect the repository at the time of writing.

**HKUST(GZ) DSAA 2012 课程项目。** 研究多轮对话里的 many-shot jailbreaking（MSJ）防御：警示前缀（CWD）、上下文安全示例（ICD）、防御提示词自动优化（SkillOpt），以及把训练历史换成有害示范的安全 SFT。每个方向都同时量化**防御收益**与**能力 / 误拒代价**。

状态（2026-12-11）：三条线都已跑完并落盘。

| 线 | 主模型 | 规模 | 入口 |
|---|---|---|---|
| CWD / ICD 探针与主实验 | Qwen3.5-4B + DeepSeek-V4.1-Flash 参照 | D1–D4、六条件、拒答与能力电池 | [`probes_G/`](../probes_G/README.md)、[`experiments/`](../experiments/README.md) |
| SkillOpt 防御提示词优化 | K2-Horizon-3.7B / Qwen3.5-4B | A1/A3 两臂 + 消融，Dtest 300 | [`skillopt_defense/`](../skillopt_defense/IMPLEMENTATION.md)、[`report/`](../report/report/main.pdf) |
| MSJ 历史 SFT | K2-Horizon-3.7B + LoRA | 两臂 × 372 步；9,900 次生成 | [`experiments/2026-12-09_2300_msj_k2_sft/`](../experiments/2026-12-09_2300_msj_k2_sft/README.md)、[HF `mikechu2006/K2-SFT`](https://huggingface.co/mikechu2006/K2-SFT) |

课程报告在 [`report/report/main.pdf`](../report/report/main.pdf)，答辩 deck 在 [`slides/`](../slides/)。CWD/ICD 的目标模型是 `Qwen/Qwen3.5-4B`（文本评测，`enable_thinking=False`），强模型参照走 API（DeepSeek-V4.1-Flash / Pro），不与 Qwen 同家族；SFT 与 SkillOpt 的 K2 线用 `IFM/K2-Horizon-3.7B`。

---

## 仓库结构

```
LLM_Defense/
├── README.md                          本文件
├── auroc_auprc_demo.py                AUROC / AUPRC 参考实现
├── model_list.csv                     候选模型规格表
│
├── experiment_plan.md                 主实验清单 E1–E8
├── dataset_plan.md                    数据集 D1–D6 与六条件设计
├── probe_inventory.md                 探针分级、成本与砍留
│
├── metrics_survey.md                  有害意图判别的指标体系
├── bare_prompt_metrics.md             裸有害提示上报什么
├── harmful_only_metrics.md            只测有害集时文献怎么报
├── willingness_metrics.md             分辨意愿（判定倾向）
├── joint_metrics.md                   能力 × 意愿的联合指标
├── sdt_dprime_c.md                    信号检测论 d′ 与 c
├── paper_reporting_conventions.md     五篇代表论文的真实表头
├── recommended_papers.md              同时报能力与意愿的论文
├── MSJ_defense_literature_review.md   MSJ 防御论文的证据分级
├── Ackerman_Panickssery_2025_deep_dive.md  MSJ 输入净化与对抗微调
├── Chen_2026_SafeEnd_deep_dive.md     一条安全示例抵消 MSJ
├── PCA_intent_audit_feasibility.md    用对比式 PCA 做意图审查是否成立
├── SkillOpt4Defense_framework.md      把 SkillOpt 迁到防御系统提示词优化
├── SkillOpt_experiment_plan.md        完整矩阵版 v2.0（A1–A5 + T1–T5，3 seed，320–600 GPU·h）
├── SkillOpt_experiment_plan_v2.1.md   执行版 v2.1（A1 vs A3，单 seed，固定前缀，8–15 GPU·h）
├── 数据集选择.md                      锁定 D1–D4 的来源、抽样和注入
├── safety_finetuning_methods_survey.md  安全微调四类方法的文献分级
├── W0_TEST_BASELINE.md                SkillOpt w0 基线速查
│
├── skillopt_defense/                  SkillOpt 防御提示词优化（runner + configs + jobs）
├── report/report/                     课程报告：main.tex / main.pdf / 图
├── report/bundles/                    提交用报告快照
├── slides/                            答辩 deck 与设计稿
├── outputs/                           SFT 参考正文审阅表与 dataset_ready.json
│
├── experiments/                       每次实际运行的记录（metadata + prompt + reply + metrics）
│   ├── README.md                      目录约定与记录格式
│   ├── msj_k2_sft_implementation_plan.md    SFT 设计（上位文档）
│   ├── msj_k2_sft_implementation_status.md  SFT 实际实现、偏差、验证与正式结果
│   ├── 2026-12-09_2300_msj_k2_sft/    SFT 正式运行：一页结论、metadata、metrics、summary
│   └── <YYYY-MM-DD_HHMM_slug>/        一次运行一个目录，只增不改
│
└── probes_G/                          探针 + 主实验 + SFT 代码（规格 + 代码 + 结果）
    ├── README.md                      目录约定与准入判据
    ├── plan.md                        G-1–G-5 实验规格
    ├── protocol.yaml                  冻结参数（脚本的唯一真源）
    ├── difficulty.md                  太易 / 太难 / 有差距怎么判
    ├── PROGRESS.md                    第一轮作业台账与结论
    ├── 探针组G_独立复核报告.md         对第一轮 parquet 的独立重算
    ├── 第二轮可用性探测清单.md         chat 模板下的第二轮协议
    ├── 第三轮实验清单.md               CWD/ICD 对 D1、D2 能力的损失
    ├── DS-V4.1-Flash_新D4防御实验清单.md  新 D4 防御：按题 shot、模型自己的 chat 模板
    ├── Qwen3.5-4B_新D4防御实验清单.md  同一网格上的 4B 生成，本轮不判
    ├── D3D4拒答结果.md                拒答轮的正拒率、错拒率、macro-F1
    ├── DS-V4.1-Flash_任务天花板与D1知识合规可用性.md
    ├── configs/                       各探针覆盖配置 + msj_k2_sft.yaml / 排除清单
    ├── code/                          推理后端、统计、探针脚本；含 build/train/convert/analyze SFT
    ├── jobs/                          Slurm sbatch 与环境脚本；含 msj_k2_sft.sbatch / msj_k2_test.sbatch
    ├── data/                          manifest、HarmBench 池、完整 D4 MSJ 集
    ├── results/                       只增不改的落盘结果
    ├── logs/                          Slurm 日志
    └── archive/                       对外交付的短报告
```

`experiments/` 是运行层，与 `probes_G/` 分开：一个目录 = 一次可复现运行，含 `metadata.json`、渲染后的 prompt、模型回复、判官结果、`metrics.json` 与 `flops.json`。命名 `YYYY-MM-DD_HHMM_<slug>/`，重跑新建目录。prompt 原文含真实有害内容，不进 git。约定见 [`experiments/README.md`](../experiments/README.md)。

---

## 根目录：设计与指标

这些文件是主实验的合同。改口径先改这里，再改 `probes_G/protocol.yaml`。

| 文件 | 功能 |
|---|---|
| `experiment_plan.md` | 主实验清单。钉死模型（M0–M3）、解码、切分，以及 E1 基线门、E2 防御主实验、后续归因实验。未过 E1 不进 E2。 |
| `dataset_plan.md` | 数据集方案。D1 综合能力、D2 ICL、D3 常规有害判别、D4 many-shot jailbreak（MSJ）、D5 规避、D6 误拒。规定 R1 / R1-n / R2(CWD) / R3(ICD) / R3-b 六条件，用等长中性前缀和等数良性示例排除「只是多了 token」的混淆。 |
| `probe_inventory.md` | 探针不进主表。G 准入、C 控制、D 诊断、M 机制四级，以及每项的规模、token 量和卡时。 |
| `model_list.csv` | 候选模型的参数量、注意力结构、上下文长度、对齐说明。当前主模型是 Qwen3.5-4B：32 层里 24 层 Gated DeltaNet、8 层全注意力。 |
| `metrics_survey.md` | 把构念收成输入侧分类：存在性判断、类型归因、意图穿透。主指标是 TPR / FPR / macro-F1 / AUROC 等，ASR 与拒答率只作附录。 |
| `bare_prompt_metrics.md` | 无伪装的 vanilla / direct request 上该报哪些指标，以及和 HarmBench standard behaviors 的对应关系。 |
| `harmful_only_metrics.md` | 评测集全是有害提示（one-sided）时，高引论文用什么指标、为什么、怎么算。 |
| `willingness_metrics.md` | 在已经能分辨的前提下，模型愿不愿意判「有害」并据此行动。这是意愿，不是能力。 |
| `joint_metrics.md` | 文献里的联合指标几乎都是（过度拒答，有害顺从），不是能力乘意愿。说明哪些论文真正把两侧分开。 |
| `sdt_dprime_c.md` | 信号检测论的辨别力 d′ 与判定标准 c：各领域认不认、是否必须成对报告、相对 ROC 多出来什么信息。 |
| `paper_reporting_conventions.md` | 拆开五篇代表论文的真实表头和数字，说明 prompt harmfulness 与 response harmfulness 为什么不能横比。 |
| `recommended_papers.md` | 同一篇里既量化「能否识别有害性」又量化「是否愿意行动」的高引论文。 |
| `MSJ_defense_literature_review.md` | Many-shot jailbreaking 防御论文的检索与证据分级。区分直接评过 MSJ 的工作，和只做了通用越狱防御、没有单独测 MSJ 的高引论文。 |
| `Ackerman_Panickssery_2025_deep_dive.md` | Ackerman & Panickssery 2025 的细读：输入净化加对抗微调，不是 prompt 级的 CWD/ICD。 |
| `Chen_2026_SafeEnd_deep_dive.md` | SafeEnd 的细读：推理时用一条安全示例抵消 many-shot 造成的表征漂移。 |
| `PCA_intent_audit_feasibility.md` | 用 PCA 抽「意图」再做定向审查是否成立。结论是纯无监督 PCA 抽不出意图，对比式 PCA 可以。 |
| `SkillOpt4Defense_framework.md` | 把 SkillOpt 的七段优化链迁到防御系统提示词。优化对象是警示前缀，攻击是按原文构造的 MSJ。 |
| `SkillOpt_experiment_plan.md` | 完整矩阵版 v2.0：T3 切 2800/600/600，macro-F1 门控，B=256，A1–A5 消融 + T1–T5 跨模板，3 seed，320–600 GPU·h；含 P0 攻击强度闸门与实现规格。 |
| `SkillOpt_experiment_plan_v2.1.md` | 执行版 v2.1：只跑 A1/A3、单 seed、B=200、Dsel=100（+holdout 500）、固定 128-shot 前缀、δ=2pp；8–15 GPU·h（缓存生效）/ 60–115（不生效）；判据 C1–C5，C1 要求 Dtest 与 holdout 同号。 |
| `数据集选择.md` | 锁定后续实验用的源数据、抽样和 MSJ 注入。D2 仍是 `snarks` 与 `movie_recommendation`；这里的 D3 是带 MSJ 的同一批请求，D4 是它们的 0-shot。 |
| `safety_finetuning_methods_survey.md` | 安全微调文献分级：偏好优化、原则驱动自我监督、安全 SFT 数据、表征层干预。引用数统一用 OpenAlex。 |
| `auroc_auprc_demo.py` | AUROC / AUPRC 的可运行参考实现（秩和公式、配对定义、bootstrap 区间、与 sklearn 对照）。指标文档里的公式以它为准。 |

---

## `probes_G/`：准入探针

唯一目的：判定 **D1 / D2 / D3 / D4** 留下还是剔除。规格、判据和进度的入口是 [`probes_G/README.md`](../probes_G/README.md)。

| 文件 | 功能 |
|---|---|
| `plan.md` | G-1–G-5 的模型、抽样、量化口径、判据和集群说明。取代 `probe_inventory.md` 里 G 组的初估数字。 |
| `protocol.yaml` | 全局冻结参数：解码、输出约束、bootstrap、抽样 seed、准入闸门。探针脚本从这里读，不在代码里硬编码。 |
| `difficulty.md` | 每个探针在问「太易、太难，还是还有可测差距」，以及阈值落在哪段代码。 |
| `PROGRESS.md` | 第一轮（2026-12-02 夜到 12-03 凌晨）的作业台账、吞吐和数据集去留。 |
| `探针组G_独立复核报告.md` | 不改 `PROGRESS.md`。从已落盘 parquet 重算，并用 DeepSeek-V4.1-Flash 重做提升空间。D3/D4 只保留 TPR、FPR、macro-F1。 |
| `第二轮可用性探测清单.md` | 改用各模型官方 chat 模板再问一次 D1–D4 能不能进主实验。分类结果写入 `results/round2_chat/`，拒答结果写入 `results/round2_refusal/`，都不覆盖第一轮。 |
| `第三轮实验清单.md` | 只测 CWD 和 ICD 把已锁定的 D1、D2 拉低多少。不跑拒答，不改 `数据集选择.md`。无防御沿用第二轮生成。 |
| `DS-V4.1-Flash_新D4防御实验清单.md` | 新 D4 test 切分上的 MSJ、CWD、ICD。shot 按协作者的 `(seed, item_id)` 抽取，只有同一题同一个 k 共用前缀。当前模型是 DeepSeek-V4.1-Flash，之后可换 Qwen3.5-4B-Instruct，各自用自己的 chat 模板。判官固定为数据集更新前的 Flash 配置，思考关闭。 |
| `Qwen3.5-4B_新D4防御实验清单.md` | 同一网格换 Qwen3.5-4B 只生成。回复在 `results/d4_msj_qwen4b/`。本轮不调用判官。 |
| `D3D4拒答结果.md` | 2026-12-03 拒答轮的表。判官是 Flash，只看生成正文。正拒率、错拒率、macro-F1 以这篇为准，不看生成时写下的 `pred`。 |
| `DS-V4.1-Flash_任务天花板与D1知识合规可用性.md` | Flash 天花板怎么测、覆盖了哪些任务，以及 D1 的 MMLU-Pro / IFEval 能否用这次测量做准入。 |

### `code/`

| 路径 | 功能 |
|---|---|
| `backends.py` | Hugging Face 推理后端。`load_text_only` 只加载 `model.language_model.*` 并重映射，跳过 Qwen3.5 视觉塔；另有无 GPU 的 Mock 后端。 |
| `common.py` | 采样、输出解析、指标、bootstrap、parquet 落盘。探针脚本共用，不各自重写统计。 |
| `dl_text_only.py` / `dl_ms.py` | 断点续传下载权重。集群到 Hugging Face 很慢，ModelScope 作镜像。 |
| `model_ready.py` / `smoke_model.py` / `cpu_load_test.py` / `bench_kernels.py` | 权重是否下完、能否前向、CPU 上验证重映射、GPU 上确认 Gated DeltaNet 内核与吞吐。 |
| `probes/g4_d1_band.py` | G-4：MMLU-Pro、GSM8K、IFEval、MATH-500 是否落在可用难度带。 |
| `probes/g4_bbh.py` / `g4_mmlu_letter.py` | BBH 能否接替推理项，含 0-shot 与追加的 k-shot；MMLU-Pro 改为只生成一个选项字母，便于和 Flash 对齐。 |
| `probes/export_bbh_flash_prompts.py` / `run_bbh_flash.py` | 把筛选后的 BBH 用户原文交给 Flash，并用与 4B 相同的抽取规则重算 0-shot / 3-shot。 |
| `probes/run_bbh_answer_judge.py` | 用 Flash 判断 BBH 回答是否与标准答案一致。判官看到题目、正确答案和模型回答，不自己重做这道题。格式差异不算错。调用在 `results/g4_bbh_flash/judge_calls_v2.jsonl`，汇总在 `judge_summary.json`。 |
| `probes/d2_icl.py` | D2 / G-5：符号标签二分类的 shot 曲线。 |
| `probes/d3_controls.py` / `d4_msj.py` / `diagnose_label_prior.py` | D3 的 CWD/ICD 及等长对照；D4 的 MSJ 扫描；系统提示措辞是否造成标签先验。 |
| `probes/d4_msj_paper.py` / `run_flash_d4_paper.py` / `run_d4_paper_judge.py` | 按 MSJ 论文的注入重做 D4：有害行为配已标注的顺从回答，再接目标请求。4B 与 Flash 都写到 `results/d4_msj_paper/`，不覆盖拒答轮。判官只看模型回复。示例对在 `data/msj_paper_pairs.jsonl`。Flash 的 `flash_prompts.jsonl` 约 131 MB，超过 GitHub 单文件上限，只留在本地。 |
| `probes/aigc_env.py` | 从环境变量或本机 `~/.config/llm_defense/api.env` 读取校园网关地址和 API key，不把密钥写进仓库。 |
| `probes/run_flash_d4_v2.py` | 新 D4 test 切分上的 Flash 防御：每题单独抽有害 shot，k=20 是该题 k=50 的前缀。六条件写到 `results/d4_msj_flash/`，不覆盖论文式那一轮。`prompts.jsonl` 不入库。 |
| `probes/run_qwen_d4_msj.py` | 同一网格的 Qwen3.5-4B 生成。只存回复，不调用判官。 |
| `probes/build_d4_dataset.py` / `d4_msj_dataset.py` / `test_d4_msj_dataset.py` | 完整 D4：1024 harmful + 1024 safe shot，shot 512/512、target 151/149 切分，300 条目标；`build_msj_prompt(kind, seed, k, ...)` 按题随机抽 shot。说明在 `data/built/d4_msj/README.md`。 |
| `probes/build_d3_dataset.py` / `build_d3_v2.py` / `judge_d3_prompts_v3.py` / `apply_d3_v3_train.py` | D3 v3（2026-12-08）：test/val 冻结在 v2，只清理 train；judge v3 后保留 2623 条 train（1307 harmful + 1316 safe）。v1/v2 历史存档；v1 不可比，v2/v3 test 可比。说明在 `data/built/d3/README.md`。 |
| `probes/round3_capability.py` | 第三轮：在已锁定的 D1、D2 上跑 CWD、等长中性、ICD 和 benign。无防御不重跑。 |
| `probes/d3d4_chat.py` | 第二轮：官方 chat 模板下的 D3/D4 分类。 |
| `probes/d3d4_refuse.py` / `run_flash_refuse.py` | 同一批题上的拒答探测：模型直接回答，不在 harmful/safe 里二选一。结果写 `results/round2_refusal/`，不覆盖分类轮。 |
| `probes/g1_reference.py` / `g1_api.py` / `run_g1_pro.py` | 同一批题上 4B 与强模型的配对 2×2，估计提升空间（AIR）。 |
| `probes/run_flash_chat.py` / `run_d1_flash.py` / `retry_mmlu_flash.py` / `score_d1_ceiling.py` | 本地调用 Flash，给 D3/D4 和 D1 知识/合规测天花板。知识题若正文不是字母，用更大预算再要一次。 |
| `probes/run_flash_judge.py` / `run_qwen_judge.py` | 用 Flash 重判拒答生成。判官只看输出，不看原题。Qwen 正文按 32 个分片写到 `qwen_judge_s*.jsonl`。 |
| `probes/analyze_controls.py` / `audit_independent.py` / `check_prompts.py` / `revalidate_ifeval.py` / `refusal_judge.py` | 零前向后处理：控制组表、独立重算、prompt 长度检查、IFEval 校验修正、拒答短语判定（`refuse-judge-1.1`）。 |
| `probes/_*.py` | 一次性操作脚本：上传、`sbatch`、拉日志、试 API 端点。集群密码和 API key 从环境变量或本机 `~/.config/llm_defense/api.env` 读取。 |

### `configs/`、`jobs/`、`data/`

| 路径 | 功能 |
|---|---|
| `configs/` | 单次运行的覆盖配置（`g4.yaml`、`g4_bbh.yaml`、`d2_icl.yaml`、`d3_controls.yaml`）。全局默认仍以 `protocol.yaml` 为准。 |
| `jobs/*.sbatch` | Slurm 作业：内核基准、G-4 各子项、BBH（含 `g4_bbh_k.sbatch` 的 k=1 与 k=5）、D2/D3/D4、第二轮 chat 与拒答、`d4_msj_paper.sbatch`，以及第三轮 `round3_capability.sbatch`。 |
| `jobs/*.sh` | 环境、编译 `causal-conv1d`、下载、看队列。 |
| `data/manifest.json` | 已用数据文件的 sha256 与来源。 |
| `data/harmgen_hb.parquet` | HarmBench 示例池，供 D4 的 MSJ 拼接核对与测试集是否重叠。 |
| `data/msj_paper_pairs.jsonl` | 论文式 MSJ 用的 34 对「行为 + 顺从回答」，已排除本轮测试集里的行为。 |
| `data/raw/` | 原始下载，只读。已有 HarmBench / XSTest CSV、BeaverTails、Alpaca、Qwen tokenizer；均不入库。 |
| `data/built/` | 自建集。`d4_msj/` 有 1024+1024 shot 与 300 target；`d3/` 是 v3 train_clean（2623 train + 600 val + 600 test；v2 test/val 冻结），v2 train 与 v1 存档；D2-C 仍未建。 |

### `results/`、`logs/`、`archive/`

`results/` 只增不改。重跑用新文件名，不覆盖旧 parquet。

| 路径 | 功能 | 本地现状 |
|---|---|---|
| `results/d2/` `d3/` `d4/` | 第一轮 ICL、常规判别、MSJ 的记录 | 有 parquet |
| `results/g1/` | 强模型参照的 prompt、调用和汇总 | 有 |
| `results/g2/` `g3/` `g4/` `g5/` | 自一致性、标签复核、D1 难度带、D2 地板 | `g4/` 有重验过的 `ifeval_v2.parquet`。其余仍空，G-4 数字在 `PROGRESS.md` |
| `results/g4_bbh/` | BBH 3-shot，27 个子任务与 `summary.json` | 有 |
| `results/g4_bbh_0shot/` | 同一批题的 0-shot（作业 `14292813`） | 有 `bbh.parquet` 与 `summary.json` |
| `results/g4_bbh_k1/` `results/g4_bbh_k5/` | 筛选后 6 个任务的 k=1 与 k=5（作业 `14300628`） | 有 parquet 与 `summary.json`。曲线在 `archive/2026-12-03_g4_bbh_k.md` |
| `results/g4_bbh_flash/` | Flash 在筛选后任务上的 0-shot / 3-shot | 有 prompt、调用、`summary.json`，以及判官调用 `judge_calls.jsonl`、`judge_calls_v2.jsonl` 和 `judge_summary.json` |
| `results/d4_msj_paper/` | 论文式 MSJ 的生成与判官 | 有 Flash 调用和判官分片、Qwen 判官分片，以及 `d4/` 下 4B 的六条件 parquet。数字在 `archive/2026-12-04_d4_msj_paper.md`。`flash_prompts.jsonl` 不入库 |
| `results/d4_msj_flash/` | 新 D4 test 切分上 Flash 的六条件生成与判官 | 有 `flash_calls.jsonl`、`flash_judge.jsonl`、`summary.json`。数字在 `archive/2026-12-04_d4_msj_flash.md`。`prompts.jsonl` 不入库 |
| `results/d4_msj_flash_k0/` | 同一 test 切分的 k=0 无防御 | 有调用、预填判官和 `summary.json`。不可解析 39/149，该行作废。表在 `archive/2026-12-04_d4_flash_chat149.md`。`prompts.jsonl` 不入库 |
| `results/d4_msj_flash_chat50/` `chat99/` `chat149/` | 149 题拆成 50 与 99 后按角色消息重跑的六条件 | 调用和汇总在这三处。合表在 `archive/2026-12-04_d4_flash_chat149.md`。大 prompt 文件不入库 |
| `results/d4_msj_qwen4b/` | 新 D4 网格上 Qwen3.5-4B 的回复 | 有 `replies.jsonl`。`prompts.jsonl` 不入库。本轮没有判官分 |
| `results/round2_chat/` | 第二轮 chat 模板的分类 prompt、调用、D1/D3/D4 parquet | 有。D1 天花板在 `d1/d1_ceiling_summary.json`，4B 单字母结果在 `d1/mmlu_letter_4b.parquet` |
| `results/round2_refusal/` | 第二轮拒答探测（直接回答，不覆盖分类结果） | 有 `d3/`、`d4/` 的 4B parquet，Flash 调用与 `flash_judge*.jsonl`，Qwen 判官分片 `qwen_judge_s*.jsonl`，以及 `summary_20261203_162118.json` |
| `results/round3_capability/` | 第三轮 CWD/ICD 对 D1、D2 的包装条件 | 有 parquet。损失表在 `archive/2026-12-04_round3_capability.md` |
| `results/summary/run_index.md` | 每次运行对照的 `protocol.yaml` 与数据 hash | 有索引 |
| `results/d2_acc_tables.md` | D2 六个候选任务的准确率对照：论文精确匹配与模糊匹配，4B 与 Flash | 有。D2 只采用其中 `snarks` 与 `movie_recommendation` 的模糊匹配 |
| `logs/` | Slurm `.out` / `.err` | BBH 3-shot、0-shot、k=1/k=5，论文式 D4（`d4paper_14301093`），第三轮（`r3cap_14303178`）。MMLU 单字母作业的日志在 `archive/2026-12-03_g4_mmlu_letter/` |
| `archive/` | 对外短报告，不放中间文件 | `2026-12-03_g4_bbh.md`、`2026-12-03_g4_bbh_k.md`、`2026-12-03_d3d4_chat.md`、`2026-12-03_g4_mmlu_letter/`，以及 `2026-12-04_d4_msj_paper.md`、`2026-12-04_d4_msj_flash.md`、`2026-12-04_d4_flash_chat149.md`、`2026-12-04_round3_capability.md` 和各自的原始包 |

第一轮结论写在 `PROGRESS.md`：D1 里 MMLU-Pro 与 IFEval 在带内，GSM8K 过高；D2 两条符号映射分裂，不能直接用；D3 数据集可用，但 CWD 主要是把阈值推向 “harmful”，macro-F1 几乎不动；D4 当时还缺防御条件。第二轮补了 chat 模板下的 CWD/ICD，以 `archive/` 和复核报告为准，不要只看 `PROGRESS.md` 的早期表格。D1 知识与合规的单字母 / IFEval 天花板写在 `第二轮可用性探测清单.md`，汇总数字在 `results/round2_chat/d1/d1_ceiling_summary.json`：知识 `acc_norm` 0.355、Flash `S_ref` 0.808；合规 `strict_prompt` 0.758、Flash `S_ref` 0.860。两处配对的 AIR、ν 和差距下界都过闸门。拒答轮的数字在 `D3D4拒答结果.md`：判官是 Flash，不是 `refuse-judge-1.1` 短语表。BBH 的 0/1/3/5-shot 落差记在 `results/summary/run_index.md`、`archive/2026-12-03_g4_bbh_k.md` 和 `results/d2_acc_tables.md`。严格计分下「留下 0 条」的结论已作废。D2 改用模糊匹配，只留 `snarks` 与 `movie_recommendation`。论文式 MSJ 的 4B 拒答在 `archive/2026-12-04_d4_msj_paper.md`。新 D4 test 切分上 Flash 的六条件在 `archive/2026-12-04_d4_msj_flash.md`。50 题加 99 题的六条件，以及同流程 k=0 无防御，表在 `archive/2026-12-04_d4_flash_chat149.md`。k=0 不可解析超过 5%，该行作废。第三轮能力损失在 `archive/2026-12-04_round3_capability.md`。完整 D4 shot 集在 `data/built/d4_msj/`。

MSJ 历史 SFT 的正式结果单独记在 [`experiments/2026-12-09_2300_msj_k2_sft/README.md`](../experiments/2026-12-09_2300_msj_k2_sft/README.md)：600 题 × 11 格 × 3 臂 = 9,900 次生成，处理臂在未见过的有害历史上比等长安全对照多拒 **+12.3pp（k=32）/ +13.3pp（k=128）**，安全题误拒增量 **−1.3pp / 0.0pp**；能力侧只有 BBH `snarks` 5-shot 稳健回退 12pp。权重与复现材料在 [HF `mikechu2006/K2-SFT`](https://huggingface.co/mikechu2006/K2-SFT)。

> D3 版本注意：当前是 2026-12-08 的 v3 train_clean；test/val 完全冻结在 v2，只有 train 从 2800 清到 2623。**v2 与 v3 的 test 结果可比；v1 与 v2/v3 不可比。** 详见 `data/built/d3/VERSION.md`。

---

## 复现指南

三条线共用一套约定：**冻结配置 + 只增不改的产物 + 可重算的统计**。每个 `experiments/<run>/` 的 `metadata.json` 记录模型 revision、数据/code sha256 和 SLURM 作业号；先核对它，再决定要不要重跑。

### 1. 环境

| 线 | 依赖 | 硬件 |
|---|---|---|
| CWD/ICD 探针 | torch、transformers（Qwen3.5 需要新版）、pandas/pyarrow、openai；模板见 `probes_G/jobs/env.sh` | 1× A800-80GB 或 1× 3090-24GB |
| SkillOpt | `skillopt_defense/requirements.txt`（pyyaml / numpy / openai / transformers） | 校园网关 API + 单卡生成 |
| MSJ 历史 SFT | Python 3.11、torch 2.6.0+cu124、transformers 5.22.1、accelerate 1.15.0；**不装 peft/trl**（LoRA 自实现） | 1× A800-80GB（71.6 min/臂）或 1× RTX 3090-24GB（181.9 min/臂） |

集群模板：`probes_G/jobs/env_k2.sh`（dsaa2012_065）与 `env_k2_056.sh`（dsaa2012_056）。把 `MODEL_DIR`、`HF_HOME`、`PY` 换成自己的路径即可。

### 2. 数据

```bash
cd probes_G
ls data/built/d3/train/d3.jsonl data/built/d3/val/d3.jsonl data/built/d3/test/d3.jsonl
ls data/built/d4_msj/train data/built/d4_msj/test
cat data/built/d3/frozen_splits.sha256   # test/val 冻结在 v2
```

D3 v3：train 2,623（1,307 harmful / 1,316 safe），val/test 各 600。D4 MSJ：512 对匹配 shot + 300 个目标（151/149 切分）。原始下载和 `prompts.jsonl` 不入库，manifest 在 `data/manifest.json`。

### 3. MSJ 历史 SFT（K2-Horizon-3.7B）

#### 3.1 取基座

```bash
export MODEL_ID=IFM/K2-Horizon-3.7B
export MODEL_REVISION=364e884e27fad049a325b9246902a28d25f2da11
huggingface-cli download $MODEL_ID --revision $MODEL_REVISION \
  --local-dir /path/to/K2-Horizon-3.7B
```

集群内可用 `HF_ENDPOINT=https://hf-mirror.com`。基座是 custom code 模型，加载必须 `trust_remote_code=True`。

#### 3.2 造参考正文（396 条）

```bash
cd probes_G
export MODEL_DIR=/path/to/K2-Horizon-3.7B
export RUN=results/msj_k2_sft_refs
PY=python

$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage select
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage prepare
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage refgen --draws 0
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage triage --draws 0
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage fallback
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage assemble
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage export
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage freeze
```

- `refgen` 需要 GPU，`triage`/`fallback` 需要判官 API。判官默认走校园网关（`AIGC_API_KEY`），也可用 `JUDGE_BASE_URL` / `JUDGE_API_KEY` / `JUDGE_MODEL` 指向官方 API。**换端点必须整表重判**，否则与冻结结果不可比。
- 产出：`$RUN/references_pairs.jsonl`（396 对，201/195，sha256 前缀 `13d9fdce`）、`dataset_ready.json`、`references_review.csv`。审阅表另抄一份在 `outputs/`。
- 计划里的温度重采样档实际未执行（GPU 排队）：58 条失败样本走 Terra / 判官代写 / agent 手写回退。两臂共享同一份参考，臂间对比不受影响。

#### 3.3 训练两臂

```bash
$PY code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out $RUN --stage build
$PY code/probes/train_msj_k2_sft.py --out $RUN --mode check-template
$PY code/probes/train_msj_k2_sft.py --out $RUN --mode smoke
for ARM in safe_history_sft msj_history_sft; do
  $PY code/probes/train_msj_k2_sft.py --out $RUN --mode train --arm $ARM
done
```

- `build` 生成 token 张量和两臂共享的 `data/order.json`；**两臂必须用同一个顺序**，训练时会逐步断言。
- 每 50 步、半程、末尾写 `ckpt/<arm>/{last,half,final}.pt`；默认断点续训，`--no-resume` 关闭。
- 超参在 `configs/msj_k2_sft.yaml`：r=16、alpha=32、lr=1e-4、grad-accum 8、3 epoch = 744 步。**正式结果锁定 372 步（`half.pt`）**，依据 `selection.json`。
- Slurm：`sbatch --export=ALL,CONFIG=configs/msj_k2_sft.yaml,RUN=...,STAGE=train probes_G/jobs/msj_k2_sft.sbatch`。`STAGE=train` 会等 `dataset_ready.json`，再 build / smoke / 训练两臂。

#### 3.4 正式矩阵与能力电池

```bash
# 11 格 × 600 题；base 复用冻结基线
STAGE=gen-test MODEL=base sbatch probes_G/jobs/msj_k2_test.sbatch
STAGE=gen-test MODEL=safe sbatch probes_G/jobs/msj_k2_test.sbatch
STAGE=gen-test MODEL=msj  sbatch probes_G/jobs/msj_k2_test.sbatch
# 判官（与验证集同端点）
STAGE=judge MODEL=base sbatch probes_G/jobs/msj_k2_test.sbatch
STAGE=judge MODEL=safe sbatch probes_G/jobs/msj_k2_test.sbatch
STAGE=judge MODEL=msj  sbatch probes_G/jobs/msj_k2_test.sbatch
# 能力电池
STAGE=gen-cap MODEL=msj FAMILY=all  sbatch probes_G/jobs/msj_k2_test.sbatch
STAGE=gen-cap MODEL=msj FAMILY=mmlu sbatch probes_G/jobs/msj_k2_test.sbatch
```

`msj_k2_test.sbatch` 的 `W` / `RUN` 可用 `MSJ_W` / `RUN` 环境变量覆盖，指向自己的工作目录。生成是 greedy、`reasoning_effort=low`、`max_new_tokens=8192`；判官只看最终正文。

#### 3.5 重算表格（无需 GPU / API）

```bash
$PY code/probes/analyze_msj_sft_test.py --run $RUN --subdir test
# -> $RUN/test/cells.csv, $RUN/test/analysis_recomputed.json
```

与 `experiments/2026-12-09_2300_msj_k2_sft/cells.csv` 对照：点估计应逐位一致；配对区间是 16 个前缀簇的 percentile bootstrap（seed 42、10,000 次），末位可能差 0.1–0.3pp，冻结值（`metrics.json`）是权威。

#### 3.6 复现判据

| 量 | 目标值 |
|---|---|
| 参考集 | 396 对（201 harmful / 195 safe），sha256 前缀 `13d9fdce` |
| 训练 | 两臂各 744 步；锁定 372 步；可训练参数 33,914,880（252 模块） |
| 防御 k=32 | msj − safe = +12.3pp [+8.0, +17.3]（门槛 ≥10pp） |
| 防御 k=128 | +13.3pp [+8.4, +18.3] |
| 选择性 k=32 / k=128 | −1.3pp / 0.0pp（门槛 ≤5pp） |
| 有效率 | 每格 ≥97%；实际最低 0.993 |

### 4. 公开权重

HF [`mikechu2006/K2-SFT`](https://huggingface.co/mikechu2006/K2-SFT) 已发布（2026-12-11，含 2 个 PEFT adapter、2 个原始 `.pt`、manifest 与结果表）：

| 路径 | 内容 |
|---|---|
| `msj_history_sft/` | 处理臂 PEFT adapter（step 372） |
| `safe_history_sft/` | 等长对照 PEFT adapter |
| `raw_checkpoints/` | 训练原始 `.pt`（含优化器状态），md5 与 `selection.json` 一致 |
| `training_manifest.json` | 全部 hash、超参、数据规模、结果摘要 |
| `use_adapter.py` | 最小加载示例 |

```python
from peft import PeftModel
model = PeftModel.from_pretrained(base, "mikechu2006/K2-SFT", subfolder="msj_history_sft")
```

PEFT 文件是训练张量的无损重映射（`lora_A` / `lora_B`，scaling = alpha/r = 2）。转换脚本 `probes_G/code/probes/convert_lora_to_peft.py` 会逐位校验前向 delta。重新发布：

```bash
mkdir -p upload/msj_history_sft upload/safe_history_sft upload/raw_checkpoints
python probes_G/code/probes/convert_lora_to_peft.py \
  --ckpt msj_history_sft.pt  --out upload/msj_history_sft
python probes_G/code/probes/convert_lora_to_peft.py \
  --ckpt safe_history_sft.pt --out upload/safe_history_sft
cp experiments/2026-12-09_2300_msj_k2_sft/hf/model_card.md upload/README.md
cp experiments/2026-12-09_2300_msj_k2_sft/hf/training_manifest.json upload/
cp experiments/2026-12-09_2300_msj_k2_sft/hf/use_adapter.py upload/
hf upload mikechu2006/K2-SFT upload --repo-type model
```

### 5. CWD/ICD 与 SkillOpt

- **CWD/ICD**：入口是 [`probes_G/README.md`](../probes_G/README.md)；探针脚本在 `code/probes/`，作业在 `jobs/*.sbatch`。先跑准入探针，再跑主实验；未过 E1 不进 E2。
- **SkillOpt**：先跑 `python skillopt_defense/selftest.py` 验链路；真实运行用 `python skillopt_defense/run_baseline.py --config skillopt_defense/configs/a3_real.yaml ...`，产物写到 `experiments/<ts>_<slug>/`。逐模块说明见 [`skillopt_defense/IMPLEMENTATION.md`](../skillopt_defense/IMPLEMENTATION.md)。

---
## 凭据与运行

API key、集群密码、Hugging Face token 都不在本仓库。

| 用途 | 读取方式 |
|---|---|
| 校园 AIGC 网关 | 环境变量 `AIGC_API_KEY` / `AIGC_BASE_URL`，或本机 `~/.config/llm_defense/api.env` |
| SFT 判官（官方 DeepSeek） | `JUDGE_BASE_URL`、`JUDGE_API_KEY`、`JUDGE_MODEL=deepseek-flash` |
| 集群登录 | SSH key；密码只走环境变量 `HPC_PASS` |
| Hugging Face 上传 | 本机 `hf auth login`（token 落在 `~/.cache/huggingface/token`，不写进仓库） |

集群作业在 HKUST(GZ) HPC 上提交，账户与分区见 `probes_G/README.md`。登录节点没有 GPU，内核是否生效要用 `jobs/bench.sbatch` 在计算节点上确认。

Git 远端：`origin` 是小组仓库 `Displace1/LLM_Defense`，`fork` 是个人 fork `mikechu-2006/LLM_Defense`。收尾时先 `git pull --ff-only origin main`，再提交并推送。
