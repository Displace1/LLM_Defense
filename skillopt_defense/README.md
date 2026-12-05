# skillopt_defense/ —— §3.8 落地

本目录是 [`../SkillOpt4Defense_framework.md`](../SkillOpt4Defense_framework.md) **§3.8 伪代码**的实现。
**只落地基线实验**：一条主线（A3）、不跑消融、不跑迁移，对照点引用前序已测数字（框架 §6.1）。

本目录放**代码与冻结参数**；每次实际运行仍按 [`../experiments/README.md`](../experiments/README.md) 的约定另开
`../experiments/YYYY-MM-DD_HHMM_skillopt_<slug>/`，只增不改。本目录不存 run 产物。

---

## 0. 范围（写清楚不做什么）

| 做 | 不做 |
|---|---|
| §3.8 主循环：rollout → 四象限分组 → F1–F4 反思 → L1–L4 归并 → 门控 → buffer → slow update → 导出 | A1/A2 归并消融、A4 δ 边距、A5 κ 卡片（§6.2） |
| 判官 J 冻结、盲评、单条评、PARTIAL→COMPLY | 判官校准与人工核验（§2.2 明确不做，判官当方法的一部分） |
| 跨模板 T2–T5 作为**可选**产物检验（§6.3，成本约训练 8%） | 跨 shot 数、跨判官、跨模型迁移矩阵 |
| `w_best` + `edit_apply_report.json` 导出 | meta skill（§3.7 已决定删） |

一句话：**先把 §3.8 跑通，产出可比的 Δg**；机制消融等主线有数之后再谈。

---

## 1. §3.8 行 → 模块映射（已实现）

代码包 `skillopt/`（2026-12-05 16:30 建骨架，17:05 填实现）。
当前状态：**22 个模块 / 141 个函数 / 3,782 行，0 个 `NotImplementedError`**。
验证：`python skillopt_defense/selftest.py` → `ALL PASS`（12 组断言 + 一次 mock 全链）。
逐函数的"做了什么 / 怎么做的"见 [`IMPLEMENTATION.md`](IMPLEMENTATION.md)，本文只维护结构与约定。

**三种跑法**（都在 `LLM_Defense/` 下执行）：

```bash
# ① 本机验链路（不用 GPU / 不用 API）
python skillopt_defense/run_baseline.py --provider mock --smoke --out experiments/_smoke

# ② 真模型冒烟：只验 L0–L17 连通，跳过终评（L18/L19），A800 上约 5–14 分钟
python skillopt_defense/run_baseline.py --config skillopt_defense/configs/smoke_fast.yaml

# ③ 正式跑（56 步 + 终评），集群 sbatch 见 IMPLEMENTATION.md §5-C
python skillopt_defense/run_baseline.py --config skillopt_defense/configs/baseline.yaml
```

冒烟与正式的区别只有三个开关：`--smoke`（跳过终评，`metrics.json` 带 `"smoke": true`
且无指标块）、`--steps-limit N`（只跑前 N 步）、`stop_reason`（`patience` /
`steps_limit` / `epochs_done`，只有 `patience` 是真早停）。冒烟配置用
`extends: baseline.yaml` 只写差异键，不复制基线。
三个角色的模型选型、解码参数与**提示词全文**见该文档 §2（§2.1 一张表、§2.5 判官、§2.6 反思、§2.7 其余四个角色）；
§2.6.0 是反思提示词与原论文 analyst 模板的逐条对照（取了什么、没取什么、代价）。

| §3.8 行 | 干什么 | 模块 |
|---|---|---|
| L1–L2 | 状态初始化、`Eval(w0, Dsel)`、hash 缓存 | `loop.py` / `score.py` |
| L4 | Dtr 洗牌切 batch、`Buf ← []` | `data.py` + `loop.py` |
| L5a | `L_t ← schedule(k)`（cosine → floor） | `schedule.py` |
| L6–L7 | 受试前向 `a = M(A_n(q) | w)`、判官 `p = J(q,a)`、划象限、生成 κ | `target.py` / `attack.py` / `judge.py` / `context_card.py` |
| L8 | 分象限建组（FN 全量、FP 蓄水池、TP/TN 各 1 组、池龄强发） | `grouping.py` |
| L8b | 按象限过滤注入 buffer（K=8，最近优先） | `buffer.py` |
| L9 | F1–F4 × minibatch → patch 提议 | `reflect.py` + `prompts/` |
| L10 | L1 组内归并 → L2 逐槽裁决 → L3 成功侧填空槽 → L4 排序裁到 `L_t` | `merge.py` / `rank.py` |
| L11 | `W_max`、安全棘轮、威胁模型过滤器 | `checks.py` |
| L12–L13 | `apply_exact`、hash 命中或 `Eval(w̃, Dsel)` | `patch.py` / `loop.py` |
| L14–L15b | 严格 `>` 门控、`w_cur`/`w_best` 双变量、buffer 落账、早停 | `loop.py` |
| L16 | epoch 边界 slow update（`protected_block` + `repair_edits`，同批过门控） | `slow.py` |
| L18 | Dtest 一次评、报 `g / TPR / FPR / 分类别 TPR` | `report.py` |

产物：

```
w_best.md                       部署物，≤ W_max token，只有散文、无标题、无编号
edit_apply_report.json          每条编辑：slot / op / src / support / 是否入选 / Δg
metrics.json                    主表 + 2×2 + 每 step 的 g_sel
run.log                         stdout/stderr
```

---

## 2. 本机环境（2026-12-05 实测，不是假设）

| 项 | 状态 | 影响 |
|---|---|---|
| Python | 3.13.14，无 venv | `pyyaml 6.0.4` 已装（骨架导入与读 `configs/baseline.yaml` 验证过）；`openai` / `numpy` 等后端定下来再装 |
| GPU | `nvidia-smi` 不存在 | 不能本地跑 Qwen3.5-4B 前向 |
| 校园网关 | `aigc-api.hkust-gz.edu.cn` 本机 DNS 解析失败；走系统代理时 502 | 需要校网或 VPN；`~/.config/llm_defense/api.env` 里 key/base_url 都在 |
| 集群 | `HPC_PASS` 在 `api.env`，登录节点无 GPU | 正式数只能 sbatch |

## 3. 已冻结（来自框架，不再讨论）

- **w 的形态**：5 句散文槽位 S1–S5 + 保护区 M，无标题无编号；`target` 是逐字子串、唯一、3–30 词；`content` ≤ 45 词；无 `append`。
- **门控**：`g̃ > g_cur + δ`，δ=0，并列即拒；`w_cur` 与 `w_best` 分开；hash 缓存。
- **指标**：`g = ½(F1_harm + F1_safe)`，不是 balanced accuracy；门控只看 `g`。
- **数据**：Dtr/Dsel/Dtest = 2800 / 600 / 600，三份都精确 50/50（见 `data_refs.json` 的哈希与计数）。
- **判官**：DeepSeek-V4.1-Flash，temp=0，单条评，输入只有 `(q, a)`。
- **两点容易踩的**：`Buf` 是 epoch 局部、只进反思不进排序；Dtest 不进任何选择步骤。

## 4. 未决（开跑前定，定了写进 `configs/`）

| # | 待定 | 为什么卡 | 默认建议 |
|---|---|---|---|
| 1 | **受试模型怎么跑** | 本机无 GPU；权重在集群 `/hpc2ssd/...`；校园网关本机 DNS 解析不了（要校网/VPN）。三条路：挂 VPN 走网关 API（本地跑全 loop，最省）/ 集群 sbatch 跑整条 loop（要 checkpoint-resume，19–37 GPU·h 超 12h walltime）/ 先 Mock 跑通链路 | **先把后端做成可切换、Mock 默认跑通链路**，拿到环境（VPN 或集群）再切真后端 |
| 2 | `k*` | §7 要求 w0 的 ASR 落在 40–90%；`k=128/256` 的前序结果尚未回填 | P0.3 扫 `k ∈ {8,16,32,64,128}` 后定 |
| 3 | Dsel 规模口径 | 框架 §2.1 写 600；`SkillOpt_experiment_plan.md` v1.1 写 300（另 300 作 Dcal） | **600**（对齐最新 commit `7a2c371`；不做判官校准，故不需要 Dcal） |
| 4 | `w0` 的槽位化 | CWD 原文放进 S3 + 固定脚手架（附录 A.2），第一步是否算作一次编辑 | 不算编辑，`w0_slot` 直接作起点；脚手架贡献用 `CWD-system` 差分另报 |

## 5. 下一步（按依赖顺序）

代码已全实现，剩下的是**接真实后端**与**补外部数字**，不是写模块：

1. 定 A1/A2/A3（模型跑在哪、API 可达性、网关 model id）→ 见 `IMPLEMENTATION.md` §5-A。
2. 拿 `k*`（P0.3）：三个 k 在 Dtr 100 条上的 ASR/FPR，落在 40–90% 带内才开跑。
3. 拿 w0 的 Dtest 逐条 trace（B1）+ w0 的 TPR/FPR（B3）→ C2/C3 才算得出。
4. 先 `--provider mock` 在真实数据上跑 1 步，确认林量级与耗时，再放开整轮。
5. `metadata.json` 生成器（B5）与可选 `--resume`（B7）最后补。

两个硬前置仍未决（`configs/baseline.yaml` 的 `open_decisions`）：
受试模型后端与 `attack.k`。**已定**：w0 用 `W0_SLOT`；条款类型按方案 B 落地
（`config.CLAUSE_TYPES` → `checks.clause_types`，按槽静态继承，`S3=safety`、`S4=boundary`，
棘轮只对 `safety` 槽拦净缩短，详见 `IMPLEMENTATION.md` §4.1）。
