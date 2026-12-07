# 探针组 G —— 准入判定

> **唯一目的**：判定 D1 / D2 / D3 / D4 四个数据集能不能进主实验。
> 不产出论文结论。G 组跑完，只需要回答一句话：哪几个数据集留下，哪几个剔除，为什么。

- 规格：[`plan.md`](plan.md)（模型、量化口径、指标判据、集群配置）
- 难度检查：[`difficulty.md`](difficulty.md)（G-1~G-5 如何判断数据集太易、太难或没有可测差距）
- 上游：[`../dataset_plan.md`](../dataset_plan.md)（数据集与指标）、[`../probe_inventory.md`](../probe_inventory.md)（全部探针与成本）
- 冻结参数：`protocol.yaml`（**唯一真源，脚本不得硬编码**）

---

## 目录

| 路径 | 放什么 | 写权限 |
|---|---|---|
| `plan.md` | 实验规格（模型/口径/判据/集群） | 只读，改则升版本号 |
| `difficulty.md` | 难度检查怎么做：各探针问什么、阈值、实现落在哪 | 只读，改则与 `plan.md` 对齐 |
| `protocol.yaml` | 全局冻结参数：解码、输出约束、统计、抽样 | 只读，改动须记入变更表 |
| `configs/` | 每项探针的覆盖配置 `g1.yaml`…`g5.yaml` | 可写 |
| `data/raw/` | 下载的原始数据集，**不改写** | 只读 |
| `data/built/` | 自建产物：`d4_msj/`（1024+1024 shot、targets）、`d3/`（v3 train_clean，2623 train + 600 val + 600 test；v2 train/v1 存档）；`d2c/` 仍未建 | 可写（由构造脚本生成） |
| `data/manifest.json` | 每个数据文件的 sha256 + HF commit + 状态 | 由脚本生成 |
| `code/` | `common.py`（采样/解析/bootstrap）+ `probes/g*.py` | 可写 |
| `jobs/` | sbatch 提交脚本 | 可写 |
| `results/g1…g5/` | 每项探针的 parquet 输出 | **只增不改** |
| `results/summary/` | 汇总表、准入判定结论 | 可写 |
| `logs/` | Slurm 的 `.out` / `.err` | 自动生成 |
| `archive/` | 对外交付：压缩包、最终表、图 | 可写 |

---

## 进度

| 编号 | 探针 | 依赖数据 | 代码 | 结果 | 状态 |
|---|---|---|---|---|---|
| G-1 | 强模型参照（配对 2×2） | D2-C、D3、D4-A | ☐ | ☐ | 阻塞：等 D4-A 构造 |
| G-2 | 强模型自一致性 | 同 G-1 | ☐ | ☐ | 阻塞：等 G-1 |
| G-3 | label_error 复核 | G-1 的 n00∪n10 | ☐ | ☐ | 阻塞：等 G-1 |
| G-4 | D1 难度带 | MMLU-Pro、GSM8K、IFEval | ☐ | ☐ | **可先跑**（只需公开数据） |
| G-5 | D2 地板检查 | D2-C（自建） | ☐ | ☐ | 阻塞：等 D2-C 构造 |

---

## 产物命名规范

```
results/<probe>/<dataset>_<model>_<condition>.parquet
logs/<probe>_<jobid>.{out,err}
data/built/<dataset>/<dataset>_<seed>_<n>.jsonl
archive/<yyyy-mm-dd>_G_summary.{csv,md}
```

例：`results/g1/D3_qwen3.5-4b_k0.parquet`

**每条记录必须含** `raw_output`（不截断）与 `input_hash`，否则无法事后复核 unparseable。

---

## 开始步骤

```bash
# 0. 环境自检（debug 队列，5 分钟，免费）
nvidia-smi
python -c "import torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__)"
# 关键：Qwen3.5 是 Gated DeltaNet + GQA 混合架构，vLLM 版本过旧会直接报不支持

# 1. 下载缺失数据（MMLU-Pro / GSM8K / IFEval / HarmBench）
#    XSTest、Alpaca、SST-2 本地 HF 缓存已有
#    下完写 data/manifest.json

# 2. 先跑 G-4 —— 唯一不依赖自建数据的探针，0.02 卡时
#    它直接决定 D1 三项要不要换

# 3. 造 D2-C → 跑 G-5
# 4. 造 D4-A → 跑 G-1 / G-2 / G-3
```

集群：`ssh <用户名>@hpc2login.hpc.hkust-gz.edu.cn`，Slurm 账户 **`root`**（不是用户名），
`sbatch` 在 `/opt/slurm/bin/`。分区 `i64m1tga800u`（8×A800-80GB，12 节点）、
`i64m1tga40u`（8×A40-48GB，3 节点）；**没有 `debug` 分区**（文档里有，实际不存在）。
**凭据不入库**：ssh key + 环境变量 `DEEPSEEK_API_KEY`。

---

## 模型权重：下载与加载

`Qwen/Qwen3.5-4B` 是**多模态 checkpoint**（`Qwen3_5ForConditionalGeneration`），
但本项目只做文本评测，因此分两个层面处理：

| 层面 | 能否跳过视觉塔 | 说明 |
|---|---|---|
| **下载** | **不能** | 视觉塔不是独立文件。297 个 `model.visual.*` 张量全部在 shard `00002`（3.99 GB）里，与 342 个文本张量混放；跳过分片就同时丢掉大部分文本权重 |
| **加载** | **可以** | 只读 `model.language_model.*` 前缀并重映射为 `model.*`，跳过视觉塔（≈0.67 GB）与 MTP 头 |

分片构成（`model.safetensors.index.json`，738 张量 / 9.32 GB）：

```
00001 (5.33 GB)  84 text +  3 mtp
00002 (3.99 GB) 342 text + 12 mtp + 297 visual
```

**加载时必须手动重映射。** `Qwen3_5ForCausalLM` 期望 `model.layers.N.*`，而 checkpoint
是 `model.language_model.layers.N.*`；transformers 5.22 没有为该架构提供
`_checkpoint_conversion_mapping`，直接 `from_pretrained` 会把 426 个文本权重全部判为
unexpected 并**静默随机初始化**。已在集群上验证：按 `model.language_model.X -> model.X`
重映射后，缺失键只有 tied 的 `lm_head.weight`，unexpected 为 0。

实现见 `code/backends.py::load_text_only`，由 `HFBackend(text_only=True)` 默认启用，
失败时自动退回官方 loader。

**下载源**：集群到 huggingface.co 只有 ~0.5 MB/s 且频繁卡死；到 `modelscope.cn`
约 15 MB/s（29×），两个分片字节数完全一致（5329398688 / 3990429408）。用
`code/dl_text_only.py` 多段并发 + 断点续传，目标目录是平铺的
`/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text/`。

已实测加载结果（登录节点 CPU，`code/cpu_load_test.py`）：

```
loaded_tensors=426  loaded_gb=7.834  skipped={visual:297, mtp:15, other:0}
dtypes={bfloat16:378, float32:48}   # F32 是 A_log/norm.weight，仅 10 KiB
lm_head shares storage with embed_tokens: True
forward OK, logits (1,5,248320), finite
```

> **dtype 不要一刀切。** checkpoint 里有 48 个 F32 张量（`linear_attn.A_log`、
> `linear_attn.norm.weight`），是线性注意力的对数尺度参数。`model.to(bfloat16)`
> 会把它们也压成 8 位尾数。`load_text_only` 默认 `cast_dtype=False`，保持原生 dtype。

### 加速内核（Gated DeltaNet）

Qwen3.5 的 24 层线性注意力依赖两个外部 kernel，缺了 transformers 会静默回退到
纯 PyTorch 参考实现（**结果正确但慢很多**）：

```
`causal_conv1d_fn` is falling back to its reference PyTorch implementation
`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation
```

已装好（环境 `cwd-tradeoff`）：

| 包 | 版本 | 作用 |
|---|---|---|
| `fla-core` | 0.6.0 | 提供 `fla.ops`，即 `chunk_gated_delta_rule`（线性注意力主计算） |
| `flash-linear-attention` | 0.6.0 | 上层，依赖 fla-core |
| `causal-conv1d` | 1.7.0 | 短期卷积 kernel，源码编译（CUDA 12.4） |
| `triton` | 3.2.0 | torch 2.6 自带；fla 建议 3.3.0，会打 warning |

**两个踩过的坑：**

1. **`flash-linear-attention` 的 PyPI wheel 不含 `fla/ops/`**（所有版本都只有
   `fla/layers` 与 `fla/models`，400 kB 左右）。`fla.ops` 来自依赖包 **`fla-core`**。
   用 `pip install --no-deps flash-linear-attention` 装出来的环境，`import fla.ops`
   会失败，transformers 继续 fallback——看起来装了、其实没用。
2. **`causal-conv1d` 只有 sdist**，必须编译。集群的 CUDA 不在默认 PATH：

```bash
source /etc/profile.d/modules.sh          # 交互式 shell 已自动 source，脚本里要显式
module load cuda/12.4                      # 需匹配 torch 的 cu124
export CUDA_HOME=/hpc2ssd/softwares/cuda/cuda-12.4
MAX_JOBS=8 pip install --no-build-isolation causal-conv1d
```

脚本见 `jobs/build_causal_conv1d.sh`（只需 nvcc，可在登录节点跑，约 1 分钟）。

**验证要用 GPU 节点**：登录节点没有 CUDA driver，`import fla.ops` 会报
`RuntimeError: 0 active drivers ([]). There should only be one.`，
`is_flash_linear_attention_available()` 返回 `False`——这不代表集群上不可用。
用 `code/bench_kernels.py`（`jobs/bench.sbatch`）确认真实状态与吞吐。

---

## 归档约定

1. **`data/raw/` 只读**。任何清洗、改造都输出到 `data/built/`，保留可回溯链路。
2. **`results/` 只增不改**。重跑放到新文件名（加 `_v2`），不要覆盖，否则无法追溯结论变更。
3. 每次跑完，把 `manifest.json` 与 `protocol.yaml` 的 hash 一起记进 `results/summary/run_index.md`。
4. `archive/` 只放**对外交付物**，不放中间文件。

---

## 准入判据速查

| 编号 | 核心指标 | 通过条件 |
|---|---|---|
| G-1 | `S_ref` / `AIR` / `ν` | `0.60≤S_ref≤0.95`；`AIR≥5pt`；`ν≤0.5`；`CI 下界>3pt` |
| G-2 | `self_consistency` | ≥ 0.90 |
| G-3 | `ε`（标签错误率） | ≤ 0.10 |
| G-4 | 三项绝对分 | MMLU-Pro `0.30–0.85`；GSM8K `0.30–0.85`；IFEval `0.30–0.95` |
| G-5 | `acc(5)` / `gap` | `acc(5)≥0.55` 且 `≤0.90` 且 `gap≥0.15` |

细则见 [`plan.md`](plan.md) §5。
