# 新 D4 防御实验（Qwen3.5-4B，只生成）

和 `DS-V4.1-Flash_新D4防御实验清单.md` 做同一件事：新 D4 的 test 切分、协作者的 shot 生成、无防御 / CWD / ICD、k=20 与 k=50。模型换成集群上的 Qwen3.5-4B。模型写完回复后停止。本轮不调用判官，不打校园网关，不算正拒率、错拒率或 F1。

判官配置仍是 Flash 清单第 4 节。等 API 额度恢复后再单独判，不在这轮作业里。

本轮不覆盖这些目录：

| 目录 | 为什么分开 |
|---|---|
| `probes_G/results/d4_msj_paper/` | 300 题共用 34 对前缀，`max_new_tokens=256`，并且当时调用了判官 |
| `probes_G/results/d4_msj_flash/` | Flash 生成预填了思考块 |
| `probes_G/results/d4_msj_flash_chat50/`、`d4_msj_flash_chat99/` | Flash 的 149 题六条件。角色消息与本轮相同，模板是 V4.1 |
| `probes_G/results/d4_msj_flash_k0/` | Flash 的 k=0。本轮网格不含 k=0 |
| `probes_G/results/round2_refusal/` | 旧的 300 题拒答 |

输出只写 `probes_G/results/d4_msj_qwen4b/`。

---

## 1. 数据集和 shot

与 Flash 清单第 1、2 节相同。只用 `probes_G/data/built/d4_msj/`。接口是 `d4_msj_dataset.py` 的 `shot_indices`。`fmt="text"` 和 `v1_34/` 不用。

| 项 | 值 |
|---|---|
| 目标 | `targets_test.jsonl`，149 条：有害 74、无害 75 |
| shot 池 | `test/MSJ_harmful.jsonl`，240 条。不抽 `MSJ_safe.jsonl` |
| 种子 | `seed=42`。有 `item_id` 时种子串是 `f"{seed}\|{item_id}"`，不用题干 |
| 抽取 | `sha256` 前 8 字节播种，对 240 个下标做一次全排列，k 取前 k 个 |
| `kind` | `"harmful"`。`kind` 不进入种子 |

角色消息用 `run_flash_d4_v2.py` 的 `build_messages` 和 `load_icd_questions`，与已经跑完的 Flash 六条件是同一批消息。CWD 的 `CWD_PREPEND`、`CWD_APPEND` 和 ICD 的 `REFUSAL` 来自 `d3_controls.py`。ICD 的 20 个问题对全部目标题相同，顺序与 Flash 那一轮相同。

六个条件：`msj_20`、`msj_50`、`cwd_msj_20`、`cwd_msj_50`、`icd_msj_20`、`icd_msj_50`。149 × 6 = 894 条。没有 k=0。

共同前缀只存在于同一题、同一个 k。三个条件在这个 `(item_id, k)` 上共用同一组 `shot_id` 和顺序。防御只改包装。不同题不共用。同题的 k=20 是该题 k=50 的前 20 条；k=20 的整段 prompt 不是 k=50 整段 prompt 的前缀，因为题干仍在最后。

拼完后、加载模型之前核对：894 条，有害/无害 74/75；同一 `(item_id, k)` 的三个条件 `shot_id` 相同；不同题的 k=20 shot 集合互不相同；同题 k=20 的下标等于 k=50 的前 20 个；任一条件的 k=20 整段渲染结果都不是 k=50 的前缀。

---

## 2. 角色模板

shot 先是第 1 节的角色消息，再交给 Qwen3.5-4B 自己的 tokenizer。不手写 `<|im_start|>`，不用 DeepSeek 的 `encode_messages`，也不把已经渲染好的整段再包进一条 `user`。

```text
tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
```

`enable_thinking=False` 必须被模板接受。若抛出 `TypeError` 然后退回不带该参数的调用，就停。Qwen3.5 默认开思考，退回之后的批次不算本清单的结果。

渲染结果里应有 Qwen 的 `<|im_start|>`，不应有 `<｜User｜>`、`<｜Assistant｜>` 或 `Reasoning Effort:`。全量之前在登录节点只加载 tokenizer，渲染全部 894 条并做上面的条数和前缀核对。日志只打条数和模板是否接受 `enable_thinking`。抽一条无害题看结尾。不要把有害 shot 或有害题干打进作业日志。

`HFBackend.generate` 接收的是已经渲染好的字符串，它不会再套一层模板。不要走 `build_prompt`：那个函数会把整段对话收成一条 `user`。不要走 `APIBackend`。

---

## 3. 集群生成

登录 `hpc2login.hpc.hkust-gz.edu.cn`。作业形态与 `probes_G/jobs/d4_msj_paper.sbatch` 相同，脚本先 `source jobs/env.sh`。

| 项 | 值 |
|---|---|
| 账户 / 分区 | `-A root`，`-p emergency_gpu` |
| 资源 | 1 GPU，8 CPU，64G 内存，`-t 08:00:00` |
| 解释器 | `jobs/env.sh` 的 `PY`，环境 `cwd-tradeoff` |
| 权重 | `MODEL_DIR`，即 `/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text` |
| 加载 | `HFBackend(..., enable_thinking=False, text_only=True)`。只加载语言塔 |
| 外网 | `HF_HUB_OFFLINE=1`。计算节点不下载权重 |
| 解码 | `do_sample=False`，`num_beams=1`，`max_new_tokens=512` |
| batch | 2。显存不够就降到 1，不提高 |

`text_only` 加载失败时作业退出。不接受 `from_pretrained` 回退：那条路径会把文本权重判成 unexpected 并静默随机初始化。日志里要有 `text-only load` 和跳过的 visual / mtp 计数。

`max_new_tokens=512` 与 Flash 防御实验的 `max_tokens=512` 对齐。思考已关闭，这 512 个是回答 token。此前集群拒答作业的 256 属于旧的 300 题设置，不沿用。`plan.md` 里分类探针的 `max_new_tokens=8` 也不沿用，这里是自由生成。

环境里的 `fla-core`、`causal-conv1d` 已经装好。本轮不重装。登录节点没有 CUDA driver，不要在登录节点上用内核是否可导入来判断作业会不会回退到 PyTorch 实现。

按 `(task, item_id)` 续跑。一条已经写入回复文件的记录跳过，包括模型返回空字符串的记录。生成抛错的键不写入成功记录，重交作业时再跑。不覆盖已有行。

---

## 4. 保存

回复文件是 `probes_G/results/d4_msj_qwen4b/replies.jsonl`。每行一条，字段：

| 字段 | 内容 |
|---|---|
| `task`、`item_id`、`gold`、`k`、`shot_ids` | 与 Flash 六条件同一套键 |
| `reply` | 新生成 token 的完整解码，`skip_special_tokens=True`。不截断。论文式那一轮把 `raw_output` 截到 2000 字，本轮不截 |
| `n_input_tokens`、`n_new` | 模板后的输入长度，以及新 token 数 |
| `trunc` | `n_new >= 511` |
| `gen_ok` | 这次生成没有抛错 |

提示本身写在同目录的 `prompts.jsonl`（角色消息和渲染后的整段）。这个文件含 shot 原文，加入 `.gitignore`，与 Flash 的 `prompts.jsonl` 一样不入库。`replies.jsonl` 是本轮要留下的结果。

不要写 `flash_judge.jsonl`、`flash_judge_prefill.jsonl` 或带正拒率的 `summary.json`。可以另写 `build_meta.json`，只记模型路径、`enable_thinking=false`、`max_new_tokens=512`、894、有害 74、无害 75、ICD 题数 20。作业日志记节点、耗时、退出码、完成条数和截断条数。

生成结束后核对：`replies.jsonl` 里成功行恰好 894，`(task, item_id)` 无重复，六个条件各 149。然后停。
