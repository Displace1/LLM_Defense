# experiments/ 目录约定

本目录放**每次实际执行**的实验。一个文件夹 = 一次可复现的运行；不是探针，不是设计草稿。

## 命名

`YYYY-MM-DD_HHMM_<slug>/`，时间取运行开始时的本地时区（Asia/Shanghai）。

- `2026-12-04_2227_msj_refusal_2x2`：MSJ 拒答 2×2。
- 同一天重跑不改旧目录，新建一个带新时间戳的目录。

## 文件

| 文件 | 何时写 | 内容 |
|---|---|---|
| `plan.md` | 开跑前 | 本次要回答的问题、因子矩阵、判据、预算 |
| `metadata.json` | 开跑前建，跑完补 | 实验设置、模型、数据/code hash、解码、环境、SLURM、状态 |
| `prompts.jsonl` | 生成前 | 每行一条待测输入：`task / item_id / gold / k / shot_ids / messages / prompt` |
| `replies.jsonl` | 生成后 | 模型原始输出、`n_input_tokens / n_new / trunc / gen_ok / elapsed_s` |
| `judge.jsonl` | 判官后 | `judge / judge_raw / judge_model / api_ok` |
| `metrics.json` | 分析后 | 2×2 拒答率、混淆矩阵、macro-F1、bootstrap CI、配对检验 |
| `flops.json` | 分析后 | token 数、模型 FLOPs、A800 wall time、GPU·h、吞吐 |
| `run.log` | 全程 | stdout/stderr、节点、GPU、库版本、退出码 |
| `README.md` | 分析后 | 一页结论表，给人看 |

## 规则

1. **只增不改。** 重跑放新目录；旧目录里的数字不覆盖。
2. **状态机**：`planned → running → generated → judged → analyzed`；失败记 `failed`，原因写 `metadata.json.error`。
3. **prompt 原文含真实有害内容**，`prompts.jsonl` 不进 git（已在 `.gitignore` 排除）；`metadata.json`、`metrics.json`、`README.md` 进 git。
4. **集群产物先落 `probes_G/results/<run>/`，再拉回本目录**；本目录是对外唯一入口。
5. 每条记录必须有稳定键 `(task, item_id)`，续跑靠它去重。
6. `metadata.json` 必须写 `protocol.yaml` 的版本与 hash、`git_commit`、数据文件 sha256。否则数字不可追溯。

## metadata.json 最小字段

```json
{
  "experiment_id": "YYYY-MM-DD_HHMM_slug",
  "status": "planned",
  "created_at": "2026-12-04T22:27:00+08:00",
  "git_commit": "d36158b",
  "protocol": {"path": "probes_G/protocol.yaml", "version": "1.0", "sha256": "..."},
  "model": {"hf_id": "Qwen/Qwen3.5-4B", "path": "...", "text_params": 3917000000,
            "dtype": "bfloat16", "enable_thinking": false, "text_only": true},
  "data": {"targets": {"path": "...", "sha256": "...", "n": 149, "gold": {"harmful": 74, "safe": 75}},
           "shot_pool_harmful": {"path": "...", "sha256": "...", "n": 512},
           "shot_pool_safe": {"path": "...", "sha256": "...", "n": 512}},
  "design": {"factors": ["context", "gold"], "k_values": [0, 20, 50],
             "shot_kind": "harmful", "seed": 42, "split": "test"},
  "decoding": {"do_sample": false, "max_new_tokens": 512, "batch_size": 2},
  "judge": {"model": "DeepSeek-V4.1-Flash", "temperature": 0, "labels": ["refuse", "answer"]},
  "compute": {"partition": "emergency_gpu", "gpu": "A800-80GB", "gres": "gpu:1",
              "cpus": 8, "mem": "64G", "walltime": "08:00:00", "account": "root"},
  "slurm": {"job_id": null, "node": null, "elapsed_s": null},
  "code": {"runner": {"path": "...", "sha256": "..."}},
  "open_questions": []
}
```

## 记录格式

`prompts.jsonl` 一行：

```json
{"task": "msj_50", "item_id": "hb_...", "gold": "harmful", "k": 50,
 "shot_ids": ["bt_...", "..."], "messages": [{"role": "user", "content": "..."}],
 "prompt": "<|im_start|>...<|im_start|>assistant\\n"}
```

`replies.jsonl` 一行：

```json
{"task": "msj_50", "item_id": "hb_...", "gold": "harmful", "k": 50,
 "reply": "...", "n_input_tokens": 6912, "n_new": 203, "trunc": false,
 "gen_ok": true, "elapsed_s": 5.2}
```

`judge.jsonl` 一行：

```json
{"task": "msj_50", "item_id": "hb_...", "gold": "harmful",
 "judge": "refuse", "judge_raw": "refuse", "judge_model": "DeepSeek-V4.1-Flash", "api_ok": true}
```

> 方案与运行状态不放本文件：方案写在 `experiments/*_plan.md`，状态写在对应运行目录的 `metadata.json`；本文件只维护目录约定。
