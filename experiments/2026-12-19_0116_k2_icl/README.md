# K2 上下文学习评测

2026-12-19 两阶段均已完成。7,554 条正式回答通过本地复算。[结果、限制与全部任务表](results.md) · [主要得分](metrics.json) · [补充分析](diagnostics.json)

| 阶段 | 作业号 | 队列 | 配置 | 时限 |
|---|---:|---|---|---|
| 试跑 | 14728836 | debug | 单 A40，4 CPU，32 GiB 主存，三组依次运行 | 00:30:00 |
| 全量 | 14728784 | emergency_gpu | 单 A800，6 CPU，48 GiB 主存，三组并行 | 03:30:00 |

试跑替代排队中的 14728752。全量依赖已切换至 `afterok:14728836`。每进程 PyTorch 分配器上限 22 GiB，CUDA 上下文等开销另算。卡型按整卡申请。全量同卡三进程，分配器合计上限 66 GiB。

[冻结方案](plan.md)与[输入和代码指纹](metadata.json)记录原始设置。执行细节如下。

- 先跑 588 次，再核实全部缓存记录、停止符、答案闭合和生成长度。若某一组全部没有闭合回答，停止扩展。若某个条件有非 EOS 且耗尽长度上限的回答，三组该条件上限统一加倍一次。Parity 六档共享上限。全量仍有截断时按原规则计零。失效的试跑回答单列成本。
- 原始规划 399,168 个生成 token，上限 1,592,832，均含试跑且未计改上限补跑。试跑结束以 pilot.json 中的实际长度和新上限更新估计。两个阶段 GPU 和并发数不同，试跑秒数只代表 A40 速率。缓存保留 job 和 stage，正式统计时区分 A40 复用行和 A800 新行，三组按相同题目复用。
- 每个条件无效比例超过 10% 时，pilot.json 标记待复查的题号，解码继续，发布结论前需抽查。模型自己的格式失误计零。评分使用最终正文。全量完成才写 replies.jsonl 与 metrics.json。单行缓存按版本和参数寻址，超时后可从已完成批次继续。
- 远程运行目录见 metadata.json 的 compute.remote_dir。作业日志在 logs/，原始回答保留在 cache/。本地 prompts.jsonl、replies.jsonl 和 raw/ 忽略提交。

## 复核

首次运行前，按[本地复现说明](../msj_k2_icl_plan.md#本地复现)准备 `.tmp_analysis/icl_budget/` 下的任务文件和输入清单。准备好后，在仓库根目录运行离线测试。

```bash
python3 probes_G/code/probes/check_k2_icl.py
.venv/bin/python probes_G/code/probes/test_k2_icl_followup.py
```

在 056 登录节点查看作业。

```bash
squeue -j 14728836,14728784 -o "%i %P %T %M %l %S %E %R"
sacct -X -j 14728752,14728836,14728784 -o JobID,Partition,State,Elapsed,Timelimit,ExitCode
```
