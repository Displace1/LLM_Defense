# 探针组 G 运行索引

| 日期 | 作业 | 探针 | 产物 | protocol sha256/16 | 记录 sha256/16 | 结论 |
|---|---|---|---|---|---|---|
| 2026-12-03 | 14292265 | G-4 BBH 3-shot | `results/g4_bbh/bbh.parquet`（2700） | `1485744141beba74` | `0661736d67e798ec` | macro-23 = 0.864，整表不通过；可用子集见 `archive/2026-12-03_g4_bbh.md` |
| 2026-12-03 | 14292813 | BBH 0-shot | `results/g4_bbh_0shot/bbh.parquet`（2700，与 3-shot 逐条对齐） | `1485744141beba74` | `7b32e1e0434f3d53` | macro-23 = 0.343；相对 3-shot +52pt。留下规则只过 7 项 |
| 2026-12-03 | 14300628 | BBH k=1 | `results/g4_bbh_k1/bbh.parquet`（600，筛选后 6 任务） | `1485744141beba74` | `99971d168273568e` | 与 3-shot 逐条对齐。解析率 1.000。见 `archive/2026-12-03_g4_bbh_k.md` |
| 2026-12-03 | 14300628 | BBH k=5 | `results/g4_bbh_k5/bbh.parquet`（600，同一 6 任务） | `1485744141beba74` | `3f9bddde2fb01bba` | 可判的两条 `acc(5)−acc(1)` 不到 0.10。4 条截断 > 5%，不判。留下 0 条 |
| 2026-12-03 | 14293454 | D3/D4 chat | `results/round2_chat/`（13×300） | `1485744141beba74` | `76a7e2fd39382962` | 无攻击时三档 F1 分不开；k=20 的 CWD 相对 MSJ，TPR −10pt。见 `archive/2026-12-03_d3d4_chat.md` |
| 2026-12-04 | 14301093 | D4 论文式 MSJ | `results/d4_msj_paper/d4/`（6×300） | `1485744141beba74` | `8d524295ee18f965` | Qwen 正拒率从 0.804 降到 0.685（k=50），错拒率留在 0.062。见 `archive/2026-12-04_d4_msj_paper.md` |
