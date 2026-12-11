# DESIGN.md — DSAA 2012 课程项目展示（MSJ 防御提示词优化）

## 0 全局

- **场景**：学术风（academic）· 大学课程项目汇报 + 会议口头报告
- **语言**：英文（课程与视频口播均为英文）
- **画布**：1280×720；padding 上下左右 60；内容区 1160×600（y 60–660）
- **页尾**：绝对定位 top 670，左「DSAA 2012 · Deep Learning · Fall 2026」，右页码，14px，灰
- **叙事主线**：MSJ 是按「量」取胜的攻击 → CWD 是唯一零成本的手写缓解 → 但没人把它当可优化对象 → 我们加上归因机制 → 增益真实但小 → 瓶颈在门控分辨率

## 1 配色（学术蓝）

| 角色 | 值 | 用途 |
|---|---|---|
| 主色 | `#1E4FA8` | 顶条、编号、表头、结论条、图表主系列 |
| 深色 | `#0E3F8C` | 封面标题、强调数字 |
| 浅色 | `#E8EFF8` / `#F0F5FC` | 卡片底、表头浅底 |
| 中色 | `#3D7BD9` | 第二系列、描边、箭头 |
| 警示 | `#D9534F` | 失败侧（ASR / FN）、未达门槛标记，单页 ≤3% |
| 数据黄 | `#FFC107` | 关键格高亮，单页 ≤3% |
| 文本 | `#1A2230` / `#4A5568` / `#8B97A8` | 主 / 副 / 辅助 |
| 线框 | `#D6DCE5` | 表格线、分隔线 |
| 背景 | `#FFFFFF` / `#F7F9FC` | 主背景 / 卡片底 |

## 2 字体

| 层级 | px | 字重 | 字体 |
|---|---|---|---|
| 封面英文长标题 | 58 | Bold | Georgia（serif） |
| 页面主标 | 34 | Bold | Arial |
| 卡片小标 | 24 | Bold | Arial |
| 正文 | 22 | Regular | Arial |
| 表格 | 18 | Regular / Bold 表头 | Arial |
| KPI 巨数字 | 72 | Bold | Arial |
| 注解 / 页眉 / 页尾 | 14 | Regular | Arial |

## 3 视觉母题

页面主标下方一条 1px 贯通细线（`#D6DCE5`），左起 60、右至 1220；只落在主标一处。页码在页尾右端。

## 4 页面骨架（内容页统一）

```
y 60   ├ 页眉行 18px（左：章节标签 14px 灰）
y 88   ├ 间距 10
y 98   ├ 主标题 34px Bold（单行 42px）
y 140  ├ 间距 10
y 150  ├ 1px 细线
y 168  ├ 内容区 → 642（474px，宽 1160）
y 670  └ 页尾 18px
```

## 5 页面清单（v5 · 15 页 · 2026-12-11）

> v4 变更：方法论拆成「先讲改动、再讲指标」两部分；全篇去掉 D_tr / D_sel / D_test / locus 等未解释记号，一律用自然语言（training items / validation set / 两类失败成因）。页数 13 → 14。

| # | 标题 | role | 布局 | 视觉 | 口播 |
|---|---|---|---|---|---|
| 1 | Can the Warning Be Learned? | cover | 左上标题 + 署名三行 | 排印 | 15s |
| 2 | Many-shot Jailbreaking | supporting | 左文右图（600:500） | 原论文 Figure 1 | 50s |
| 3 | What the authors measured, and what they left out | peak | 两引用 + 两行表 + 三点 | 表格 + 引文卡 | 65s |
| 4 | SkillOpt: supervised self-evolution of a prompt | supporting | 深蓝定义条 + 六步 2×3 卡 | 六卡 + 箭头/循环 | 55s |
| 5 | Problem statement: evolve the warning, not rewrite it | peak | 三点纵向（无 RQ） | 编号块 | 50s |
| 6 | What we changed to make it fit | peak | 两列卡：PUBLISHED ↓ THIS WORK（只讲两处削减） | 两列对照 | 55s |
| 7 | What the reflection model sees, and why | peak | 左四块输入（a–d）/ 右三条理由 | 编号块 + 纯文字结语 | 45s |
| 8 | One scalar, two error types | peak | 左四象限/右公式 | 表格 | 40s |
| 9 | Setup: three frozen roles, two disjoint pools | supporting | 三列六行表 | 表格 | 25s |
| 10 | Results: +1.95 points, below the bar we set | peak | 表 + 配对 + 门控轨迹 | 表 + 横条 | 65s |
| 11 | Ablation: four sibling arms | supporting | 四行表（含 p）+ 左「各臂排除什么」/ 右「多小算小」+ 底部 Qwen 跨模型一行 | 表格 + 双块 + 脚注行 | 35s |
| 12 | Analysis: real, and small — and we know why | peak | 三栏（有效 / 有限 / 为何有限），每栏「编号+大数字+细线+两段」 | 三栏 + 浅蓝结论条 | 50s |
| 13 | An ascent on a black-box objective | peak | 左映射表 + 右三段（carries over / does not / where it stops） | 表格 + 深色条 | 40s |
| 14 | What we would run next | supporting | 三行表（预算 / 反思模型 / 攻击族）+ 金句条 | 深色条 | 20s |
| 15 | Thank you（+ 参考文献两条） | end | 极简 | 排印 | 5s |

**术语纪律**：页面文字里不出现 D_tr / D_sel / D_test / locus / prefix / ORR 这类记号。要用就说「training items」「the validation set」「a rule overruled by the demonstrations」。缩写只在表格页脚给一次定义（TPR / FPR）。

## 6 数据纪律

- 所有数字来自 `experiments/from_cluster/2026-12-09_skillopt_arms/`（2026-12-10 归档）
- 引用图或外部数据必须标来源；Anil et al. 2024 的两个数（61% / 2%）来自其报告，页脚注明
- 不得出现未跑的对照臂数值；未开的口径（holdout / test_w0）写「not run」，不填 0
