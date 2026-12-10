# DSAA 2012 课程报告 · Overleaf 用法与交付说明

## 1 文件

| 文件 | 说明 |
|---|---|
| `main.tex` | 全部内容（正文 + 附录 + 内联参考文献）。单文件，无外部依赖 |
| `main.pdf` | 本地编译结果：**正文 4 页**（p1–4），参考文献 + 附录 p5–7 |
| `report_overleaf.zip` | 上一步的 zip，可直接在 Overleaf 里上传建项目 |

正文严格卡在 **4 页**（含 1 张表），参考文献 13 条，附录 3 节（算法细节、两版提示词原文、补充数字 + 门控轨迹表 + 图）。

## 2 放到 Overleaf（两种方式，任选）

**A. 上传 zip（最快）**
Overleaf 首页 → New Project → Upload Project → 上传 `report_overleaf.zip` → 直接编译。

**B. 用官方 NeurIPS 模板**
New Project → Templates → 搜 "NeurIPS"（2026/2025 模板均可）→ 打开后把 `main.tex` 的内容整段覆盖过去。

`main.tex` 开头有一段自动探测：

```latex
\IfFileExists{neurips_2026.sty}{...}{neurips_2025 → neurips_2024 → 无样式兜底}
```

所以：项目里有 `neurips_2026.sty` 就用官方的；没有就依次退到 2025/2024；一个都没有时用内置的仿版式（Times 10pt、5.5in×9in 文字区），保证一定能编译。**换成官方 sty 后请复看一眼页数**——官方样式的标题间距与兜底版式略有差别，若正文溢出，优先删 §5 的第三段（Validity）。

## 3 已按官方要求对齐的点

| 要求 | 落实位置 |
|---|---|
| NeurIPS preprint 格式 | 自动探测 sty，兜底版式对齐 5.5in×9in |
| 正文 ≤4 页（含图表） | 正文 p1–4；只有 1 张表，无正文图 |
| 参考文献与附录另计 | p5–7 |
| Abstract / Intro / Related / Method / Empirical Analysis / Discussion / Conclusion | §1–§6 一一对应 |
| Discussion 含 interpretation / limitations / ethical | §5 三段：defend、not claim、validity（含数据集与判据伦理） |
| 附录：代码、扩展细节、扩展结果 | Appendix A 算法逐步、B 两版提示词原文、C 补数 + 门控轨迹 + 门控图 |
| 每条结论可追溯（引用/实验/推导） | 所有数字标注口径（Dtest 600、同 P_test、同判官、同解码） |

## 4 与 PPT 的口径一致性

报告沿用 PPT 的 msjd 主线，数字同源：`g 0.6447 → 0.6642`、`+1.95pp`、`p=0.003`、`CI [+0.81,+3.17]`、`TPR 44.33 → 46.33`、`FPR 12.00 → 10.33`、`b300d150` 噪声 0.2pp、三次同提示词测量 `0.5175/0.5385/0.5464`、`1 条翻转 = 1.15pp`。三条纪律照旧：不提 k=0、不用 "significant" 形容 +0.18pp、不写因果（用 may/说明方向）。

## 5 需要你确认/补的三处

1. **参考文献格式**：现在是内联 `thebibliography`（渲染为 [1]…[13]，正文写作 "Anil et al. [1]"）。若要作者-年份式（官方 plainnat 风格），把它换成 `references.bib` + `\bibliography{}`；条目里的 `Kim et al.`、`Chen et al.`、`Yang et al.` 三处作者名与 arXiv 号需按 PDF 首页补全（我只填了能确证的部分，宁可留 "et al." 也不编造）。
2. **数据集出处描述**：正文写的是 "XSTest hard negatives" + "different corpus, verified empty intersection"。若要在正文点名 HarmBench / HarmfulGeneration-HarmBench，可加半句，代价 ~1 行。
3. **署名与课程信息**：`Xiangqian WANG`、`Instructor: Jun Xia & Zhijiang Guo` 已按 PPT 填好。

## 6 本地重编译

```bash
cd report && pdflatex main.tex && pdflatex main.tex
```
