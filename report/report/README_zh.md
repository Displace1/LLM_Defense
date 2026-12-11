# DSAA 2012 课程报告

| 文件 | 用途 |
|---|---|
| [main.pdf](main.pdf) | 编译版。正文第 1–4 页（含 Ethics 段），参考文献第 5 页，附录第 6–8 页。 |
| [main.tex](main.tex) | 报告源文件，包含正文、参考文献和附录。 |
| [neurips_2026.sty](neurips_2026.sty) | 官方 NeurIPS 2026 样式，使用 preprint 选项。 |
| [report_overleaf.zip](report_overleaf.zip) | Overleaf 上传包，包含源文件和样式文件。 |
| [OUTLINE.md](OUTLINE.md) | 报告提纲和实验结果来源。 |
| [REQUIREMENTS_EMAIL.md](REQUIREMENTS_EMAIL.md) | 课程方对正文页数和附录的说明。 |

正文以 SkillOpt 的五组实验为主，含一张结果表。SFT 在讨论中有一段说明，训练对照和能力结果见附录 D。门控推导见附录 A，警告文本见附录 B，扩展结果见附录 C。

在 Overleaf 选择 **New Project → Upload Project** 并上传 ZIP。也可以在当前目录用以下命令编译。

    latexmk -pdf main.tex

样式文件来自 NeurIPS 2026 征稿页提供的模板包。[官方模板下载入口](https://neurips.cc/Conferences/2026/CallForPapers)
