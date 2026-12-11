# 课程方关于报告页数限制的邮件（记录）

> 来源：Jun Xia 回复"Hao"关于 DL Report Page Limit 的询问。收到时间 2026-12-11 13:45（手机邮件截图两张）。
> 用途：作为报告格式的**最终口径**，优先于 `Project Guideline and Rubric` PDF 里"4 页正文"的字面表述。

## 1 邮件原文（逐字转录）

**Subject:** Inquiry about DL Report Page Limit

Dear Hao,

Thank you for your email and for reaching out to clarify the report requirements.

To address your questions directly:

1. **Page limit clarification**: Our intended requirement is "Main text (maximum 4 pages) + Appendices (no page limit)". The appendices are not included in the 4-page main text cap, aligning with NeurIPS official guidelines.

2. **Flexibility for detailed content**: We understand that your project involves complex model architectures, multiple training techniques, and a custom evaluation metric. If you need additional space to clearly describe these components, you may exceed the 4-page main text limit. However, please ensure that the core narrative remains concise and focused, as excessive length without clarity will not enhance evaluation.

Your project scope appears substantial, and we encourage you to prioritize explaining key innovations, methodological choices, and results in the main text. Use appendices for supplementary details (e.g., extended ablation studies, full mathematical derivations, or additional visualizations) to maintain readability.

If you have further questions, feel free to reach out. Good luck with your final submission!

Best,

Jun

## 2 三条可执行结论

| # | 口径 | 对写作的含义 |
|---|---|---|
| 1 | 正文 ≤4 页 + 附录**不限页数**，附录不计入 4 页 | 4 页是"目标值"不是"天花板"；附录可以放开写 |
| 2 | **允许超过** 4 页正文，前提是核心叙事简洁聚焦 | 超页本身不扣分，但"长而不清"会拉低评价；宁短勿散 |
| 3 | 正文优先讲 **key innovations / methodological choices / results**；延伸消融、完整推导、补充可视化放附录 | 方法学新意与主结果必须留在正文；细节下沉到附录，保证可读性 |

## 3 与官方 PDF 的关系

`Project Guideline and Rubric` §1 原文是"main text limited to four content pages, including figures and tables. Additional pages can only contain references and appendices"，并注明"reviewers are not required to read the appendices"。

邮件与 PDF **不冲突**，只是把两件事说清楚了：

- PDF 的"4 页"本来就是指正文，附录历来另计（我此前按 4 页硬卡是对的）；
- 邮件额外给了**弹性**：内容确实复杂时可以突破 4 页，代价是清晰度风险自担。

因此仍然建议：**正文严控 4 页**（这是最省事的合规信号），把省下的篇幅全部放进附录——附录既不计页数、又能在被追问时直接翻页。

## 4 待办

- [x] 核对初稿正文页数（当前 = 4 页，符合）
- [x] 核对"key innovations / methodological choices / results"是否都在正文
- [ ] 利用"附录不限页数"扩充延伸消融与复现细节（见 `README_zh.md` §7）
