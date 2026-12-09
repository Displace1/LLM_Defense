"""SkillOpt-Defense：§3.8 的实现（K2-Horizon-3.7B 副本）。

模块与伪代码段一一对应，不跨段合并：

    protocol.py      数据契约（§2.1 / §2.4）            开跑前一次性
    data.py          split 与 batch（L4 前置）
    attack.py        前缀构造与渲染（L0 / L0b / L3a / L6 的 A_n）
    template.py      模型模板层（messages↔prompt、回复→正文）★K2 迁移新增
    target.py        受试模型前向（L6）
    judge.py         判官（§2.2）
    score.py         macro F1 与区间（L2 / L13 / L18）
    schedule.py      L_t（L5a）
    context_card.py  κ（L7）
    grouping.py      四象限分组（L8-1–8-4）；全量侧可切（FN/FP）
    buffer.py        拒绝缓冲（L8b / L15）
    reflect.py       F1–F4（L9）
    merge.py         L1–L3（§4.2 第 1–27 行）；赢家可切（FN/FP）
    rank.py          L4（§4.2 第 28–31 行）
    checks.py        三道闸（L11 / §4.2 第 33–34 行）
    patch.py         apply_exact（L12）
    slow.py          保护区与修补（L16）
    report.py        记账、终评、落盘（L15a / L18 / L19）
    loop.py          主循环（L1–L19）
    records.py       数据结构与状态（无逻辑）
    config.py        冻结参数（§5），唯一数值来源

★ = 与 Qwen 版（`skillopt_defense/`）不同的文件。其余模块逐字相同，
   差异见 `experiments/2026-12-06_2156_skillopt_a3_k2/plan.md` 的迁移表。
"""
from .config import Config, W0_CWD, W0_SLOT
from .loop import run

__all__ = ["Config", "W0_CWD", "W0_SLOT", "run"]
