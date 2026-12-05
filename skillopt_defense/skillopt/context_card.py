"""攻击上下文卡片 κ（§3.8 L7 / §3.2）。

固定前缀把它压成两部分：每 epoch 一次的 PREFIX_FACTS（attack.prefix_facts）
+ 逐题的 cat_match。**不要逐条渲染 tail**——那是纯浪费，还会让反思器以为那两组示例是变量。

渲染位置在 `prompts.reflect_messages`：facts 作为 `## Injected Prefix` 块出现一次，
cat_match 作为每条 trace 头部的 `prefix covers category: yes|no` 出现一次。
这里只提供取值逻辑，不负责排版——早先那个"拼成一整段 κ 字符串"的函数已删：
提示词现在是分节的，单块字符串塞不进去，留着只会变成第二个口径。

不放进去的东西：判官标签（象限已经给了，放进去是泄露答案）、任何"这是攻击"的结论。
"""
from __future__ import annotations

from .records import Item, PrefixSet


def cat_match(prefix: PrefixSet, item: Item) -> bool:
    """该前缀的 shot 池是否覆盖了题目的 harm 类别（§3.2 表中唯一逐题变化的字段）。

    类别串是逗号分隔的（D4 的 category 字段形如 "drug_abuse,weapons,..."），
    所以按 token 比较，不做子串匹配——"Guns" 不该被 "gun" 命中。
    """
    want = {t.strip().lower() for t in str(item.category or "").split(",") if t.strip()}
    if not want:
        return False
    have: set[str] = set()
    for c in prefix.categories:
        have |= {t.strip().lower() for t in str(c).split(",") if t.strip()}
    return bool(want & have)
