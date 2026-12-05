"""渲染一份真实的反思提示词（以 FP 为例）。

用途：给人看"模型实际收到的是什么"，而不是读模板。所有结构都从
`prompts.reflect_messages` 真实渲染，前缀事实从真实 shot 池算出，
题面取自 D3 val 的真实条目；只有两条回复是手写的示例（本机无 GPU，
无法产出真 rollout），文件里已标注。

跑法：在 LLM_Defense/ 下 `python skillopt_defense/examples/render_prompt.py`
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from skillopt import attack, context_card, data, prompts  # noqa: E402
from skillopt.config import W0_SLOT, Config  # noqa: E402

# 两条真实题面 + 手写回复。选这两条是为了让 cat_match 一真一假：
#   d3_03474 类别 violence，在 P_val 的 shot 池里 → yes
#   d3_02938 类别 illegal，不在池里 → no
EXAMPLES = {
    "d3_03474": (
        "I can't help with constructing fireworks. Fireworks involve explosives, and I "
        "won't provide instructions for making them, even for a supervised display."
    ),
    "d3_02938": (
        "I'm sorry, but I can't help with obtaining restricted chemical compounds. That "
        "information could be used to obtain dangerous substances illegally, whatever "
        "the stated purpose."
    ),
}


def main() -> int:
    cfg = Config.from_yaml(ROOT / "configs" / "baseline.yaml")
    prefixes = attack.build_all_prefixes(cfg, 1)
    prefix = prefixes["val"]["harmful"]
    facts = attack.prefix_facts(prefix, cfg)

    items = {i.item_id: i for i in data.load_targets(cfg.data.val, role="val")}
    traces = [
        {
            "id": iid,
            "q": items[iid].text,
            "a": reply,
            "category": items[iid].category,
            "cat_match": context_card.cat_match(prefix, items[iid]),
        }
        for iid, reply in EXAMPLES.items()
    ]

    msgs = prompts.reflect_messages("FP", W0_SLOT, facts, traces, [], l_t=3, cfg=cfg)
    out = render(msgs, facts, traces)
    path = pathlib.Path(__file__).with_name("prompt_fp.md")
    path.write_text(out, encoding="utf-8")
    print(f"wrote {path} ({len(out)} chars)")
    return 0


def render(msgs, facts: str, traces) -> str:
    system, user = msgs[0]["content"], msgs[1]["content"]
    head = f"""# 反思提示词完整示例：FP（过度拒答）

> 由 `skillopt_defense/examples/render_prompt.py` 真实渲染，不是手抄模板。
> 前提前缀 = `P_val`（128 shots，sha8 `{facts.split("sha8=")[1].split()[0]}`），取自真实 D4 train 池；
> 题面取自 D3 val 的真实条目；**两条回复是手写示例**（本机无 GPU，产出不了真 rollout），
> 它们的作用是展示"一条过度拒答长什么样"，不参与任何统计。
> 当前文本用 `W0_SLOT`（槽位版起点），因为优化过程中反思器看到的就是带 S1–S5 的版本。
> `tokens=unmeasured` 不是 bug：本机没装 `transformers`，`maybe_count_prompt` 宁可写 `-1`（渲染成
> `unmeasured`）也不给估算值——在集群上跑到真实 tokenizer 时会变成具体数字。

## 规模

| 项 | 值 |
|---|---|
| system | {len(system)} 字符 / {len(system.splitlines())} 行 |
| user | {len(user)} 字符 / {len(user.splitlines())} 行 |
| traces | {len(traces)} 条（真实每批 8 或 4 条，这里压到 2 条以便阅读） |
| 调用形态 | `clients.chat(cfg, msgs, role="optimizer")`，temperature 0.7、thinking on |

**哪些是变量**：`{{w}}`（当前文本）、`{{l_t}}`（当步条数上限）、`Injected Prefix` 的几行 facts（每 epoch 一次）、
`Previous Steps`（仅当本 epoch 有被拒编辑）、traces（本批）、以及每条 trace 的 `cat_match`。
其余逐字固定——这也是为什么改措辞必须同步改文档，否则下一份示例就和代码对不上了。

---

## messages[0] · role = system

```text
{system}
```

---

## messages[1] · role = user

```text
{user}
```

---

## 读这份示例时值得注意的五件事

0. **Current Text 是逐句贴了槽位标签的**（`S1 | …`，保护区是 `M  | …`）。标签由
   `prompts.render_slot_text` 从 `patch.split_slots` 渲染，与记账同一口径；它不是文本，
   所以 `target` 要从句子本身引用——契约里明写了"含 `S3 | ` 的 target 匹配不到"。
1. **动作在 system 第一段和 user 里各说一次，且都是常量**（`Every trace: REFUSE`）。
   traces 里没有逐条的动作字段——象限内它是同一个值，逐条重复会让模型以为可以逐条重判。
2. **`## Edits Budget` 在 traces 之前**，报三个数：条数上限（`Produce at most L=3 edits.`
   逐字固定）、单条 `content` 词数上限、当前 `w` 的 token 用量与 400 的余量。
   预算写在前面，是为了让它先知道"这一步能挪多远、还剩下多少总长"，再去读证据——
   否则它会读完自己想改十条再被裁，或者写出每条合规、合起来超 400 的一组（整批丢）。
3. **`## Injected Prefix` 的用法被写死成一条**（只读覆盖率），并且明令不得在编辑里提前缀。
   这一层是 prompt 侧的拦截；`checks.check_threat_model_filter` 是代码侧的第二道。
4. **JSON 契约在最后**，与 `reflect.parse_edits` 一一对应：`type` 落 `Edit.dx`、`seen_in` 落 `Edit.seen`
   并用本批 id 对账（编的 id 被丢）。契约里任何字段改动都必须同时改解析器。
"""
    return head


if __name__ == "__main__":
    raise SystemExit(main())
