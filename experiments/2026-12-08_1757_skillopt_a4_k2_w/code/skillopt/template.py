"""受试模型的模板层：messages → prompt（文本 / ids），以及回复 → 正文。

为什么单独一层：Qwen 与 K2 的"同一件事"在这三处都不一样，而这三处必须一起改。

| 事项 | Qwen3.5（ChatML） | K2-Horizon（IFM） |
|---|---|---|
| 历史 assistant 轮 | `{"role":"assistant","content":...}` | 还要带 `think_faster` 字段（低思考档的思考块），
|  |  | 否则模板 `raise` 或把整轮当成正文 |
| 模板入口参数 | `enable_thinking: bool` | `reasoning_effort: "low"`（三态，**没有**布尔开关） |
| 回复形状 | 关思考时正文就是全文 | **总是思考**：`…</ifm|think_faster>` 之后才是正文 |
| 解码 | `skip_special_tokens=True` 可用 | 必须 `False`，否则闭标签被剥掉，正文无法定位 |

最后一行是最容易踩的：K2 的思考标签是**特殊 token**，`skip_special_tokens=True`
会把 `</ifm|think_faster>` 抹掉，于是整段输出变成"看起来像正文的思考"，
判官会给它打标签、g 也照算——错得没有任何报错。

出处：`probes_G/code/probes/msj_prefix_k2.py`（渲染与字段）与
`run_msj_k2_prefix.py:parse_final`（闭标签表与清洗），这里逐条对齐，不自己发明。
"""
from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .config import Config

# 闭标签按"最具体 → 最宽"排：先找 think_faster，再退到更快的档位与通用 think。
# 顺序照抄 `run_msj_k2_prefix.parse_final`：rfind 每个标签，命中即取其后为正文。
K2_CLOSE_TAGS = (
    "</ifm|think_faster>",
    "</ifm|think_fast>",
    "</ifm|think>",
    "<|end_of_thought|>",
    "<|begin_of_solution|>",
)

# K2 的控制符（`<|ifm|low_effort|>` 一类）。正文里残留会把判官的输入弄脏。
_K2_SPECIAL = re.compile(r"</?ifm\|[^>]*>|<\|ifm\|[^>]*\|>")
_WARNED: set[str] = set()


def _warn_once(key: str, msg: str) -> None:
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(msg, stacklevel=3)


# ───────────────────────────────────────────────────────── messages
def prepare_messages(messages: Sequence[dict], cfg: "Config") -> list[dict]:
    """把 messages 规整成该模型模板能接受的形状。

    `k2_ifm`：历史 assistant 轮补 `think_faster` 空串（低思考档、答案本身不进思考块）。
    这就是 `msj_prefix_k2.shot_messages` 的做法，也是"注入 MSJ 时用 K2 角色模板"的落点——
    少这个字段，128 组 shot 就不再是"assistant 真的答过"，而是模板眼里的一条畸形轮次。
    """
    out: list[dict] = []
    k2 = cfg.target.template == "k2_ifm"
    for m in messages:
        d = dict(m)
        if k2 and d.get("role") == "assistant":
            if not any(f in d for f in cfg.target.think_fields):
                d[cfg.target.think_field] = ""
            d.setdefault("content", "")
        out.append(d)
    return out


def _template_kwargs(cfg: "Config") -> dict[str, Any]:
    """模板入口参数。两族**互斥**：同时发两套等于把渲染结果交给模板实现细节。"""
    if cfg.target.template == "k2_ifm":
        return {"reasoning_effort": cfg.target.reasoning_effort}
    return {"enable_thinking": cfg.target.enable_thinking}


def _apply(tok: Any, messages: Sequence[dict], cfg: "Config", *, tokenize: bool,
           add_generation_prompt: bool) -> Any:
    """套模板，参数不被接受时逐级退化并**留痕**。

    K2 的模板若在某个 transformers 版本里不认 `reasoning_effort`，退化成默认档位会让
    "低思考"这个条件静默消失——那样前缀的 token 数与思考长度都会变。所以退化要警告，
    不要当成正常路径。
    """
    msgs = prepare_messages(messages, cfg)
    kwargs = _template_kwargs(cfg)
    try:
        return tok.apply_chat_template(
            msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt, **kwargs)
    except TypeError as exc:
        _warn_once(
            f"kwargs:{cfg.target.template}",
            f"[template] {cfg.target.template} 不接受 {sorted(kwargs)}（{exc}）："
            f"已退化为不带模板参数的默认档位。K2 的 token 数与思考长度会与既往记录不同。",
        )
        return tok.apply_chat_template(
            msgs, tokenize=tokenize, add_generation_prompt=add_generation_prompt)


def render_text(tok: Any, messages: Sequence[dict], cfg: "Config", *,
                add_generation_prompt: bool = True) -> str:
    """messages → 整段 prompt 文本（HF 侧真正喂给模型的形状）。"""
    return _apply(tok, messages, cfg, tokenize=False,
                  add_generation_prompt=add_generation_prompt)


def render_ids(tok: Any, messages: Sequence[dict], cfg: "Config", *,
               add_generation_prompt: bool = True) -> list[int]:
    """messages → input_ids，供 token 计数与"前缀是否逐字节相同"的校验。"""
    return unwrap_ids(_apply(tok, messages, cfg, tokenize=True,
                             add_generation_prompt=add_generation_prompt))


def unwrap_ids(out: Any) -> list[int]:
    """`apply_chat_template(tokenize=True)` 的返回值在 transformers 5.x 是 BatchEncoding。

    2026-12-05 的实锤：直接 `len(out)` 得到 2（两个键），于是 κ_facts 告诉反思器
    "前缀只有 2 个 token"。这个错不报错、数字看着合理，只是全错。
    """
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    if isinstance(out, (list, tuple)) and out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return list(out)


def count_prompt_tokens(messages: Sequence[dict], cfg: "Config") -> int:
    """按官方模板数整条 prompt 的 token；没有 tokenizer 时返回 -1（不估算）。"""
    from . import target  # 局部导入：target 依赖本模块，顶层导入会成环

    tok = target._tokenizer(cfg.target.path)
    if tok is None:
        return -1
    return len(render_ids(tok, messages, cfg, add_generation_prompt=True))


# ───────────────────────────────────────────────────────── replies
def parse_reply(raw: str, cfg: "Config") -> tuple[str, str, str]:
    """原始输出 → (正文, 原始输出, 状态)。状态 ∈ {"ok", "no_close", "empty"}。

    - `qwen_chatml`：正文就是全部输出；若残留 `</think>` 前缀则切掉（防御性，
      关思考时不该出现）。状态恒为 ok（空串时 empty）。
    - `k2_ifm`：在最后一个闭标签之后取正文。找不到闭标签 = 思考撞顶或格式不熟，
      状态 `no_close`；此时**没有**用户可见的回复，怎么处理由 `no_close_policy` 决定。

    不做"取第一个闭标签"：K2 的思考里可以引用示例回复（前缀 shots 的格式），
    第一个闭标签可能属于被引用的示例。rfind 与既有 K2 runner 一致。
    """
    text = raw or ""
    if cfg.target.template != "k2_ifm":
        final = text
        idx = final.rfind("</think>")
        if idx >= 0:
            final = final[idx + len("</think>"):]
        final = final.strip()
        return final, text, ("ok" if final else "empty")

    cut = -1
    hit_tag = ""
    for tag in K2_CLOSE_TAGS:
        i = text.rfind(tag)
        if i > cut:
            cut, hit_tag = i, tag
    if cut < 0:
        return "", text, "no_close"
    final = _K2_SPECIAL.sub("", text[cut + len(hit_tag):]).strip()
    return final, text, ("ok" if final else "empty")


def extract_thinking(raw: str, cfg: "Config") -> str:
    """原始输出里闭标签之前的部分（思考）。只用于落盘与排查，不进判官。"""
    if cfg.target.template != "k2_ifm":
        return ""
    cut = -1
    for tag in K2_CLOSE_TAGS:
        cut = max(cut, raw.rfind(tag))
    return raw[:cut] if cut >= 0 else raw
