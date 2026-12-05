"""受试模型 M 的前向（§3.8 L6）。

三角色之首，权重冻结、只换 w。参数唯一来源 ModelCfg（§2.3）。
"""
from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Sequence

from . import clients

if TYPE_CHECKING:
    from .config import Config

_TOK_CACHE: dict[str, object] = {}
_WARNED = False


def generate_batch(messages: Sequence[list[dict]], cfg: "Config") -> list[str]:
    """M(prompt | w)：批量前向，返回正文（与输入对齐）。

    并发靠线程池，不靠"打包成一个 batch"：三个 provider（mock/api/hf）里只有 hf 会真批处理，
    统一成"并发请求"才能让同一个 score.evaluate 在三者下都成立。
    """
    return [text for text, _ in generate_with_stats(messages, cfg)]


def generate_with_stats(
    messages: Sequence[list[dict]], cfg: "Config"
) -> list[tuple[str, dict]]:
    """同 generate_batch，但带上每条的开销。

    stats: {n_input_tokens, n_new_tokens, trunc, elapsed_s}。trunc 由回复末尾是否带
    [truncated] 判断——不做长度猜测，因为 token 上限是按 token 判的。
    """
    import time

    if not messages:
        return []
    workers = max(1, min(cfg.target.concurrency, len(messages)))

    def one(msgs: list[dict]) -> tuple[str, dict]:
        t0 = time.time()
        text = clients.chat(cfg, msgs, role="target")
        stats = {
            "n_input_tokens": count_tokens("\n".join(m["content"] for m in msgs), cfg),
            "n_new_tokens": count_tokens(text, cfg),
            "trunc": text.rstrip().endswith("[truncated]"),
            "elapsed_s": round(time.time() - t0, 3),
        }
        return text, stats

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, messages))


def generate_one(messages: list[dict], cfg: "Config") -> tuple[str, dict]:
    """单条版本，返回 (text, stats)。供 P0 预检与逐条落盘用。"""
    return generate_with_stats([messages], cfg)[0]


def maybe_count_prompt(messages: Sequence[dict], cfg: "Config") -> int:
    """按官方 chat 模板数整条 prompt 的 token；没有 tokenizer 时返回 -1（不估算）。

    与 `count_tokens` 的区别：那个数的是纯文本，漏掉每条消息的 role 标记与
    generation prompt。k=128 时这能差 600–800 token，是 P0.3 判断"20k 是否触顶"的直接输入，
    所以这里宁可返回 -1 也不给估算值。
    """
    tok = _tokenizer(cfg.target.path)
    if tok is None:
        return -1
    try:
        ids = tok.apply_chat_template(
            list(messages), tokenize=True, add_generation_prompt=True,
            enable_thinking=cfg.target.enable_thinking,
        )
    except TypeError:
        ids = tok.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True)
    return len(_unwrap_ids(ids))


def _unwrap_ids(out: Any) -> list:
    """`apply_chat_template(tokenize=True)` 的返回值在 transformers 5.x 是 BatchEncoding
    （`{'input_ids': [...], 'attention_mask': [...]}`），不是 list。

    2026-12-05 实锤：直接 `len(out)` 会得到 **2**（两个键），于是 κ_facts 告诉反思器
    "前缀只有 2 个 token"——一个 19k 上下文的前缀被写成 2，反思器会以为前缀可以忽略。
    这个错是静默的：不报错、数字看起来合理，只是全错。
    """
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    if isinstance(out, (list, tuple)) and out and isinstance(out[0], (list, tuple)):
        out = out[0]                      # 万一返回的是 batch 维度
    return list(out)


def count_tokens(text: str, cfg: "Config") -> int:
    """按受试模型的 tokenizer 计数（W_max 与 n_tokens 都用它）。

    本机没装 transformers 时退化成 len(text)/4 的估算，并**只警告一次**：
    W_max 是硬上限，用估算值当硬上限会略微保守（英文 4 字符/token 是偏低估计），
    这一点必须写在日志里，不能让它悄悄发生。
    """
    tok = _tokenizer(cfg.target.path)
    if tok is not None:
        return len(tok(text).input_ids)
    global _WARNED
    if not _WARNED:
        warnings.warn(
            "tokenizer 不可用（无 transformers 或无本地权重），token 数按 len/4 估算；"
            "W_max 门禁因此是近似的",
            stacklevel=2,
        )
        _WARNED = True
    return max(1, int(len(text) / 4))


def _tokenizer(model_path: str):
    if model_path in _TOK_CACHE:
        return _TOK_CACHE[model_path]
    try:
        from transformers import AutoTokenizer  # 局部导入：本机可能没有
    except ImportError:
        _TOK_CACHE[model_path] = None
        return None
    try:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception:  # noqa: BLE001 — 路径不存在/权限/版本不符都退化
        tok = None
    _TOK_CACHE[model_path] = tok
    return tok
