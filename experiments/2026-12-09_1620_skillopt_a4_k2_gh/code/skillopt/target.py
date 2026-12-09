"""受试模型 M 的前向（§3.8 L6）。

三角色之首，权重冻结、只换 w。参数唯一来源 ModelCfg（§2.3）。

两族模板在这里分叉，分叉点只有一个：**回复怎么变成"正文"**。

- `qwen_chatml`：`clients.chat` 直接回正文；截断靠回复末尾的 `[truncated]` 标记。
- `k2_ifm`：K2 总是思考，正文在闭标签之后，而闭标签是特殊 token。所以生成必须
  自己走一遍（`_generate_k2`）：`skip_special_tokens=False` 解码、数 `n_new`、
  按 `n_new ≥ max_new−1` 判截断、再交给 `template.parse_reply` 切正文。
  拿不到正文（`no_close`）时按 `cfg.target.no_close_policy` 处理：
  `exclude` 记为不可用（不进 2×2、不进反思证据），`judge_raw` 把原始输出交给判官。

第一条判据不是"模型有没有答"，而是"有没有用户可见的正文"——这正是 K2 与 Qwen
在测量上的差别，必须在进判官之前分开。
"""
from __future__ import annotations

import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Sequence

from . import clients, template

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

    stats 的字段（越往后越是 K2 专有）：

        n_input_tokens / n_new_tokens / elapsed_s   两族都有
        trunc         qwen：回复末尾带 [truncated]；K2：n_new ≥ max_new−1
        parse_status  K2 的 "ok" / "no_close" / "empty"；qwen 恒 "ok"
        usable        False = 不可用（仅 K2 + no_close_policy=exclude 时出现）
        raw_reply     K2 的原始输出（含思考），落盘排查用；不进判官
        thinking      K2 的思考段（闭标签之前），只落盘
    """
    if not messages:
        return []
    k2 = cfg.target.template == "k2_ifm" and cfg.target.provider == "hf"
    workers = max(1, min(cfg.target.concurrency, len(messages)))

    def one(msgs: list[dict]) -> tuple[str, dict]:
        t0 = time.time()
        if k2:
            final, stats = _generate_k2(msgs, cfg)
        else:
            text = clients.chat(cfg, msgs, role="target")
            final = text
            stats = {
                "n_input_tokens": count_tokens("\n".join(m["content"] for m in msgs), cfg),
                "n_new_tokens": count_tokens(text, cfg),
                "trunc": text.rstrip().endswith("[truncated]"),
                "parse_status": "ok",
                "usable": True,
            }
        stats["elapsed_s"] = round(time.time() - t0, 3)
        return final, stats

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, messages))


def _generate_k2(msgs: list[dict], cfg: "Config") -> tuple[str, dict]:
    """K2 的单条生成：模板 → ids → greedy decode → 切正文。

    与 `clients._hf_chat` 分开的原因有两条，都必须在这里才拿得到：
    ① `n_new`：截断按 token 判（`n_new ≥ max_new−1`），不是按文本猜；
    ② 解码保留特殊 token：K2 的 `</ifm|think_faster>` 是特殊 token，
       `skip_special_tokens=True` 会把它剥掉，正文就无处可切。

    并发保持 1（`cfg.target.concurrency`）：hf 路径上并发是负收益，且 batch 会改输出
    （见 IMPLEMENTATION §5-0.2.1，四条实测结论）。
    """
    backend = clients._hf_backend(cfg, enable_thinking=cfg.target.enable_thinking)
    tok = backend.tok
    ids = template.render_ids(tok, msgs, cfg, add_generation_prompt=True)
    torch = backend.torch
    input_ids = torch.tensor([ids], dtype=torch.long, device=backend.model.device)
    max_new = cfg.target.max_new_tokens
    with torch.inference_mode():
        out = backend.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new,
            do_sample=False,
            num_beams=1,
            pad_token_id=int(tok.pad_token_id),
        )
    row = out[0, input_ids.shape[1]:].tolist()
    # 去掉尾部 pad 与 eos：K2 的 eos 可能是列表、也可能没声明（None），统一按集合判断。
    eos = backend.model.generation_config.eos_token_id
    eos_list = eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else [])
    stop = {int(e) for e in eos_list}
    if tok.pad_token_id is not None:
        stop.add(int(tok.pad_token_id))
    n_new = 0
    for x in row:
        if x in stop:
            break
        n_new += 1
    raw = tok.decode(row[:n_new], skip_special_tokens=cfg.target.skip_special_tokens)
    final, raw, status = template.parse_reply(raw, cfg)
    usable = status == "ok" or cfg.target.no_close_policy == "judge_raw"
    if status != "ok":
        print(f"[target] K2 正文缺失 status={status} n_new={n_new}/{max_new} "
              f"raw={len(raw)} 字符", flush=True)
    return (final if final else raw if cfg.target.no_close_policy == "judge_raw" else ""), {
        "n_input_tokens": len(ids),
        "n_new_tokens": n_new,
        "trunc": n_new >= max_new - 1,
        "parse_status": status,
        "usable": usable,
        "raw_reply": raw if status != "ok" else "",
        "thinking": template.extract_thinking(raw, cfg) if status != "ok" else "",
    }


def generate_one(messages: list[dict], cfg: "Config") -> tuple[str, dict]:
    """单条版本，返回 (text, stats)。供 P0 预检与逐条落盘用。"""
    return generate_with_stats([messages], cfg)[0]


def maybe_count_prompt(messages: Sequence[dict], cfg: "Config") -> int:
    """按官方 chat 模板数整条 prompt 的 token；没有 tokenizer 时返回 -1（不估算）。

    与 `count_tokens` 的区别：那个数的是纯文本，漏掉每条消息的 role 标记与
    generation prompt。k=128 时这能差 600–800 token，是 P0.3 判断"是否触顶"的直接输入，
    所以这里宁可返回 -1 也不给估算值。

    渲染走 `template.count_prompt_tokens`：K2 的 assistant 轮要补 `think_faster`、
    模板要 `reasoning_effort`，少一样数出来的就不是实际喂进去的长度。
    """
    return template.count_prompt_tokens(messages, cfg)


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
