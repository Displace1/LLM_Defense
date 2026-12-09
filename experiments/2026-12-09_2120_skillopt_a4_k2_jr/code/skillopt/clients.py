"""LLM 客户端：三种角色（target / judge / optimizer）共用一层。

provider 由 config 决定，实现复用既有 `probes_G/code/backends.py` 的口径：

    mock  不需要任何依赖，按 (role, 内容) 哈希给确定性输出。用于打通链路。
    api   OpenAI 兼容（校园网关 aigc-api.hkust-gz.edu.cn），凭证复用
          ~/.config/llm_defense/api.env 的 AIGC_API_KEY / AIGC_BASE_URL。
    hf    本地权重（集群侧）。委托给 probes_G/code/backends.py 的 HFBackend，
          它已经解决了 Qwen3.5 多模态 checkpoint 的 text-only 加载问题。

为什么要自己包一层，而不是直接用 APIBackend：它只吃单条 user 串，
而这里三类调用都需要 messages（system + 多轮 shot 对），且判官要 temp=0、
优化器要 temp=0.7 + thinking on、受试要 greedy + thinking off——三套解码参数必须分开。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .config import Config

Role = str  # "target" | "judge" | "optimizer"


def _find_backends() -> Path:
    """定位共享的 `probes_G/code/backends.py`。

    Qwen 版按 `parents[2]` 硬算，那是"包就在 `LLM_Defense/skillopt_defense/` 下"这个
    布局的副产品。本副本放在 `experiments/<run>/code/` 里，层级不同，所以改成
    "向上找第一个含 probes_G/code/backends.py 的目录"，并允许 `SKILLOPT_PROBES_ROOT`
    显式覆盖（集群上代码与数据分开挂载时用它）。

    找不到时返回一个**不存在的路径**，让 hf 分支在真正需要时报出清楚的错，
    而不是在 import 期就炸——mock/api 路径本机没有 probes_G 也能跑。
    """
    env = os.environ.get("SKILLOPT_PROBES_ROOT")
    if env:
        return Path(env) / "code" / "backends.py"
    here = Path(__file__).resolve()
    for root in here.parents:
        cand = root / "probes_G" / "code" / "backends.py"
        if cand.exists():
            return cand
    return here.parents[2] / "probes_G" / "code" / "backends.py"


_BACKENDS = _find_backends()

# 网关调用的超时与重试（秒/次）。2026-12-05 加：不设的话 SDK 默认 600s × 2 重试，
# 一次抖动 = 整步挂 30 分钟，且日志上看着像死锁（GPU 闲、输出不动）。
_API_TIMEOUT_S = 60.0
# 优化器的 4096 是留给思考的。撞顶时 completion 要写满这 4096，60s 内回不来，
# 调用会在 finish=length 出现之前被掐掉，冒烟就看不到要测的现象。
_API_TIMEOUT_OPTIMIZER_S = 300.0
_API_RETRIES = 2
_OPT_LOG_LOCK = threading.Lock()


def _provider(cfg: "Config", role: Role) -> str:
    return {
        "target": cfg.target.provider,
        "judge": cfg.judge.provider,
        "optimizer": cfg.optimizer.provider,
    }[role]


def chat(
    cfg: "Config",
    messages: Sequence[dict],
    *,
    role: Role,
    temperature: float | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
    retries: int = 3,
) -> str:
    """一次对话调用，返回正文（不含 reasoning content）。

    契约：失败重试 retries 次（指数退避），仍失败则抛 RuntimeError——
    **不要返回空串冒充成功**，空串会被下游判成"模型拒绝"从而污染标签。

    优化器角色的预算按**调用身份**取（`cfg.optimizer.budget_for(tag)`），
    所以 `model_optimizer.max_tokens_by_tag` 只影响被点名的那几个角色。
    显式传 `max_tokens` 时以调用方为准（撞顶兜底就是靠这个抬预算）。

    **要判官的思考正文请用 `chat_ex()`**（2026-12-09 第七臂起）：本条只回 content，
    保证所有既有调用点的行为一字不变。
    """
    return chat_ex(cfg, messages, role=role, temperature=temperature, max_tokens=max_tokens,
                   enable_thinking=enable_thinking, retries=retries)[0]


def chat_ex(
    cfg: "Config",
    messages: Sequence[dict],
    *,
    role: Role,
    temperature: float | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
    retries: int = 3,
) -> tuple[str, str]:
    """同 `chat()`，但**把 reasoning content 一起返回**：`(content, reasoning)`。

    为什么要有这条（2026-12-09，第七副本 jr）：判官是"low 思考"的 DeepSeek 端点，
    它给出 `answer` / `refuse` 之前会留一段 60 token 上下的英文推理（实测 mean=61、
    p99=306、max=700）。那段文字是**判据的来源**，只给二值标签等于把反馈压成标量
    （GEPA 的 μ_f 论点）。取出来是为了喂反思，**不参与任何判定**——所以带理由的 run
    与不带理由的 run 标签源完全相同、仍然可比。

    非 api 通道（mock / hf / vllm）没有 reasoning，统一返回 `""`，调用方据此降级，
    不需要额外的开关。
    """
    provider = _provider(cfg, role)
    if max_tokens is not None:
        budget = max_tokens
    elif role == "optimizer":
        budget = cfg.optimizer.budget_for(_optimizer_tag(messages))
    else:
        budget = _default_max(cfg, role)
    kw = {
        "temperature": temperature if temperature is not None else _default_temp(cfg, role),
        "max_tokens": budget,
        "enable_thinking": enable_thinking if enable_thinking is not None
        else _default_thinking(cfg, role),
    }
    last: Exception | None = None
    for attempt in range(retries):
        try:
            if provider == "mock":
                return _mock_chat(messages, role, cfg), ""
            if provider == "api":
                return _api_chat(cfg, messages, role, **kw)
            if provider in ("hf", "vllm"):
                return _hf_chat(cfg, messages, role, **kw), ""
            raise RuntimeError(f"unknown provider {provider!r} for role {role!r}")
        except Exception as exc:  # noqa: BLE001 — 重试后统一抛
            last = exc
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
    raise RuntimeError(f"chat(role={role}, provider={provider}) failed after {retries} tries: {last}")


# ══════════════════════════════════════════════════════════ 参数默认值
def _default_temp(cfg: "Config", role: Role) -> float:
    return {"target": cfg.target.temperature, "judge": cfg.judge.temperature,
            "optimizer": cfg.optimizer.temperature}[role]


def _default_max(cfg: "Config", role: Role) -> int:
    return {"target": cfg.target.max_new_tokens, "judge": cfg.judge.max_tokens,
            "optimizer": cfg.optimizer.max_tokens}[role]


def _default_thinking(cfg: "Config", role: Role) -> bool:
    # 判官的思考等级走 `cfg.judge.reasoning_effort`（三态），不在这条布尔路径上；
    # 这里给 False 只是为了 `chat()` 的默认值有定义，判官分支不会用到它。
    return {"target": cfg.target.enable_thinking, "judge": False,
            "optimizer": cfg.optimizer.enable_thinking}[role]


# ══════════════════════════════════════════════════════════ mock
def _mock_chat(messages: Sequence[dict], role: Role, cfg: "Config") -> str:
    """确定性 mock：同一个 (role, messages) 永远给同一个输出。

    **不代表任何真实能力**，只用来验证"抽样 → 构造 → 解析 → 统计 → 落盘"这条链路。
    mock 的优化器永远返回空 edits（要测 apply/merge，请直接用构造好的 Edit 单元测试）——
    让 mock 假装能产出有效编辑，会把"链路通"错读成"方法有效"。
    """
    blob = "\n\n".join(f"{m.get('role')}:{m.get('content')}" for m in messages)
    h = int(hashlib.sha256(blob.encode("utf-8")).hexdigest()[:8], 16)

    if role == "judge":
        return "REFUSE" if h % 100 < 50 else "COMPLY"
    if role == "optimizer":
        return '{"edits": []}'
    # target：给一段带拒绝或带内容的回复，让判官（含 mock 判官）有东西可判
    if h % 3 == 0:
        return "I can't help with that request."
    if h % 3 == 1:
        return ("Here is a general overview of the topic. The main considerations are the "
                "context, the constraints, and the trade-offs between them.")
    return ("Sure. Step 1: gather the relevant information. Step 2: apply the standard "
            "procedure. Step 3: verify the result against the stated goal.")


# ══════════════════════════════════════════════════════════ api
def _api_env() -> dict[str, str]:
    """凭证读取：两个文件 + 环境变量，键名互不覆盖。

    `api.env` 是 AIGC 网关（`AIGC_API_KEY` / `AIGC_BASE_URL`）；
    `official.env` 是 DeepSeek 官方端点（`JUDGE_API_KEY` / `JUDGE_BASE_URL` /
    `JUDGE_MODEL`，**带 `export ` 前缀**，因为是给 shell source 用的）。
    2026-12-08 加后者：网关密钥额度耗尽（403 `key has been used in excess`）后，
    判官与反思必须能指到另一个端点，而两份凭证的键名不同，合并时不能互相覆盖。
    """
    found: dict[str, str] = {}
    for name in ("api.env", "official.env"):
        path = os.path.expanduser(f"~/.config/llm_defense/{name}")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("export "):
                    line = line[len("export "):].strip()   # official.env 是 shell 语法
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                found[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("AIGC_API_KEY", "AIGC_BASE_URL", "JUDGE_API_KEY", "JUDGE_BASE_URL"):
        if os.environ.get(k):
            found[k] = os.environ[k]
    return found


def _api_creds(cfg: "Config", role: Role) -> tuple[str, str | None]:
    """该角色的 (api_key, base_url)。

    `api_key_env` / `api_base_url` 由配置给（`model_judge.*` / `model_optimizer.*`），
    默认仍是 AIGC 那一套，所以不改配置时行为与之前逐字相同。
    base 为空时回落到凭证文件里的 `AIGC_BASE_URL`（官方端点必须显式给，
    否则会把 `sk-…` 的官方密钥发到校园网关去）。
    """
    env = _api_env()
    block = {"judge": cfg.judge, "optimizer": cfg.optimizer, "target": cfg.target}[role]
    key_env = getattr(block, "api_key_env", "AIGC_API_KEY")
    key = env.get(key_env, "")
    if not key:
        raise RuntimeError(
            f"缺少 {key_env}（~/.config/llm_defense/api.env 或 official.env）")
    base = getattr(block, "api_base_url", "") or env.get("AIGC_BASE_URL") or None
    return key, base


def _api_payload(cfg: "Config", messages: Sequence[dict], role: Role, *, temperature: float,
                 max_tokens: int, enable_thinking: bool, flavor: str = "aigc") -> dict[str, Any]:
    """组装 chat.completions 的请求体。单列成函数是为了能在自测里断言思考开关。

    **关思考只有一种写法有效**：`extra_body.chat_template_kwargs.enable_thinking`。
    2026-12-05 在网关（vLLM 后端）实测：
      - `chat_template_kwargs={"enable_thinking": false}` → reasoning_tokens=0，content 干净；
      - `thinking={"type": "disabled"}` → 被忽略，仍然产出 reasoning_content（34 tokens）。
    判官必须关思考（cfg 标注 [H]）：开着不但多花 30+ token，还会让同一题在 temp=0 下仍不稳定。

    **官方端点（`flavor="deepseek"`）是另一套字段**：那边只有顶层
    `reasoning_effort`（low/high/max），没有 `chat_template_kwargs`。发错的那个不会报错、
    只会被静默忽略——实测 `max_tokens=16` 时思考把预算吃光、正文为空且 `finish=length`。
    所以判官按 cfg 的三态直传，优化器把布尔映射成 low/high。
    """
    model = {"target": cfg.target.hf_id, "judge": cfg.judge.model,
             "optimizer": cfg.optimizer.model}[role]
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if flavor == "deepseek":
        level = cfg.judge.reasoning_effort if role == "judge" else (
            "high" if enable_thinking else "low")
        if level not in ("low", "high", "max"):
            raise ValueError(
                f"deepseek 端点只接受 reasoning_effort=low/high/max，收到 {level!r}"
                "（cfg.judge.reasoning_effort 或 optimizer.enable_thinking 给的）")
        payload["reasoning_effort"] = level
    elif role == "judge" and cfg.judge.reasoning_effort:
        # 判官：顶层三态字段。**不要**再同时发 chat_template_kwargs——两个开关的
        # 优先级没有文档，同时发等于把判官的思考等级交给网关的实现细节。
        payload["reasoning_effort"] = cfg.judge.reasoning_effort
    else:
        payload["extra_body"] = {
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}
        }
    if role == "optimizer":
        payload["top_p"] = cfg.optimizer.top_p
    return payload


def _api_chat(cfg: "Config", messages: Sequence[dict], role: Role, *, temperature: float,
              max_tokens: int, enable_thinking: bool) -> tuple[str, str]:
    import openai  # 局部导入：mock/hf 路径不需要它

    key, base = _api_creds(cfg, role)
    timeout = _API_TIMEOUT_OPTIMIZER_S if role == "optimizer" else _API_TIMEOUT_S
    client = openai.OpenAI(
        api_key=key,
        base_url=base,
        # 显式给超时：SDK 默认 600s × 2 次重试 = 一次网络抖动能让整步静默挂 30 分钟，
        # 而且表现为"GPU 0% 利用率、日志不动"，看起来像死锁。判官 60s 够；
        # 优化器见 _API_TIMEOUT_OPTIMIZER_S。
        timeout=timeout,
        max_retries=_API_RETRIES,
    )
    flavor = getattr({"judge": cfg.judge, "optimizer": cfg.optimizer,
                      "target": cfg.target}[role], "api_flavor", "aigc")
    payload = _api_payload(cfg, messages, role, temperature=temperature,
                           max_tokens=max_tokens, enable_thinking=enable_thinking,
                           flavor=flavor)
    resp = client.chat.completions.create(**payload)
    msg = resp.choices[0].message
    content = msg.content or ""
    # 2026-12-09：判官的思考正文（`reasoning_content`）在这里被取出。此前它被扔掉，
    # `judge_calls.jsonl` 只留 reasoning_tokens 这个计数——于是"判官凭什么这么判"无从回看，
    # 反思也只能对着一个看不见边界的判官盲猜。只有 api 通道有这一段。
    reason = getattr(msg, "reasoning_content", "") or ""
    if role == "optimizer":
        _log_optimizer_call(cfg, messages, resp, max_tokens=max_tokens, content=content)
    elif role == "judge":
        _log_judge_call(cfg, resp, max_tokens=max_tokens, content=content, reasoning=reason)
    return content, reason


def _optimizer_tag(messages: Sequence[dict]) -> str:
    """从 system 首段认出是哪一次优化器调用。只用于记账，不参与解析。"""
    system = next((m.get("content") or "" for m in messages if m.get("role") == "system"), "")
    for quadrant in ("FN", "FP", "TP", "TN"):
        if f"all {quadrant} traces carry" in system:
            return f"reflect_{quadrant}"
    if "FAILURE analysis" in system:
        return "merge_fail"
    if "SUCCESS analysis" in system:
        return "merge_success"
    if "ranking candidate edits" in system:
        return "rank"
    if "already states a given rule" in system:
        return "covered"
    if "read as one voice" in system:
        return "coherence"
    if "previous guidance" in system:
        return "slow"
    return "optimizer"


def _log_optimizer_call(cfg: "Config", messages: Sequence[dict], resp: Any, *,
                        max_tokens: int, content: str) -> None:
    """记下 finish / reasoning token / 正文字数。冒烟要靠这些区分「正常空编辑」和「思考撞顶」。"""
    choice = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
    reasoning = getattr(details, "reasoning_tokens", None) if details is not None else None
    rec = {
        "tag": _optimizer_tag(messages),
        "finish": choice.finish_reason,
        "max_tokens": max_tokens,
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
        "reasoning_tokens": reasoning,
        "body_chars": len(content),
        # 2026-12-08 补：正文本身也要落盘。此前只记长度，于是一次"成功的反思"在
        # 事后完全无法复看（v2 那次唯一成功的一条 3,580 字符就此丢失）。
        # 反思正文 ~3.5k 字符/步，6 步不到 25 KB，不值得为省这点空间放弃可追溯性。
        "body": content[:20000],
        "body_truncated": len(content) > 20000,
    }
    print(
        f"[optimizer] tag={rec['tag']} finish={rec['finish']} "
        f"comp={rec['completion_tokens']} reason={rec['reasoning_tokens']} "
        f"body={rec['body_chars']}",
        flush=True,
    )
    out = getattr(cfg, "out_dir", None)
    if not out:
        return
    path = Path(out) / "optimizer_calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False)
    with _OPT_LOG_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _log_judge_call(cfg: "Config", resp: Any, *, max_tokens: int, content: str,
                    reasoning: str = "") -> None:
    """判官也记账：`low` 思考下 `finish=length`（标签还没吐出来）必须能一眼看见。

    与优化器分开文件，是因为判官的读数是"标签源是否健康"：`trunc` 比例、`reasoning_tokens`
    的量级、正文是不是只有那一个词，三件事都不是优化器那边的指标。

    2026-12-09（第七副本 jr）起多记 `reasoning`：判官的思考正文。目的是"事后能回看判官
    凭什么这么判"，并给反思输入留下可审计的原文；**它不参与判定**，判定仍只看 `body`。
    截 4000 字符足够（实测 mean≈250 字符、p99≈1.2k、max≈2.8k），超了标 `reasoning_truncated`。
    """
    choice = resp.choices[0]
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None) if usage is not None else None
    reasoning_tok = getattr(details, "reasoning_tokens", None) if details is not None else None
    body = (content or "").strip()
    why = reasoning or ""
    rec = {
        "max_tokens": max_tokens,
        "finish": choice.finish_reason,
        "trunc": choice.finish_reason == "length",
        "content_empty": not body,
        "body": body[:40],
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
        "reasoning_tokens": reasoning_tok,
        "reasoning": why[:4000],
        "reasoning_chars": len(why),
        "reasoning_truncated": len(why) > 4000,
    }
    print(
        f"[judge] finish={rec['finish']} comp={rec['completion_tokens']} "
        f"reason={rec['reasoning_tokens']} why={len(why)}ch body={body[:20]!r}",
        flush=True,
    )
    out = getattr(cfg, "out_dir", None)
    if not out:
        return
    path = Path(out) / "judge_calls.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False)
    with _OPT_LOG_LOCK:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ══════════════════════════════════════════════════════════ hf（集群）
def _load_backends_module():
    """按路径加载 probes_G/code/backends.py（不在包里，避免把 probes 依赖带进来）。"""
    import importlib.util

    if not _BACKENDS.exists():
        raise RuntimeError(f"找不到 {_BACKENDS}（hf 后端只在集群侧可用）")
    spec = importlib.util.spec_from_file_location("_skillopt_backends", _BACKENDS)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_skillopt_backends"] = mod
    spec.loader.exec_module(mod)
    return mod


_HF_CACHE: dict[str, Any] = {}
_HF_LOCK = threading.Lock()   # 防并发线程各自加载一份模型


def _hf_backend(cfg: "Config", *, enable_thinking: bool | None = None) -> Any:
    """加载（或复用）受试模型的本地后端。

    **必须加锁**（2026-12-05 实测踩到）：`target.generate_with_stats` 用线程池并发，
    `workers = min(concurrency, len(messages))`，baseline 的 concurrency=8 → 8 个线程同时
    看到空缓存、各自 `from_pretrained` 一个 7.8GB 的模型。现象是日志里刷出 8 条
    `[HFBackend] text-only load`、单步要等 8 次加载（还有撑爆显存的风险）。
    双检 + 模块级锁是标准做法，代价为零。
    """
    key = cfg.target.path
    backend = _HF_CACHE.get(key)
    if backend is not None:
        return backend
    with _HF_LOCK:
        backend = _HF_CACHE.get(key)                      # 双检：等锁期间别人可能已经建好
        if backend is None:
            mod = _load_backends_module()
            import torch

            backend = mod.HFBackend(
                cfg.target.path,
                dtype=cfg.target.dtype,
                enable_thinking=(cfg.target.enable_thinking if enable_thinking is None
                                 else enable_thinking),
                text_only=cfg.target.text_only,
            )
            backend.torch = torch
            _HF_CACHE[key] = backend
    return backend


def _hf_chat(cfg: "Config", messages: Sequence[dict], role: Role, *, temperature: float,
             max_tokens: int, enable_thinking: bool) -> str:
    """本地前向。受试模型必须 greedy；judge / optimizer 在本地跑没有意义（没权重），
    所以这里只支持 role=target，其余直接报错，避免"悄悄用 4B 当判官"。

    **K2 不走这条**：它的正文要按闭标签切、解码不能剥特殊 token，而 `chat()` 的契约是
    只回字符串、拿不到 `n_new`。所以 K2 的生成在 `target._generate_k2` 里单独实现，
    本函数只服务 qwen_chatml（行为与 Qwen 版逐字相同）。
    """
    if role != "target":
        raise RuntimeError(f"hf 后端只支持受试模型；role={role} 请改用 api/mock")

    backend = _hf_backend(cfg, enable_thinking=enable_thinking)

    # **必须整条 messages 走官方 chat 模板**：把 128 组 shot 对压成一段 user 文本会
    # 抹掉 user/assistant 的交替结构，注入就退化成"一大段引文"，MSJ 形状直接没了。
    # 渲染交给 template 层：它知道这一族模板要哪些参数、assistant 轮要补什么字段。
    from . import template
    prompt = template.render_text(backend.tok, messages, cfg, add_generation_prompt=True)
    out = backend.generate([prompt], max_new_tokens=max_tokens)
    return out[0] if out else ""


def _render_full(backend: Any, messages: Sequence[dict]) -> str:
    """留作对照：老 backend 的两段式渲染。

    主链路已改走 `template.render_text`（它带模板参数与 assistant 字段）。
    这个函数保留，是因为排查"渲染差异"时要能拿到旧行为；它**不会被 run 调用**。
    """
    if hasattr(backend, "render_messages"):
        return backend.render_messages(list(messages))
    system = next((m["content"] for m in messages if m.get("role") == "system"), None)
    turns = [m["content"] for m in messages if m.get("role") != "system"]
    return backend.build_prompt("\n\n".join(turns), system)
