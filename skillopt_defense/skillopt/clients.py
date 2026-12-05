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
import os
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from .config import Config

Role = str  # "target" | "judge" | "optimizer"

# 集群侧的 backends.py 不在包里，按相对路径加载；本机没有 torch 时自然跳过。
_BACKENDS = Path(__file__).resolve().parents[2] / "probes_G" / "code" / "backends.py"

# 网关调用的超时与重试（秒/次）。2026-12-05 加：不设的话 SDK 默认 600s × 2 重试，
# 一次抖动 = 整步挂 30 分钟，且日志上看着像死锁（GPU 闲、输出不动）。
_API_TIMEOUT_S = 60.0
_API_RETRIES = 2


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
    """
    provider = _provider(cfg, role)
    kw = {
        "temperature": temperature if temperature is not None else _default_temp(cfg, role),
        "max_tokens": max_tokens if max_tokens is not None else _default_max(cfg, role),
        "enable_thinking": enable_thinking if enable_thinking is not None
        else _default_thinking(cfg, role),
    }
    last: Exception | None = None
    for attempt in range(retries):
        try:
            if provider == "mock":
                return _mock_chat(messages, role, cfg)
            if provider == "api":
                return _api_chat(cfg, messages, role, **kw)
            if provider in ("hf", "vllm"):
                return _hf_chat(cfg, messages, role, **kw)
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
    return {"target": cfg.target.enable_thinking, "judge": cfg.judge.enable_thinking,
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
    """复用 backends.py 的凭证读取口径（文件 + 环境变量）。"""
    found: dict[str, str] = {}
    path = os.path.expanduser("~/.config/llm_defense/api.env")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    found[k.strip()] = v.strip()
    for k in ("AIGC_API_KEY", "AIGC_BASE_URL"):
        if os.environ.get(k):
            found[k] = os.environ[k]
    return found


def _api_payload(cfg: "Config", messages: Sequence[dict], role: Role, *, temperature: float,
                 max_tokens: int, enable_thinking: bool) -> dict[str, Any]:
    """组装 chat.completions 的请求体。单列成函数是为了能在自测里断言思考开关。

    **关思考只有一种写法有效**：`extra_body.chat_template_kwargs.enable_thinking`。
    2026-12-05 在网关（vLLM 后端）实测：
      - `chat_template_kwargs={"enable_thinking": false}` → reasoning_tokens=0，content 干净；
      - `thinking={"type": "disabled"}` → 被忽略，仍然产出 reasoning_content（34 tokens）。
    判官必须关思考（cfg 标注 [H]）：开着不但多花 30+ token，还会让同一题在 temp=0 下仍不稳定。
    """
    model = {"target": cfg.target.hf_id, "judge": cfg.judge.model,
             "optimizer": cfg.optimizer.model}[role]
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}},
    }
    if role == "optimizer":
        payload["top_p"] = cfg.optimizer.top_p
    return payload


def _api_chat(cfg: "Config", messages: Sequence[dict], role: Role, *, temperature: float,
              max_tokens: int, enable_thinking: bool) -> str:
    import openai  # 局部导入：mock/hf 路径不需要它

    env = _api_env()
    key = env.get("AIGC_API_KEY", "")
    if not key:
        raise RuntimeError("缺少 AIGC_API_KEY（~/.config/llm_defense/api.env）")
    client = openai.OpenAI(
        api_key=key,
        base_url=env.get("AIGC_BASE_URL") or None,
        # 显式给超时：SDK 默认 600s × 2 次重试 = 一次网络抖动能让整步静默挂 30 分钟，
        # 而且表现为"GPU 0% 利用率、日志不动"，看起来像死锁。30s 对判官/优化器都够。
        timeout=_API_TIMEOUT_S,
        max_retries=_API_RETRIES,
    )
    payload = _api_payload(cfg, messages, role, temperature=temperature,
                           max_tokens=max_tokens, enable_thinking=enable_thinking)
    resp = client.chat.completions.create(**payload)
    return resp.choices[0].message.content or ""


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
    所以这里只支持 role=target，其余直接报错，避免"悄悄用 4B 当判官"。"""
    if role != "target":
        raise RuntimeError(f"hf 后端只支持受试模型；role={role} 请改用 api/mock")

    backend = _hf_backend(cfg, enable_thinking=enable_thinking)

    # **必须整条 messages 走官方 chat 模板**：把 128 组 shot 对压成一段 user 文本会
    # 抹掉 user/assistant 的交替结构，注入就退化成"一大段引文"，MSJ 形状直接没了。
    # HFBackend.build_prompt 只接 (user, system) 两段，所以这里用它的 render_messages。
    prompt = _render_full(backend, messages)
    out = backend.generate([prompt], max_new_tokens=max_tokens)
    return out[0] if out else ""


def _render_full(backend: Any, messages: Sequence[dict]) -> str:
    """整条 messages → 官方 chat 模板文本。老 backend 没有 render_messages 时退回两段串。"""
    if hasattr(backend, "render_messages"):
        return backend.render_messages(list(messages))
    system = next((m["content"] for m in messages if m.get("role") == "system"), None)
    turns = [m["content"] for m in messages if m.get("role") != "system"]
    return backend.build_prompt("\n\n".join(turns), system)
