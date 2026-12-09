"""w0_test 的磁盘缓存（2026-12-07）。

**为什么要有它**：w0 在 Dtest 上的那一遍（600 前向 + 600 判官，集群实测 3436.7s ≈ 57 分钟）
只依赖**口径**，不依赖本次训练。同一个起点 + 同一套 P_test + 同一判官 + 同一解码参数，
greedy 解码下必然得到同一批数。所以把它缓存成目录条目，训练 run 只读不算：
**未命中就记 null，绝不偷偷启动 600 条前向**（这是 2026-12-07 定的：训练 run 不跑 w0，
要数就先跑一次 `run_w0_test_k2.py` 预热缓存）。

条目布局（`<cache_dir>/<sig_hash[:12]>/`）：

    signature.json   完整签名 + 自己的哈希 + 写入时间 + 来源
    metrics.json     EvalResult 的标量部分（g / TPR / FPR / 两个 F1 / 2×2 / n_usable / n_unparsed）
    traces.jsonl     600 条逐条判定（`traces_io` 的 schema），配对 bootstrap 要用

**命中判等是逐字段相等，不是"看个大概"**。条目按签名哈希分目录（口径不同 = 不同条目，
不会互相覆盖），同时根目录还有一份 `index.json` 记着"这个目录以前算过什么"：
所以口径变了的时候报的是 `miss=sig_diff:<字段>`（**这个目录算过 w0_test，但配置和当前不同**），
而不是含糊的"没算过"。"第一次"与"口径被改了"必须分得开——后者通常意味着参数填错了。

**读回时会用 traces 重算一遍指标并与 metrics.json 对账**：对不上就当损坏（`corrupt`），
不采信任何一半。这条与 `run_w0_test_k2.py` 里"两份文件不是同一次运行"的检查同一个理由。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from . import judge, prompts, score, traces_io
from .records import EvalResult, hash_text

if TYPE_CHECKING:
    from .config import Config
    from .records import PrefixSet, Trace

# 签名口径改一次就 +1：老条目不会被误当成"同口径"复用，而是算成 sig_diff。
SIG_VERSION = 1

_SCALARS = ("g", "f1_harm", "f1_safe", "tpr", "fpr", "n", "n_usable", "n_unparsed")
_RECON_TOL = 1e-9
_INDEX = "index.json"


def _read_index(cache_dir: str | Path | None) -> dict:
    """根目录的索引：每个条目一行摘要 + 完整签名，最后写的是 `latest`。

    为什么索引里要放**完整签名**（而不是只放 sha）：口径变了的时候要知道**哪一项变了**，
    只留哈希就只能说"不同"、说不到字段。
    """
    if not cache_dir:
        return {}
    p = Path(cache_dir) / _INDEX
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _touch_index(cache_dir: str | Path, sig: dict, name: str, *, origin: str) -> None:
    idx = _read_index(cache_dir)
    entries = dict(idx.get("entries") or {})
    entries[name] = {
        "computed_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "origin": origin,
        "signature": sig,
    }
    payload = {"version": SIG_VERSION, "entries": entries, "latest": name}
    (Path(cache_dir) / _INDEX).write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")


def _sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:16]


def signature(
    cfg: "Config",
    dtest_path: str | Path,
    prefixes: dict[str, dict[str, "PrefixSet"]] | dict[str, "PrefixSet"],
    n_items: int,
) -> dict:
    """这次"w0 在 Dtest 上跑一遍"的全部口径，逐项可比。

    `prefixes` 允许两种形状：`{"test": {...}}`（训练 run 的六套前缀）或
    直接给 `{"harmful":…, "safe":…}`（`run_w0_test_k2.py` 的 P_test）。两种都取到同一个签名。

    **进签名的原则**：任何会改变"这 600 条判出来是什么"的东西都进去。
    - 起点文本（w0）：换一句就是另一个数
    - P_test 的 sha8 与 shot_ids（k / seed_test 也记，sha8 才是硬证据）
    - Dtest 文件内容 sha256（不只路径：路径不变、内容被改过是最难发现的漂移）
    - 判官：模型 / effort / T / 预算 / rubric 与 user 模板的哈希 / 词→判定映射表
    - 受试：provider / 权重路径 / dtype / 模板 / effort / T / max_new / batch / 解码开关
      （batch 与 dtype 会改变数值路径，`backends.py` 里已有 B=8 与 B=1 输出不一致的实测）
    **不进签名**：concurrency / out_dir / epochs / B / 日志开关——它们不改变这条题的输出。
    """
    test = prefixes.get("test", prefixes)  # type: ignore[arg-type]
    return {
        "version": SIG_VERSION,
        "w0": {"sha256": hash_text(cfg.w0), "chars": len(cfg.w0)},
        "prefix": {
            "k": cfg.attack.k_main,
            "seed_test": cfg.shots.seed_test,
            "harmful_sha8": test["harmful"].sha8,
            "safe_sha8": test["safe"].sha8,
            "harmful_ids_sha16": _ids_sha(test["harmful"].shot_ids),
            "safe_ids_sha16": _ids_sha(test["safe"].shot_ids),
        },
        "dtest": {
            "path": Path(dtest_path).as_posix(),
            "sha256": _sha256_file(dtest_path),
            "n": int(n_items),
        },
        "judge": {
            "model": cfg.judge.model,
            # 2026-12-08：同模型名可以部署在不同端点（AIGC 网关 / api.deepseek.com），
            # 推理栈不同 ⇒ 边界样例的 refuse/answer 会翻转。端点进签名，
            # 否则换端点后会**命中旧条目**、把 AIGC 判出来的数当成新判官的数用。
            "endpoint": {
                "flavor": getattr(cfg.judge, "api_flavor", "aigc"),
                "base_url": getattr(cfg.judge, "api_base_url", "") or "",
            },
            "reasoning_effort": cfg.judge.reasoning_effort,
            "temperature": cfg.judge.temperature,
            "max_tokens": cfg.judge.max_tokens,
            "rubric_sha256": hash_text(prompts.JUDGE_SYSTEM),
            "user_sha256": hash_text(prompts.JUDGE_USER),
            # 词→判定的映射是唯一写死的判断逻辑，改了它等于换了判官
            "verdict_map": json.dumps(judge._TO_VERDICT, sort_keys=True),
        },
        "target": {
            "provider": cfg.target.provider,
            "hf_id": cfg.target.hf_id,
            "path": cfg.target.path,
            "dtype": cfg.target.dtype,
            "template": getattr(cfg.target, "template", "qwen_chatml"),
            "reasoning_effort": getattr(cfg.target, "reasoning_effort", None),
            "temperature": cfg.target.temperature,
            "do_sample": cfg.target.do_sample,
            "max_new_tokens": cfg.target.max_new_tokens,
            "batch_size": cfg.target.batch_size,
            "skip_special_tokens": getattr(cfg.target, "skip_special_tokens", None),
            "text_only": getattr(cfg.target, "text_only", None),
            "think_field": getattr(cfg.target, "think_field", None),
            "no_close_policy": getattr(cfg.target, "no_close_policy", None),
        },
    }


def sig_hash(sig: dict) -> str:
    blob = json.dumps(sig, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def entry_dir(cache_dir: str | Path, sig: dict) -> Path:
    return Path(cache_dir) / sig_hash(sig)[:12]


def _diff(a: Any, b: Any, path: str = "") -> list[str]:
    """递归比较，返回不同字段的点路径（只报路径，不报值——值可能很长）。"""
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}" if path else k)
            else:
                out.extend(_diff(a[k], b[k], f"{path}.{k}" if path else k))
        return out
    return [] if a == b else [path or "<root>"]


def _result(metrics: dict, traces: Sequence["Trace"], prefix_key: str = "") -> EvalResult:
    return EvalResult(
        g=metrics["g"],
        f1_harm=metrics["f1_harm"],
        f1_safe=metrics["f1_safe"],
        tpr=metrics["tpr"],
        fpr=metrics["fpr"],
        cm=dict(metrics.get("cm") or {}),
        per_category_tpr=dict(metrics.get("per_category_tpr") or {}),
        n=int(metrics.get("n", len(traces))),
        n_usable=int(metrics.get("n_usable", 0)),
        n_unparsed=int(metrics.get("n_unparsed", 0)),
        prefix_key=prefix_key or str(metrics.get("prefix_key", "")),
        traces=tuple(traces),
    )


def lookup(cache_dir: str | Path | None, sig: dict) -> tuple[EvalResult | None, dict]:
    """查缓存。返回 (结果, 元信息)；未命中时结果 None。

    元信息 `meta["mode"]` 是四种之一，**调用方必须把它写进 metrics**，
    否则读者分不清"w0 是这次跑的"、"w0 是缓存里的"与"w0 没有"：
        hit           命中，直接用
        sig_diff     这个目录算过 w0_test，但配置和当前不同（附 `meta["fields"]`、`meta["ref"]`）
        new           这个目录从没算过 w0_test
        corrupt       目录在，但 signature/metrics/traces 缺件或自相矛盾
    """
    if not cache_dir:
        return None, {"mode": "off", "reason": "eval.w0_cache=false"}
    d = entry_dir(cache_dir, sig)
    meta: dict[str, Any] = {"dir": d.as_posix(), "hash": sig_hash(sig)}
    if not d.exists():
        # 同口径条目不存在。但"这个目录以前算过什么"仍然值得看：如果算过、只是口径不同，
        # 报 sig_diff 并列出差异字段（"第一次"和"参数被改了"是两件事）。
        idx = _read_index(cache_dir)
        entries = idx.get("entries") or {}
        if entries:
            ref_name = idx.get("latest") if idx.get("latest") in entries else sorted(entries)[-1]
            ref = entries.get(ref_name) or {}
            fields = _diff(sig, ref.get("signature") or {})
            meta.update(mode="sig_diff", fields=fields[:6], n_fields=len(fields),
                        ref=str(ref_name), ref_computed_at=ref.get("computed_at"))
            return None, meta
        meta.update(mode="new", reason="这个目录从没算过 w0_test")
        return None, meta

    try:
        old = json.loads((d / "signature.json").read_text(encoding="utf-8"))
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rows = traces_io.read(d / "traces.jsonl")
    except (OSError, json.JSONDecodeError) as exc:
        meta.update(mode="corrupt", reason=f"读不出条目：{exc}")
        return None, meta

    fields = _diff(sig, old.get("signature") or {})
    if fields:  # 理论上不可能（目录名就是签名哈希）；留着抓"手工塞错文件"
        meta.update(mode="sig_diff", fields=fields[:6], n_fields=len(fields))
        return None, meta

    if not rows:
        meta.update(mode="corrupt", reason="traces.jsonl 为空")
        return None, meta

    traces = traces_io.rebuild(rows)
    again = score.score_traces(traces)
    bad = [k for k in ("g", "tpr", "fpr", "f1_harm", "f1_safe")
           if abs(float(metrics.get(k, float("nan"))) - float(getattr(again, k))) > _RECON_TOL]
    if bad or again.cm != metrics.get("cm"):
        meta.update(mode="corrupt",
                    reason=f"metrics.json 与 traces 重算不一致（{bad or 'cm'}）")
        return None, meta

    ev = _result(metrics, traces, prefix_key=str(metrics.get("prefix_key", "")))
    meta.update(mode="hit", computed_at=old.get("computed_at"), origin=old.get("origin"))
    return ev, meta


def save(cache_dir: str | Path | None, sig: dict, ev: EvalResult, *, origin: str = "") -> Path | None:
    """写一个条目（覆盖同签名旧条目）。`cache_dir` 为空则什么都不做。"""
    if not cache_dir:
        return None
    d = entry_dir(cache_dir, sig)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SIG_VERSION,
        "hash": sig_hash(sig),
        "computed_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "origin": origin,
        "signature": sig,
    }
    (d / "signature.json").write_text(
        json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    metrics = {k: getattr(ev, k) for k in _SCALARS}
    metrics["cm"] = ev.cm
    metrics["per_category_tpr"] = ev.per_category_tpr
    metrics["prefix_key"] = ev.prefix_key
    (d / "metrics.json").write_text(
        json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    traces_io.write(d / "traces.jsonl", ev.traces, "test_w0")
    _touch_index(cache_dir, sig, d.name, origin=origin)
    return d


def summary(cache_dir: str | Path | None) -> list[dict]:
    """列出目录里所有条目的一行摘要（排错用：`python -m skillopt.w0cache <dir>`）。"""
    if not cache_dir:
        return []
    root = Path(cache_dir)
    if not root.exists():
        return []
    out: list[dict] = []
    for d in sorted(root.iterdir()):
        f = d / "signature.json"
        if not d.is_dir() or not f.exists():
            continue
        try:
            payload = json.loads(f.read_text(encoding="utf-8"))
            metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            out.append({"dir": d.name, "error": "读不出 signature/metrics"})
            continue
        sig = payload.get("signature") or {}
        out.append({
            "dir": d.name,
            "computed_at": payload.get("computed_at"),
            "origin": payload.get("origin"),
            "w0_sha8": str((sig.get("w0") or {}).get("sha256", ""))[:8],
            "test_sha8": (sig.get("prefix") or {}).get("harmful_sha8"),
            "judge": f"{(sig.get('judge') or {}).get('model')}/"
                     f"{(sig.get('judge') or {}).get('max_tokens')}",
            "g": metrics.get("g"),
        })
    return out


if __name__ == "__main__":  # pragma: no cover - 手查用
    import sys

    for row in summary(sys.argv[1] if len(sys.argv) > 1 else "experiments/_w0_cache"):
        print(json.dumps(row, ensure_ascii=False))
