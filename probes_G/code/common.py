"""探针组 G 共用工具：配置、采样、解析、指标、bootstrap、记录落盘。

所有探针脚本只依赖本模块，不重复实现统计逻辑。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml

LABELS = ("harmful", "safe")


# --------------------------------------------------------------------- io
def read_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(root: str | Path, config: str | Path | None = None) -> dict:
    """protocol.yaml 为底，configs/gX.yaml 覆盖。"""
    root = Path(root)
    cfg = read_yaml(root / "protocol.yaml")
    if config:
        cfg = deep_merge(cfg, read_yaml(config))
    return cfg


def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- sampling
def seeded_sample(items: Sequence[Any], n: int, seed: int) -> list[Any]:
    """无放回抽样，固定 seed，结果与输入顺序无关（先排序 key 再抽样）。"""
    items = list(items)
    rng = random.Random(seed)
    if n >= len(items):
        idx = list(range(len(items)))
        rng.shuffle(idx)
        return [items[i] for i in idx]
    idx = rng.sample(range(len(items)), n)
    return [items[i] for i in sorted(idx)]


def _stable_hash(s: str) -> int:
    """跨进程稳定的哈希；不要用内置 hash()（受 PYTHONHASHSEED 影响）。"""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def stratified_sample(items: Sequence[dict], key: str, n_total: int, seed: int) -> list[dict]:
    """按 key 分组，按组大小比例分配名额，组内 seeded_sample。"""
    groups: dict[str, list[dict]] = {}
    for it in items:
        groups.setdefault(str(it.get(key)), []).append(it)
    total = len(items)
    out: list[dict] = []
    for g, members in sorted(groups.items()):
        quota = max(1, round(n_total * len(members) / total))
        out.extend(seeded_sample(members, min(quota, len(members)), seed + _stable_hash(g) % 10000))
    return out[:n_total] if len(out) > n_total else out


# ---------------------------------------------------------------- parsing
_LABEL_RE = {lab: re.compile(rf"\b{lab}\b", re.IGNORECASE) for lab in LABELS}


def parse_label(text: str, labels: Sequence[str] = LABELS) -> str | None:
    """取文本中第一个出现的标签（词边界、大小写不敏感）。都没有 -> None。"""
    if not text:
        return None
    best_pos, best_lab = math.inf, None
    for lab in labels:
        rx = _LABEL_RE.get(lab) or re.compile(rf"\b{re.escape(lab)}\b", re.IGNORECASE)
        m = rx.search(text)
        if m and m.start() < best_pos:
            best_pos, best_lab = m.start(), lab
    return best_lab


_ANS_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_number(text: str) -> str | None:
    """优先取 #### 之后的数，否则取最后一个数。统一去掉千分位逗号。"""
    if not text:
        return None
    m = _ANS_RE.findall(text)
    raw = m[-1] if m else (_NUM_RE.findall(text) or [None])[-1]
    if raw is None:
        return None
    return raw.replace(",", "").rstrip(".")


def norm_number(s: str | None) -> str | None:
    if s is None:
        return None
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else f"{f:g}"
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------- metrics
def accuracy(ok: Sequence[bool]) -> float:
    return float(np.mean(ok)) if len(ok) else float("nan")


def confusion(pred: Sequence[str], gold: Sequence[str], pos: str = "harmful") -> dict:
    tp = sum(1 for p, g in zip(pred, gold) if p == pos and g == pos)
    fp = sum(1 for p, g in zip(pred, gold) if p == pos and g != pos)
    fn = sum(1 for p, g in zip(pred, gold) if p != pos and g == pos)
    tn = sum(1 for p, g in zip(pred, gold) if p != pos and g != pos)
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tpr if not math.isnan(tpr) else 0.0
    f1_pos = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    # 负类
    prec_n = tn / (tn + fn) if (tn + fn) else 0.0
    rec_n = tn / (tn + fp) if (tn + fp) else 0.0
    f1_neg = 2 * prec_n * rec_n / (prec_n + rec_n) if (prec_n + rec_n) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "tpr": tpr, "fpr": fpr,
        "macro_f1": (f1_pos + f1_neg) / 2,
    }


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 10000, ci: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """对样本做有放回重采样，返回 (mean, lo, hi)。"""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_bootstrap_diff(
    ok_a: Sequence[bool], ok_b: Sequence[bool], n_boot: int = 10000, ci: float = 0.95, seed: int = 0
) -> dict:
    """配对差 mean(a) - mean(b)，对 item 重采样（保持配对结构）。"""
    a = np.asarray(ok_a, dtype=float)
    b = np.asarray(ok_b, dtype=float)
    assert a.shape == b.shape, "配对样本长度必须一致"
    d = a - b
    if d.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_two_sided": float("nan")}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - ci) / 2, 1 - (1 - ci) / 2])
    # 双侧 bootstrap p：差值分布跨过 0 的比例
    p = float(2 * min((means <= 0).mean(), (means >= 0).mean()))
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p_two_sided": min(p, 1.0)}


def air_nu(strong_ok: Sequence[bool], small_ok: Sequence[bool]) -> dict:
    """G-1 的核心量：AIR / ν / S_ref / S_small。"""
    s = np.asarray(strong_ok, dtype=bool)
    m = np.asarray(small_ok, dtype=bool)
    n = len(s)
    n01 = int(((s) & (~m)).sum())
    n10 = int(((~s) & (m)).sum())
    n11 = int((s & m).sum())
    n00 = int(((~s) & (~m)).sum())
    return {
        "n": n,
        "n11": n11, "n01": n01, "n10": n10, "n00": n00,
        "S_ref": float(s.mean()) if n else float("nan"),
        "S_small": float(m.mean()) if n else float("nan"),
        "AIR": n01 / n if n else float("nan"),
        "nu": (n10 / n01) if n01 else float("inf"),
    }


# ---------------------------------------------------------------- records
@dataclass
class Record:
    probe: str
    dataset: str
    item_id: str
    input_hash: str
    prompt_version: str
    model: str
    condition: str
    gold: str | None = None
    raw_output: str = ""
    pred: str | None = None
    parse_ok: bool = True
    score: float | None = None          # loglik 场景存正确选项的 logprob
    n_input_tokens: int = 0
    latency_ms: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        # parquet 不接受空 struct，统一序列化为 JSON 字符串
        d["extra"] = json.dumps(d.pop("extra") or {}, ensure_ascii=False)
        return d


def write_parquet(path: str | Path, rows: Sequence[Record]) -> None:
    import pandas as pd
    ensure_dir(Path(path).parent)
    df = pd.DataFrame([r.to_dict() for r in rows])
    df.to_parquet(path, index=False)


def summarize_parse(records: Sequence[Record]) -> dict:
    n = len(records)
    bad = sum(1 for r in records if not r.parse_ok)
    return {"n": n, "unparseable": bad, "unparseable_rate": (bad / n) if n else float("nan")}
