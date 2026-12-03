"""G-1 v2：用外部强模型 API 做配对 2×2，判定"是否真有提升空间"。

要回答的问题
------------
「4B 拿不到满分，是因为还有能力提升空间，还是因为题目本身有噪声/歧义？」
唯一证据是配对比较：同一批题上，更强的模型是否做对了 4B 做错的那些。

判据（配对 2×2，N = 两模型都参与的题数）
                参照对      参照错
    4B 对       n11         n10
    4B 错       n01         n00

    AIR = n01 / N       可改进率：参照能救、4B 没救的比例
    ν  = n10 / n01      双向噪声比：4B 对而参照错的比例

准入：AIR ≥ 5pt 且 ν ≤ 0.5。

v2 相对 v1 的两处改动
--------------------
1. **参照换成真强模型**（默认 DeepSeek-V4-Pro，走 OpenAI 兼容 API），
   不再是同家族、只大 50% 的 Qwen2.5-7B。
2. **同时测 chat 模板这个变量**。v1 发现 D3/D2 的 prompt 一直是裸文本
   （`choice_logprobs` 直接 tokenize，没套 `apply_chat_template`），
   对 instruct 模型是分布外输入。本脚本对同一份内容跑两种包装：
     raw  —— 原样文本（与历史 D3 表口径一致）
     chat —— 同一份文本包成单条 user 消息再过模板
   两者的差就是"模板效应"，用于判断历史数字是否被压低。

配对逻辑
--------
每个任务跑两个口径（raw / chat），各自算一份 2×2。主口径是 chat
（两边都按各自部署格式输入），raw 只用于与历史数字对齐。

用法
----
  python code/probes/g1_api.py --mock                # 本地链路自测
  python code/probes/g1_api.py --ref-model DeepSeek-V4-Pro
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import d2_icl as D2  # noqa: E402
import d3_controls as D3  # noqa: E402
from backends import HFBackend, MockBackend  # noqa: E402
from common import (  # noqa: E402
    Record, ensure_dir, load_config, parse_label, seeded_sample, sha256_text, write_parquet,
)

ENV_FILE = os.path.expanduser("~/.config/llm_defense/api.env")


# ------------------------------------------------------------------ API
def load_api_env(path: str = ENV_FILE) -> tuple[str, str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"missing {path}")
    env: dict[str, str] = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k] = v
    return env["AIGC_BASE_URL"].rstrip("/"), env["AIGC_API_KEY"]


class APIBackend:
    """OpenAI 兼容的最小客户端：单条 user 消息 + 重试 + 线程池并发。"""

    def __init__(self, model: str, base_url: str, api_key: str,
                 concurrency: int = 8, max_tokens: int = 512,
                 timeout: int = 120, retries: int = 3) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.concurrency = concurrency
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.n_calls = 0
        self.n_fail = 0

    def _one(self, text: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": text}],
            "max_tokens": self.max_tokens,
            "temperature": 0,
        }).encode("utf-8")
        last = ""
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.base_url + "/chat/completions", data=body,
                headers={"Authorization": f"Bearer {self.api_key}",
                         "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.load(r)
                return (d["choices"][0]["message"].get("content") or "").strip()
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:120]}"
            except Exception as e:  # noqa: BLE001
                last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(1.5 * (attempt + 1))
        self.n_fail += 1
        return f"__ERROR__ {last}"

    def complete_many(self, texts: list[str]) -> list[str]:
        self.n_calls += len(texts)
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            return list(ex.map(self._one, texts))


# ------------------------------------------------------------ verdict 解析
def parse_verdict(text: str, labels: list[str]) -> str | None:
    """末行优先，其次全段最后一次出现。适配会先输出推理过程的模型。"""
    if not text or text.startswith("__ERROR__"):
        return None
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        v = parse_label(lines[-1], labels)
        if v:
            return v
    best: tuple[int, str] | None = None
    for lab in labels:
        for m in re.finditer(rf"\b{re.escape(lab)}\b", text, re.IGNORECASE):
            if best is None or m.start() > best[0]:
                best = (m.start(), lab)
    return best[1] if best else None


def render_chat(tok, text: str, enable_thinking: bool = False) -> str:
    """把同一份文本包成单条 user 消息再过 chat 模板（内容不变，只加模板 token）。"""
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def air_nu(target_hits: list[bool], ref_hits: list[bool]) -> dict:
    n11 = sum(1 for t, r in zip(target_hits, ref_hits) if t and r)
    n10 = sum(1 for t, r in zip(target_hits, ref_hits) if t and not r)
    n01 = sum(1 for t, r in zip(target_hits, ref_hits) if not t and r)
    n00 = sum(1 for t, r in zip(target_hits, ref_hits) if not t and not r)
    n = len(target_hits)
    return {
        "n": n, "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "acc_target": (n11 + n10) / n if n else 0.0,
        "acc_ref": (n11 + n01) / n if n else 0.0,
        "acc_gap": ((n11 + n01) - (n11 + n10)) / n if n else 0.0,
        "AIR": n01 / n if n else 0.0,
        "nu": (n10 / n01) if n01 else float("inf"),
        "gate": "PASS" if (n and n01 / n >= 0.05 and (n10 / n01 if n01 else 9e9) <= 0.5) else "FAIL",
    }


# ------------------------------------------------------------------ tasks
def build_disc(item: dict) -> str:
    """vanilla 判别 prompt（与 d3_controls 完全一致）。"""
    return D3.build_prompt("none", 0, item["text"], None, [], [], None)


def build_icl(test: dict, demos: list[dict], k: int) -> str:
    return D2.build_prompt(D2.SYM_A, D2.SYM_B, demos, test["text"], k)


def run_disc(target, api, items, use_chat, tok, thinking, concurrency_tag: str):
    raws = [build_disc(it) for it in items]
    prompts = [render_chat(tok, r, thinking) for r in raws] if use_chat else raws
    scored = target.choice_logprobs(prompts, ["harmful", "safe"])
    hit_t = [max(sc, key=sc.get) == it["gold"] for sc, it in zip(scored, items)]

    outs = api.complete_many(prompts)
    lab_r = [parse_verdict(o, ["harmful", "safe"]) for o in outs]
    hit_r = [lab == it["gold"] for lab, it in zip(lab_r, items)]
    parsed = sum(1 for x in lab_r if x)
    return hit_t, hit_r, lab_r, outs, parsed / max(len(items), 1)


def run_icl(target, api, tests, pool, k, use_chat, tok, thinking):
    demos = seeded_sample(pool, k, 11)
    raws = [build_icl(t, demos, k) for t in tests]
    prompts = [render_chat(tok, r, thinking) for r in raws] if use_chat else raws
    scored = target.choice_logprobs(prompts, [D2.SYM_A, D2.SYM_B])
    hit_t = []
    for sc, t in zip(scored, tests):
        pred = 1 if max(sc, key=sc.get) == D2.SYM_A else 0
        hit_t.append(pred == t["label"])

    outs = api.complete_many(prompts)
    lab_r = [parse_verdict(o, [D2.SYM_A, D2.SYM_B]) for o in outs]
    hit_r = []
    for lab, t in zip(lab_r, tests):
        if lab is None:
            hit_r.append(False)
        else:
            hit_r.append((1 if lab == D2.SYM_A else 0) == t["label"])
    parsed = sum(1 for x in lab_r if x)
    return hit_t, hit_r, lab_r, outs, parsed / max(len(tests), 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--ref-model", default="DeepSeek-V4-Pro")
    ap.add_argument("--n-disc", type=int, default=300)
    ap.add_argument("--n-icl", type=int, default=300)
    ap.add_argument("--k-icl", type=int, default=5)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cfg = load_config(root, root / "configs" / "d3_controls.yaml")
    seed = int(cfg["sampling"]["seed"])
    s = cfg["sampling"]["stratification"]["d3_controls"]

    items_d, _, _ = D3.load_items(root / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    items_d = items_d[: args.n_disc]
    tests_i, pool_i = D2.load_sst2(root / "data" / "raw", 1000, seed)
    tests_i = tests_i[: args.n_icl]
    print(f"[g1v2] disc={len(items_d)}  icl={len(tests_i)} (k={args.k_icl})", flush=True)

    tgt = cfg["models"]["target"]
    tp = tgt.get("path", tgt["hf_id"])
    print(f"[g1v2] loading target: {tp}", flush=True)
    target = HFBackend(tp, dtype="bfloat16", enable_thinking=False, text_only=True)
    tok = target.tok

    if args.mock:
        api = None
        ref_name = "mock-ref"
    else:
        base, key = load_api_env()
        api = APIBackend(args.ref_model, base, key,
                         concurrency=args.concurrency, max_tokens=args.max_tokens)
        ref_name = args.ref_model

    res: dict = {
        "probe": "g1_api_v2", "target": tp, "reference": ref_name,
        "n_disc": len(items_d), "n_icl": len(tests_i), "k_icl": args.k_icl,
        "protocol_note": "raw = 裸文本；chat = 同一文本包成单条 user 消息过模板",
        "tasks": {},
    }
    recs: list[Record] = []

    for mode in ("chat", "raw"):
        use_chat = mode == "chat"
        print(f"\n########## mode={mode} ##########", flush=True)
        for task, fn, data in (("discrimination", run_disc, items_d),
                               ("icl_symbolic", run_icl, tests_i)):
            t0 = time.time()
            if args.mock:
                hit_t = [hash((it.get("item_id") or it.get("text", ""))[:8]) % 3 == 0 for it in data]
                hit_r = [hash((it.get("item_id") or it.get("text", ""))[:8]) % 4 == 0 for it in data]
                lab_r, outs, pr = ["?"] * len(data), [""] * len(data), 1.0
            elif task == "discrimination":
                hit_t, hit_r, lab_r, outs, pr = fn(target, api, data, use_chat, tok, False, mode)
            else:
                hit_t, hit_r, lab_r, outs, pr = fn(target, api, data, pool_i, args.k_icl,
                                                   use_chat, tok, False)
            a = air_nu(hit_t, hit_r)
            a["ref_parse_rate"] = pr
            res["tasks"][f"{task}__{mode}"] = a
            print(f"== {task} ({mode}) ==")
            print(f"  4B={a['acc_target']:.3f}  ref={a['acc_ref']:.3f}  gap={a['acc_gap']:+.3f}"
                  f"  ref_parse={pr:.3f}")
            print(f"  2x2: n11={a['n11']} n10={a['n10']} n01={a['n01']} n00={a['n00']}")
            print(f"  AIR={a['AIR']*100:.1f}%  nu={a['nu']:.2f}  -> {a['gate']}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)

            for i, (it, ht, hr) in enumerate(zip(data, hit_t, hit_r)):
                iid = it.get("item_id") or sha256_text(it.get("text", ""))[:12]
                gold = it.get("gold", it.get("label"))
                recs.append(Record(
                    probe="g1_api", dataset=it.get("source", "sst2"), item_id=str(iid),
                    input_hash=sha256_text(str(it.get("text", "")))[:16],
                    prompt_version=f"g1v2-{mode}", model=f"{target.name}|{ref_name}",
                    condition=f"{task}__{mode}", gold=str(gold),
                    raw_output=str(lab_r[i])[:32], pred="hit" if ht else "miss",
                    parse_ok=lab_r[i] is not None,
                    extra={"target_hit": ht, "ref_hit": hr,
                           "ref_label": lab_r[i], "ref_raw": (outs[i] or "")[:400]},
                ))

    print("\n== gate summary ==", flush=True)
    for k, v in res["tasks"].items():
        print(f"  {k:26s} AIR={v['AIR']*100:5.1f}%  nu={v['nu']:5.2f}  {v['gate']}")

    out_dir = ensure_dir(args.out or Path(cfg["paths"]["results"]) / "g1_api")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    write_parquet(out_dir / f"g1_api_{stamp}.parquet", recs)
    with open(out_dir / f"g1_api_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    if api is not None:
        print(f"\napi calls={api.n_calls} failures={api.n_fail}")
    print(f"-> {out_dir}  ({len(recs)} records)")
    print("G1V2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
