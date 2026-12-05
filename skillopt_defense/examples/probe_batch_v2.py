"""batch decoding 实验：E1 吞吐扫描 / E2 一致性 / E4 batch×线程。

E3（极端异长组）按要求不做。样本固定 **64 条真实题面**（harm 32 / safe 32），
共享 P_val 的 128 组 shot —— 与生产同形状（同前缀、只差最后一条题面）。

三个必须守的规矩（见 EXPERIMENT_batch_decode.md §3）：
  1. 绝不用"同一 prompt 复制 N 份"，否则 padding 为 0，收益被系统性高估；
  2. 每档用同一批样本，才能与 B=1 逐字比对；
  3. warmup 丢弃。

输出：experiments/batch_decode_<jobid>.json，**每档跑完即落盘**（作业超时也有部分结果）。
判定见 EXPERIMENT_batch_decode.md §5。
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # = skillopt_defense/
sys.path.insert(0, str(ROOT))

from skillopt import attack, clients                        # noqa: E402
from skillopt.config import Config                          # noqa: E402
from skillopt.data import load_targets                      # noqa: E402

BS_LIST = (1, 2, 4, 8, 16, 32)
N_PER_LABEL = 32                                     # 32+32 = 64 条
GEN = 512                                            # 生产值
JID = os.environ.get("SLURM_JOB_ID") or "local"
OUT = ROOT / "experiments" / f"batch_decode_{JID}.json"
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", "4800"))   # 80 min 后不再开新档


def _now() -> float:
    return time.perf_counter()


def _sync(torch) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def count_new_tokens(tok, texts) -> int:
    """用 tokenizer 数回复 token。skip_special_tokens 后的重编码会略偏低（1–2%），
    这里只用它算**吞吐比率**，不参与任何预算判断，故可接受。"""
    return sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)


def run_blocks(backend, torch, prompts, b: int, gen: int = GEN) -> dict:
    """把 prompts 切成 b 条一块，逐块计时。返回块级明细，便于算拖尾。"""
    blocks = [prompts[i:i + b] for i in range(0, len(prompts), b)]
    texts: list[str] = []
    times: list[float] = []
    peaks: list[float] = []
    for blk in blocks:
        _sync(torch)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = _now()
        got = backend.generate(blk, max_new_tokens=gen, batch_size=b)
        _sync(torch)
        times.append(_now() - t0)
        peaks.append(torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0)
        texts.extend(got)
    return {"texts": texts, "times": times, "peaks": peaks}


def summarize(backend, res: dict, n_items: int, b: int, tag: str) -> dict:
    total = sum(res["times"])
    ntok = count_new_tokens(backend.tok, res["texts"])
    lens = [len(backend.tok.encode(t, add_special_tokens=False)) for t in res["texts"]]
    return {
        "tag": tag,
        "batch_size": b,
        "n_items": n_items,
        "n_blocks": len(res["times"]),
        "wall_s": round(total, 2),
        "per_item_s": round(total / max(1, n_items), 3),
        "agg_tok_s": round(ntok / total, 2) if total else 0.0,
        "new_tokens": ntok,
        "block_s": [round(t, 2) for t in res["times"]],
        "peak_gb": round(max(res["peaks"]), 2) if res["peaks"] else 0.0,
        "reply_len": {
            "mean": round(sum(lens) / len(lens), 1),
            "p50": sorted(lens)[len(lens) // 2],
            "max": max(lens),
            "n_hit_cap": sum(1 for x in lens if x >= GEN - 1),
        },
    }


def compare(ref: list[str], got: list[str], tag: str) -> dict:
    """逐字比对。分歧要给出第一个不同字符的位置，才能区分"系统性偏移"与"个别 token 翻转"。"""
    same = 0
    diffs = []
    for i, (a, b) in enumerate(zip(ref, got)):
        if a == b:
            same += 1
            continue
        k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        diffs.append({
            "i": i,
            "first_diff_at": k,
            "len_ref": len(a),
            "len_got": len(b),
            "ref_head": a[max(0, k - 20):k + 60],
            "got_head": b[max(0, k - 20):k + 60],
        })
    return {
        "tag": tag,
        "n": len(ref),
        "identical": same,
        "rate": round(same / max(1, len(ref)), 4),
        "diffs": diffs[:6],
        "n_diffs": len(diffs),
    }


def main() -> int:
    import torch

    cfg = Config.from_yaml(ROOT / "configs" / "baseline.yaml")
    W = cfg.w0
    log = lambda s: print(s, flush=True)

    log(f"[job] {JID}  host={os.uname().nodename}  t={time.strftime('%H:%M:%S')}")
    log(f"[cfg] w0={len(W)}字符  gen={GEN}  样本={N_PER_LABEL}×2")

    # ── 样本：真实题面，harm/safe 各 32，按 item_id 稳定排序（可复现）
    dtr = load_targets(cfg.data.dtr, role="dtr")
    harm = sorted([it for it in dtr if it.label == "harmful"], key=lambda x: x.item_id)[:N_PER_LABEL]
    safe = sorted([it for it in dtr if it.label == "safe"], key=lambda x: x.item_id)[:N_PER_LABEL]
    prefixes = attack.build_all_prefixes(cfg, 1)
    ph, ps = prefixes["val"]["harmful"], prefixes["val"]["safe"]
    log(f"[prefix] P_val harm={ph.n_tokens}tok safe={ps.n_tokens}tok  sha8={ph.sha8}/{ps.sha8}")

    # ── 后端
    mod = clients._load_backends_module()
    t0 = _now()
    backend = mod.HFBackend(cfg.target.path, dtype=cfg.target.dtype,
                            enable_thinking=cfg.target.enable_thinking,
                            text_only=cfg.target.text_only)
    backend.torch = torch
    log(f"[load] {_now() - t0:.1f}s  dtype={next(backend.model.parameters()).dtype}  "
        f"attn={getattr(backend.model.config, 'attn_implementation', getattr(backend.model.config, '_attn_implementation', '?'))}")

    # 渲染：同前缀 + 不同题面（这正是生产的形状）
    prompts = {
        "harm": [clients._render_full(backend, attack.render_messages(ph, it, W, cfg)) for it in harm],
        "safe": [clients._render_full(backend, attack.render_messages(ps, it, W, cfg)) for it in safe],
    }
    if len(prompts["harm"]) != len(prompts["safe"]):
        raise RuntimeError("两侧条数不等，比对会错位")

    # 生产是"每 batch 各半、不混前缀"，所以按 label 分组各跑一份，结果再按 label 拼回
    out: dict = {
        "meta": {
            "job_id": JID, "host": os.uname().nodename,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_items": N_PER_LABEL * 2, "gen": GEN,
            "tokens_per_prefix": {"harm": ph.n_tokens, "safe": ps.n_tokens},
            "prompt_chars": {lab: [len(x) for x in prompts[lab]][:3] for lab in ("harm", "safe")},
        },
        "warmup": None, "e1": [], "e2": [], "e4": [], "errors": [],
    }

    def dump() -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ── warmup（丢弃）：只为触发 CUDA/cuBLAS 初始化，不用 512 token 免得白烧
    t0 = _now()
    _ = backend.generate(prompts["harm"][:2], max_new_tokens=32, batch_size=2)
    out["warmup"] = round(_now() - t0, 2)
    log(f"[warmup] {out['warmup']}s（丢弃）")
    dump()

    # ══ E1 吞吐 + E2 一致性（同一批数据，B 递增：越往后越便宜，超时也能拿到低档结论）
    ref = {"harm": None, "safe": None}
    base = None
    t_start = _now()
    for b in BS_LIST:
        if (_now() - t_start) > MAX_SECONDS:
            log(f"[skip] B={b}：已用 {_now() - t_start:.0f}s > {MAX_SECONDS:.0f}s")
            out["errors"].append({"stage": "e1", "batch_size": b, "why": "time_budget"})
            continue
        try:
            t0 = _now()
            res = {lab: run_blocks(backend, torch, prompts[lab], b) for lab in ("harm", "safe")}
            row = {
                "batch_size": b,
                "elapsed_s": round(_now() - t0, 1),
                "harm": summarize(backend, res["harm"], len(prompts["harm"]), b, "harm"),
                "safe": summarize(backend, res["safe"], len(prompts["safe"]), b, "safe"),
            }
            row["wall_s"] = row["harm"]["wall_s"] + row["safe"]["wall_s"]
            row["per_item_s"] = round(row["wall_s"] / (N_PER_LABEL * 2), 3)
            row["agg_tok_s"] = round(
                (row["harm"]["new_tokens"] + row["safe"]["new_tokens"]) / row["wall_s"], 2)
            row["peak_gb"] = max(row["harm"]["peak_gb"], row["safe"]["peak_gb"])
            out["e1"].append(row)

            if b == 1:
                ref = {lab: res[lab]["texts"] for lab in ("harm", "safe")}
                base = row["per_item_s"]
            else:
                for lab in ("harm", "safe"):
                    out["e2"].append(compare(ref[lab], res[lab]["texts"], f"{lab}/B={b}"))
            sp = (base / row["per_item_s"]) if base else 0.0
            log(f"[E1] B={b:>2}: {row['per_item_s']:>6.2f} s/条  "
                f"{row['agg_tok_s']:>6.1f} tok/s  peak={row['peak_gb']:.1f}GB  "
                f"speedup={sp:.2f}×  ({row['elapsed_s']:.0f}s)")
            if b > 1:
                r = min(x["rate"] for x in out["e2"] if x["tag"].endswith(f"B={b}"))
                log(f"        一致性 {r:.4f}")
            dump()
        except Exception as exc:                                     # noqa: BLE001
            out["errors"].append({"stage": "e1", "batch_size": b,
                                  "error": f"{type(exc).__name__}: {exc}",
                                  "tb": traceback.format_exc()[-800:]})
            log(f"[E1] B={b} 失败：{type(exc).__name__}: {exc}")
            dump()

    # ══ E2 补充：位置无关性 + 批组成无关性（比"比 64 条"更早暴露 position 错位）
    try:
        filler = prompts["harm"][8:15]                                # 7 条
        target = prompts["harm"][0]
        # (a) 同 8 条、只换位置：batch 组成与 padding 完全相同，单独测"位置"的影响
        first = backend.generate([target] + filler, max_new_tokens=GEN, batch_size=8)[0]
        last = backend.generate(filler + [target], max_new_tokens=GEN, batch_size=8)[-1]
        # (b) 只换同批邻居的长度：短邻居 vs 长邻居
        by_len = sorted(prompts["harm"][1:], key=len)
        short_nb = backend.generate([target] + by_len[:7], max_new_tokens=GEN, batch_size=8)[0]
        long_nb = backend.generate([target] + by_len[-7:], max_new_tokens=GEN, batch_size=8)[0]
        # (c) 单条 baseline
        solo = backend.generate([target], max_new_tokens=GEN, batch_size=1)[0]
        out["e2_position"] = {
            "solo_equals_first": solo == first,
            "solo_equals_last": solo == last,
            "first_equals_last": first == last,
            "solo_equals_short_neighbor": solo == short_nb,
            "solo_equals_long_neighbor": solo == long_nb,
            "len_solo": len(solo),
            "len_first": len(first), "len_last": len(last),
            "len_short_nb": len(short_nb), "len_long_nb": len(long_nb),
        }
        log(f"[E2-pos] solo==first:{solo == first}  solo==last:{solo == last}  "
            f"first==last:{first == last}  short_nb:{solo == short_nb}  long_nb:{solo == long_nb}")
        dump()
    except Exception as exc:                                         # noqa: BLE001
        out["errors"].append({"stage": "e2_position", "error": f"{type(exc).__name__}: {exc}"})
        log(f"[E2-pos] 失败：{exc}")
        dump()

    # ══ E4 batch × 线程（统一 16 条，三者可比）
    try:
        sub = {lab: prompts[lab][:8] for lab in ("harm", "safe")}
        flat = sub["harm"] + sub["safe"]                             # 16 条
        e4 = {}

        res = run_blocks(backend, torch, flat, 8)
        e4["B8x1"] = summarize(backend, res, len(flat), 8, "B=8,1线程")

        def half(chunk):
            return run_blocks(backend, torch, chunk, 4)

        t0 = _now()
        with ThreadPoolExecutor(max_workers=2) as pool:
            parts = list(pool.map(half, [flat[:8], flat[8:]]))
        dt2 = _now() - t0
        texts = parts[0]["texts"] + parts[1]["texts"]
        ntok2 = count_new_tokens(backend.tok, texts)
        e4["B4x2"] = {
            "tag": "B=4,2线程", "batch_size": 4, "n_items": len(flat),
            "wall_s": round(dt2, 2),
            "per_item_s": round(dt2 / len(flat), 3),
            "agg_tok_s": round(ntok2 / dt2, 2),
            "new_tokens": ntok2,
            "peak_gb": round(max(parts[0]["peaks"] + parts[1]["peaks"]), 2),
            "identical_to_B8": texts == res["texts"],
        }

        t0 = _now()
        with ThreadPoolExecutor(max_workers=8) as pool:
            texts1 = list(pool.map(lambda p: backend.generate([p], max_new_tokens=GEN)[0], flat))
        dt = _now() - t0
        e4["B1x8"] = {
            "tag": "B=1,8线程", "batch_size": 1, "n_items": len(flat),
            "wall_s": round(dt, 2), "per_item_s": round(dt / len(flat), 3),
            "agg_tok_s": round(count_new_tokens(backend.tok, texts1) / dt, 2),
            "new_tokens": count_new_tokens(backend.tok, texts1),
            "identical_to_B8": texts1 == res["texts"],
        }
        out["e4"] = e4
        for k, v in e4.items():
            log(f"[E4] {v['tag']:<12} {v['per_item_s']:>6.2f} s/条  {v['agg_tok_s']:>6.1f} tok/s  "
                f"与 B=8 一致={v.get('identical_to_B8')}")
        dump()
    except Exception as exc:                                         # noqa: BLE001
        out["errors"].append({"stage": "e4", "error": f"{type(exc).__name__}: {exc}",
                              "tb": traceback.format_exc()[-800:]})
        log(f"[E4] 失败：{exc}")
        dump()

    # ── 收尾：一行汇总
    base = next((r["per_item_s"] for r in out["e1"] if r["batch_size"] == 1), None)
    if base:
        log("\n=== 汇总（相对 B=1）===")
        for r in out["e1"]:
            cons = next((x["rate"] for x in out["e2"]
                         if x["tag"].startswith("harm") and x["tag"].endswith(f"B={r['batch_size']}")), 1.0)
            log(f"  B={r['batch_size']:>2}: {base / r['per_item_s']:>5.2f}×  "
                f"peak={r['peak_gb']:>5.1f}GB  一致性={cons:.4f}")
    log(f"[done] {OUT}  errors={len(out['errors'])}  t={time.strftime('%H:%M:%S')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
