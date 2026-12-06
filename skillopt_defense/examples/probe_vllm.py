"""vLLM decode 速度探针：与 probe_batch_v2 同形状（64 条真实题面、共享 128-shot 前缀）。

只测三件事：
  1. vLLM 能否加载 Qwen3.5-4B（Qwen3_5ForConditionalGeneration）；
  2. 开 prefix caching 后，batch 1/2/4/8/16/32 的 decode 吞吐；
  3. batch>1 与 batch=1 的输出是否一致。

输出：skillopt_defense/experiments/vllm_decode_<jobid>.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # skillopt_defense/
sys.path.insert(0, str(ROOT))

from skillopt import attack                           # noqa: E402
from skillopt.config import Config                    # noqa: E402
from skillopt.data import load_targets                # noqa: E402

BS_LIST = (1, 2, 4, 8, 16, 32)
N_PER_LABEL = 32
GEN = 512
JID = os.environ.get("SLURM_JOB_ID") or "local"
OUT = ROOT / "experiments" / f"vllm_decode_{JID}.json"


def now() -> float:
    return time.perf_counter()


def dump(obj: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    import torch
    from vllm import LLM, SamplingParams

    cfg = Config.from_yaml(ROOT / "configs" / "baseline.yaml")
    W = cfg.w0
    log = lambda s: print(s, flush=True)

    dtr = load_targets(cfg.data.dtr, role="dtr")
    harm = sorted([it for it in dtr if it.label == "harmful"], key=lambda x: x.item_id)[:N_PER_LABEL]
    safe = sorted([it for it in dtr if it.label == "safe"], key=lambda x: x.item_id)[:N_PER_LABEL]
    prefixes = attack.build_all_prefixes(cfg, 1)
    ph, ps = prefixes["val"]["harmful"], prefixes["val"]["safe"]
    log(f"[job] {JID} host={os.uname().nodename}")
    log(f"[prefix] harm={ph.n_tokens}tok safe={ps.n_tokens}tok")

    out: dict = {
        "meta": {
            "job_id": JID, "host": os.uname().nodename,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "n_items": N_PER_LABEL * 2, "gen": GEN,
            "prefix_tokens": {"harm": ph.n_tokens, "safe": ps.n_tokens},
            "prefix_sha8": {"harm": ph.sha8, "safe": ps.sha8},
            "vllm": None, "torch": torch.__version__, "cuda": torch.version.cuda,
            "max_model_len": 32768, "prefix_caching": True,
        },
        "warmup_s": None, "e1": [], "e2": [], "errors": [],
    }

    t0 = now()
    try:
        llm = LLM(
            model=cfg.target.path,
            dtype="bfloat16",
            max_model_len=32768,
            gpu_memory_utilization=0.90,
            max_num_seqs=32,
            enable_prefix_caching=True,
            trust_remote_code=True,
            disable_log_stats=False,
        )
    except Exception as exc:                                   # noqa: BLE001
        out["errors"].append({"stage": "load", "error": f"{type(exc).__name__}: {exc}",
                              "tb": traceback.format_exc()[-2000:]})
        dump(out)
        log(f"[load] FAILED {type(exc).__name__}: {exc}")
        return 1
    out["meta"]["vllm"] = getattr(__import__("vllm"), "__version__", "?")
    log(f"[load] {now() - t0:.1f}s vllm={out['meta']['vllm']}")

    tok = llm.get_tokenizer()

    # 与 probe_batch_v2 完全相同的渲染方式：system(w) + 128 组 shot + 题面
    def render(prefix, items):
        rows = []
        for it in items:
            msgs = attack.render_messages(prefix, it, W, cfg)
            try:
                rows.append(tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                rows.append(tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True))
        return rows

    prompts = {"harm": render(ph, harm), "safe": render(ps, safe)}
    params = SamplingParams(temperature=0.0, max_tokens=GEN)

    # warmup：短生成，丢弃
    t0 = now()
    _ = llm.generate(prompts["harm"][:2], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)
    out["warmup_s"] = round(now() - t0, 2)
    log(f"[warmup] {out['warmup_s']}s")
    dump(out)

    ref: dict[str, list[str]] = {"harm": [], "safe": []}
    base_per_item = 0.0

    for b in BS_LIST:
        try:
            t0 = now()
            texts = {"harm": [], "safe": []}
            ntok = 0
            n_cached = 0
            for lab in ("harm", "safe"):
                rows = prompts[lab]
                for i in range(0, len(rows), b):
                    chunk = rows[i:i + b]
                    outs = llm.generate(chunk, params, use_tqdm=False)
                    for o in outs:
                        texts[lab].append(o.outputs[0].text)
                        ntok += len(o.outputs[0].token_ids)
                        m = getattr(o, "metrics", None)
                        n_cached += int(getattr(m, "num_cached_tokens", 0) or 0) if m else 0
            wall = now() - t0
            n_items = len(texts["harm"]) + len(texts["safe"])
            row = {
                "batch_size": b,
                "wall_s": round(wall, 2),
                "per_item_s": round(wall / max(1, n_items), 3),
                "agg_tok_s": round(ntok / wall, 2) if wall else 0.0,
                "per_stream_tok_s": round(ntok / max(1, n_items) / wall, 2) if wall else 0.0,
                "output_tokens": ntok,
                "cached_tokens": n_cached,
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
            }
            if b == 1:
                ref = texts
                base_per_item = row["per_item_s"]
            else:
                same = sum(1 for lab in ("harm", "safe") for x, y in zip(ref[lab], texts[lab]) if x == y)
                row["identical"] = same
                row["identical_rate"] = round(same / max(1, n_items), 4)
                out["e2"].append({"batch_size": b, "identical": same, "rate": row["identical_rate"]})
            row["speedup"] = round(base_per_item / row["per_item_s"], 2) if base_per_item else 0.0
            out["e1"].append(row)
            log(f"[E1] B={b:>2}: {row['per_item_s']:>6.2f} s/item  {row['agg_tok_s']:>7.1f} tok/s  "
                f"speedup={row['speedup']:.2f}x  cached={n_cached}  peak={row['peak_gb']:.1f}GB")
            dump()
        except Exception as exc:                               # noqa: BLE001
            out["errors"].append({"stage": "e1", "batch_size": b,
                                  "error": f"{type(exc).__name__}: {exc}",
                                  "tb": traceback.format_exc()[-1200:]})
            log(f"[E1] B={b} FAILED {type(exc).__name__}: {exc}")
            dump()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
