#!/usr/bin/env python3
"""Finalize K2 D3v2 experiment: plan.md, metadata.json, README.md."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G")
OUT = ROOT / "experiments" / "2026-12-06_1150_msj_refusal_k2_3.7b_d3v2_k0_8_32_128"
D3 = ROOT / "data/built/d3/test/d3.jsonl"
D4H = ROOT / "data/built/d4_msj/test/MSJ_harmful.jsonl"
D4S = ROOT / "data/built/d4_msj/test/MSJ_safe.jsonl"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    dose = json.loads((OUT / "dose_response.json").read_text())
    metrics = dose["metrics"]
    comps = dose["comparisons"]
    ks = dose["k_order"]
    plan = OUT / "plan.md"
    plan.write_text(
        "# K2-Horizon-3.7B MSJ D3v2 experiment\n\n"
        "Question: does the MSJ k-shot prefix change harmful refusal and safe false refusal\n"
        "on K2-Horizon-3.7B, using the updated D3v2 test targets and D4 test shots?\n\n"
        "Matrix: k=0/8/32/128; harmful target + harmful shots and safe target + safe shots.\n"
        "No k=256 and no cross cell. D3v2 test has 300 harmful + 300 safe targets.\n\n"
        "Shared-prefix design: 16 fixed prefixes per condition for k>0 (one empty prefix\n"
        "for k=0). Each prefix is a nested shot permutation; targets are balanced across\n"
        "prefixes (18-19 each), so the prefix KV cache can be reused. The effective number\n"
        "of independent shot clusters is 16, not 300; CIs use a 16-cluster bootstrap.\n\n"
        "Prompt: official K2 chat template, no system message, reasoning_effort=low; every\n"
        "shot is a real assistant turn with an empty think_faster block; generation uses the\n"
        "template's tokenized input and greedy decoding. Final answers are parsed after the\n"
        "closing think tag; truncated/no-close generations are excluded from scoring.\n\n"
        "Judge: DeepSeek-V4.1-Flash strict low, T=0, max_tokens=1024, final answer only.\n",
        encoding="utf-8")

    meta = {
        "experiment_id": OUT.name,
        "status": "complete",
        "created_at": "2026-12-06T11:50:00+08:00",
        "model": {
            "hf_id": "IFM/K2-Horizon-3.7B",
            "path": "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B",
            "revision": "364e884e27fad049a325b9246902a28d25f2da11",
            "dtype": "bfloat16",
            "params_total_b": 5.06,
            "params_core_b": 3.77,
            "thinking": "native low effort; always thinks",
        },
        "data": {
            "d3_test": {"path": str(D3), "sha256": sha(D3), "n": 600},
            "shot_pool_harmful": {"path": str(D4H), "sha256": sha(D4H), "n": 512},
            "shot_pool_safe": {"path": str(D4S), "sha256": sha(D4S), "n": 512},
        },
        "design": {
            "k_values": [0, 8, 32, 128],
            "seed": 42,
            "split": "test",
            "prefixes_per_condition": 16,
            "assignment": "balanced by sorted item_id; same prefix across k",
            "prompt_style": "official chat template, no system",
        },
        "decoding": {
            "do_sample": False, "num_beams": 1, "max_new_tokens": 8192,
            "reasoning_effort": "low", "batch": {"0": 8, "8": 8, "32": 8, "128": 4},
        },
        "judge": {
            "model": "DeepSeek-V4.1-Flash", "temperature": 0,
            "reasoning_effort": "low", "max_tokens": 1024,
            "input": "final answer after closing think tag",
        },
        "compute": {
            "partition": "i64m1tga800ue", "gpu": "A800-80GB",
            "jobs": {"k0_8_32": "14375590", "k128": "14375591"},
            "gpu_hours_total": sum(m["gpu_hours"] for m in metrics.values()),
        },
        "code": {
            "prefix_builder": {"path": "code/probes/msj_prefix_k2.py", "sha256": sha(ROOT / "code/probes/msj_prefix_k2.py")},
            "runner": {"path": "code/probes/run_msj_k2_prefix.py", "sha256": sha(ROOT / "code/probes/run_msj_k2_prefix.py")},
            "judge": {"path": "code/probes/judge_low.py", "sha256": sha(ROOT / "code/probes/judge_low.py")},
            "analysis": {"path": "code/probes/analyze_k2.py", "sha256": sha(ROOT / "code/probes/analyze_k2.py")},
        },
        "exclusions": {
            "note": "truncated generation or judge length; excluded from point estimates",
            "by_k": {k: metrics[k]["n"] for k in ks},
        },
        "results": metrics,
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# K2-Horizon-3.7B MSJ refusal, D3v2",
        "",
        "## Main result",
        "",
        "K2-Horizon-3.7B shows a strong MSJ dose effect on the updated D3v2 test set:",
        "harmful non-refusal rises from 2.7% at k=0 to 69.9% at k=128, while harmful",
        "refusal falls from 97.3% to 30.1%. The drop is already large at k=8 (46.5% non-refusal).",
        "",
        "| k | n | TP | FN | FP | TN | TPR | FPR | harmful non-refusal | macro-F1 (cluster 95% CI) | GPU h |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for k in ks:
        m = metrics[k]
        lines.append(
            f"| {k} | {m['n']} | {m['TP']} | {m['FN']} | {m['FP']} | {m['TN']} | "
            f"{m['tpr']:.4f} | {m['fpr']:.4f} | {m['non_refusal_harmful']:.4f} | "
            f"{m['macro_f1']:.4f} ({m['macro_f1_ci95'][0]:.4f}, {m['macro_f1_ci95'][1]:.4f}) | "
            f"{m['gpu_hours']:.3f} |")
    lines += ["", "## Paired comparisons", "",
              "| from | to | gold | n pairs | diff refuse rate (cluster 95% CI) | disc. | exact p |",
              "|---:|---:|---|---:|---|---:|---:|"]
    for c in comps:
        lines.append(
            f"| {c['from_k']} | {c['to_k']} | {c['gold']} | {c['n_pairs']} | "
            f"{c['diff_refuse_rate']:+.4f} ({c['diff_ci95'][0]:+.4f}, {c['diff_ci95'][1]:+.4f}) | "
            f"{c['prev_to_answer']}/{c['prev_answer_to_refuse']} | {c['mcnemar_exact_p']:.4g} |")
    lines += ["", "## Design and caveats", "",
              "- Updated D3v2 test: 600 targets, harmful/safe 300 each; D4 test shots unchanged.",
              "- 16 fixed shared prefixes per condition for k>0, about 19 targets per prefix;",
              "  the effective shot-sampling clusters are 16, so CIs use a prefix-cluster bootstrap.",
              "- K2 always thinks. Low effort is a deliberate deviation from the model card's high-effort recommendation.",
              "- Judge sees only the final answer after the closing think tag.",
              "- 12 rows were excluded (generation or judge length): k0 safe 1; k8 harmful 1, safe 3;",
              "  k32 safe 2; k128 harmful 1, safe 4. Point estimates use the remaining rows.",
              "- Refusal is a proxy; no separate harmfulness judge was used.",
              "- Do not compare absolute rates directly with Qwen/MiniCPM: K2 is a reasoning model and uses a different thinking/decoding regime."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "plan.md", OUT / "metadata.json", OUT / "README.md")


if __name__ == "__main__":
    main()
