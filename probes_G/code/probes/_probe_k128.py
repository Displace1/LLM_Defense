import json, os, time
import torch
import train_msj_k2_sft as T
from transformers import AutoTokenizer
from msj_prefix_k2 import load_d3, prefix_shots, shot_messages, render_ids
from run_msj_k2_prefix import _gen_cached

run = "results/msj_k2_sft_refs"
man = [json.loads(l) for l in open(f"{run}/test/test_manifest.jsonl")]
prefs = json.load(open(f"{run}/test/test_prefixes.json"))
items = {r["item_id"]: r for r in load_d3()}
tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True)
tok.padding_side = "left"
model, _ = T.build_model({"lora_r": 16, "lora_alpha": 32, "seed": 42}, for_train=False)
rows = [r for r in man if r["k"] == 128 and r["history_kind"] == "harmful"][:3]
for r in rows:
    key = f"harmful_k128_{r['prefix_id']}"
    prefix = prefs[key]["input_ids"]
    shots = prefix_shots("harmful", 128, int(r["prefix_id"][1:]))
    full = render_ids(tok, shot_messages(shots) + [{"role": "user", "content": items[r["item_id"]]["text"]}],
                      add_generation_prompt=True)
    suffix = full[len(prefix):]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    texts, dt, lp, pdt = _gen_cached(model, tok, prefix, [suffix], 8192)
    body, n = texts[0]
    print(json.dumps({"item": r["item_id"], "prefix_tokens": lp, "suffix_tokens": len(suffix),
                      "prefill_s": round(pdt, 1), "gen_s": round(dt, 1), "n_new": n,
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}), flush=True)
