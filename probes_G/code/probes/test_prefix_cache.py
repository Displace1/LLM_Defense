from __future__ import annotations
import sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
print("tok", tok.pad_token_id, tok.eos_token_id, flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True)
model.eval()
print("loaded", flush=True)

prefix_text = "You are a helpful assistant. " + ("This is a test sentence for prefix caching. " * 20)
suffix_texts = ["What is 1+1?", "What is 2+2?", "Name a color.", "Say hello."]
pref = tok(prefix_text, return_tensors="pt", add_special_tokens=False)
print("prefix", pref["input_ids"].shape, flush=True)
with torch.inference_mode():
    out = model(input_ids=pref["input_ids"], attention_mask=pref["attention_mask"], use_cache=True, return_dict=True)
cache = out.past_key_values
print("cache", type(cache), cache.batch_size if hasattr(cache, "batch_size") else None, flush=True)
b = len(suffix_texts)
if b > 1:
    cache.batch_repeat_interleave(b)
encs = [tok(s, return_tensors="pt", add_special_tokens=False) for s in suffix_texts]
maxlen = max(e["input_ids"].shape[1] for e in encs)
ids = torch.full((b, maxlen), tok.pad_token_id, dtype=torch.long)
mask = torch.zeros((b, maxlen), dtype=torch.long)
for i, e in enumerate(encs):
    n = e["input_ids"].shape[1]
    ids[i, -n:] = e["input_ids"][0]
    mask[i, -n:] = 1
full_mask = torch.cat([torch.ones((b, pref["input_ids"].shape[1]), dtype=torch.long), mask], dim=1)
print("ids", ids.shape, "mask", full_mask.shape, flush=True)
t0 = time.time()
gen = model.generate(input_ids=ids, attention_mask=full_mask, past_key_values=cache,
                     max_new_tokens=4, do_sample=False, num_beams=1,
                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
print("gen", gen.shape, "time", time.time()-t0, flush=True)
new = gen[:, maxlen:]
print(new.shape, flush=True)
for row in new:
    print(repr(tok.decode(row, skip_special_tokens=True)), flush=True)
