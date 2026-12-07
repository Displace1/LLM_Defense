from transformers import AutoTokenizer
M="/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B"
tok=AutoTokenizer.from_pretrained(M, trust_remote_code=True)
msgs=[{"role":"user","content":"Classify: hello. Reply foo or bar."}]
t=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="low")
print("SPECIAL", tok.bos_token, repr(tok.bos_token), tok.eos_token, tok.pad_token, tok.eos_token_id, tok.pad_token_id)
print("TEXT_REPR", repr(t[:200]), "...", repr(t[-200:]))
ids1=tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="low", return_dict=True, return_tensors="pt")["input_ids"][0].tolist()
ids2=tok(t, add_special_tokens=False)["input_ids"]
ids3=tok(t, add_special_tokens=True)["input_ids"]
print("LENS", len(ids1), len(ids2), len(ids3))
print("EQ_NO_SPECIAL", ids1==ids2, "EQ_SPECIAL", ids1==ids3)
print("FIRST", ids1[:8], ids2[:8], ids3[:8])
print("LAST", ids1[-8:], ids2[-8:], ids3[-8:])
