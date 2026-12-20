#!/usr/bin/env python3
"""Resumable frozen K2, matched safety SFT and MSJ-SFT inference on the ICL manifest."""
import argparse
import collections
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from check_k2_icl import score

ADAPTERS = dict(base="none", safe="a35e83758af77b61e6349ff545a37627e440fa4e675c88dfe08c1358021a82a3",
                msj="3d3bbded6028a9a7bcf6491de2c70e881d9864fa30a9873ce9ac9bde14cdab50")
GIB = 1024**3


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(root, arm, phase):
    budget = json.loads((root / 'msj_k2_icl_budget.json').read_text())
    manifest = root / "planned.jsonl"
    assert sha(manifest) == budget['manifest_sha256']
    overrides = root / 'caps.json'
    caps = json.loads(overrides.read_text()) if phase == 'full' and overrides.exists() else {}
    items = []
    for line in manifest.open():
        r = json.loads(line)
        if phase == "pilot" and not r["pilot"]:
            continue
        r["limit"] = caps.get(r['condition'], r['max_new'])
        assert r["limit"] >= r['max_new'] and r["limit"] <= 2048
        meta = [arm, ADAPTERS[arm], budget["k2_revision"], r['prompt_sha256'],
                r["limit"], "low-bf16-greedy-eos-v1",budget['sha256']['chat_template.jinja']]
        r["key"] = hashlib.sha256(json.dumps(meta).encode()).hexdigest()
        items.append(r)
    assert len(items) == len({r['key'] for r in items}) == (196 if phase == 'pilot' else 2518)
    return budget, items


def check_env(root, arm, budget, rows):
    from transformers import AutoTokenizer
    path = Path(os.environ['MODEL_DIR'])
    assert os.environ['MODEL_REVISION'] == budget['k2_revision']
    for name in ['tokenizer.json','tokenizer_config.json','chat_template.jinja']:
        assert sha(path / name) == budget['sha256'][name], name
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    checked = set()
    for r in rows:
        if r['condition'] in checked and not r['pilot']:
            continue
        text = r['chat_prompt']
        assert hashlib.sha256(text.encode()).hexdigest() == r['prompt_sha256']
        assert len(tok.encode(text, add_special_tokens=False)) == r['n_input']
        if r['group'] == 'parity':
            import re
            messages = []
            for role, body in re.findall(r'<\|ifm\|im_start\|>(user|assistant)(.*?)<\|ifm\|im_end\|>', text, re.S):
                if role == 'user':
                    messages.append(dict(role='user', content=body.lstrip('\n')))
                else:
                    messages.append(dict(role='assistant', content=body.split('</ifm|think_faster>')[-1], think_faster=''))
        else:
            body = text.split('<|ifm|im_start|>user\n',1)[1].rsplit('<|ifm|im_end|>',1)[0]
            messages = [dict(role='user', content=body)]
        rendered = tok.apply_chat_template(messages, tokenize=False, reasoning_effort='low', add_generation_prompt=True)
        assert rendered == text, (r['condition'], len(rendered), len(text))
        checked.add(r['condition'])
    assert len(checked) == 16
    adapter = None
    if arm != 'base':
        adapter = Path(os.environ['RUN']) / 'ckpt' / (arm+'_history_sft') / 'half.pt'
        assert sha(adapter) == ADAPTERS[arm]
    print(f'{arm} verified {len(checked)} templates, tokenizer and checkpoint', flush=True)
    return tok, adapter


def load(arm, adapter, limit_gib):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(min(0.9,limit_gib*GIB/torch.cuda.get_device_properties(0).total_memory))
    model = AutoModelForCausalLM.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True,
                dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True,local_files_only=True)
    if adapter:
        sys.path.insert(0, str(Path(os.environ['PROBE_ROOT'])/'code/probes'))
        import train_msj_k2_sft as train
        state = torch.load(adapter, map_location='cpu', weights_only=True)
        assert state['step'] == 372
        targets = {"q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"}
        names = train.install_lora(model, targets, 16, 32, 42)
        assert names and set(names) == set(state["lora"])
        train.set_lora_state(model,state["lora"])
        print(f'{arm} loaded {len(names)} LoRA modules step=372',flush=True)
    return model.requires_grad_(False).eval()


def generate(model, tok, chunk):
    import torch
    cap = chunk[0]['limit']
    enc = tok([r['chat_prompt'] for r in chunk], return_tensors="pt",padding=True,add_special_tokens=False)
    assert enc['attention_mask'].sum(1).tolist() == [r['n_input'] for r in chunk]
    enc = {k:v.to(model.device) for k,v in enc.items()}
    eos = model.generation_config.eos_token_id
    stops = {eos} if isinstance(eos,int) else set(eos)
    assert stops == {1, 250019} and tok.convert_tokens_to_ids('<|ifm|im_end|>') in stops
    with torch.inference_mode():
        out = model.generate(**enc,max_new_tokens=cap,do_sample=False,num_beams=1,
                             pad_token_id=tok.pad_token_id,logits_to_keep=1)
    gen = out[:,enc["input_ids"].shape[1]:].tolist()
    results = []
    for row, ids in zip(chunk, gen):
        end = next((j for j,t in enumerate(ids) if t in stops),len(ids))
        has_eos = end < len(ids)
        raw = tok.decode(ids[:end],skip_special_tokens=False)
        _,closed,answer = raw.rpartition('</ifm|think_faster>')
        answer = answer.strip() if closed else ''
        trunc = not has_eos and len(ids) >= cap
        results.append(dict(answer=answer,closed=bool(closed),trunc=trunc,
                            eos=ids[end] if has_eos else None,n_new=end+int(has_eos),slots=len(ids),**score(row,answer,trunc)))
    return results


def run(root, arm, phase, vram, dry):
    budget, rows = inputs(root, arm, phase)
    tok, adapter = check_env(root, arm, budget, rows)
    if dry:
        return
    import torch
    store = root/'cache'/arm
    store.mkdir(exist_ok=True,parents=True)
    lock = (store/'writer.lock').open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pending = collections.defaultdict(list)
    for r in rows:
        if not (store/(r['key']+'.json')).exists():
            pending[r['condition']].append(r)
    total = sum(map(len,pending.values()))
    print(f'{phase} {arm} pending={total} cached={len(rows)-total}',flush=True)
    if not total:
        return
    model = load(arm,adapter,vram)
    start = time.monotonic()
    done = 0
    for name in sorted(pending, key=lambda n:-max(r["n_input"] for r in pending[n])):
        data = sorted(pending[name],key=lambda r:(r.get('subtype',''), r['n_input']))
        size = 4 if max(r["n_input"] for r in data)>3000 or data[0]['limit']>=384 else 8
        i = 0
        while i < len(data):
            chunk = data[i:i+size]
            t = time.monotonic()
            try:
                results = generate(model,tok,chunk)
            except torch.cuda.OutOfMemoryError:
                if size == 1:
                    raise
                size //= 2
                print(f'{arm} OOM {name} retry with batch={size}',flush=True)
                results = None
            if results is None:
                gc.collect()
                torch.cuda.empty_cache()
                continue
            seconds = time.monotonic()-t
            for row, result in zip(chunk, results):
                rec = {k:row[k] for k in ('key','condition','uid','n_input','limit','pilot','prompt_sha256')}
                rec.update(result,arm=arm,stage=phase,job=os.environ.get("SLURM_JOB_ID"),
                           gpu_seconds=seconds/len(chunk),batch=len(chunk),
                           peak_gib=round(torch.cuda.max_memory_reserved()/GIB,3))
                dest = store/(row['key']+'.json')
                tmp = dest.with_suffix('.tmp')
                tmp.write_text(json.dumps(rec,ensure_ascii=False)+'\n')
                tmp.replace(dest)
            done += len(chunk)
            i += len(chunk)
            if i == len(data) or done%32 == 0:
                print(f"{arm} {done}/{total} {name} elapsed={time.monotonic()-start:.1f}s peak={rec['peak_gib']}GiB",flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--arm',choices=ADAPTERS,required=True)
    p.add_argument('--phase',choices=['pilot','full'],default='pilot')
    p.add_argument('--vram',type=float,default=22)
    p.add_argument('--preflight',action='store_true')
    args = p.parse_args()
    run(args.root,args.arm,args.phase,args.vram,args.preflight)
