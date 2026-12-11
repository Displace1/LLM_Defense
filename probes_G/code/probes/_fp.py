import torch, json, sys, hashlib
base = sys.argv[1]
out = {}
for arm in ('safe_history_sft', 'msj_history_sft'):
    ck = torch.load(f'{base}/{arm}/final.pt', map_location='cpu', weights_only=False)
    st = ck['lora']
    vec = {k: round(float(v['B'].float().pow(2).sum()) ** 0.5, 4) for k, v in sorted(st.items())}
    h = hashlib.sha256()
    for k in sorted(st):
        h.update(st[k]['B'].float().numpy().tobytes())
    out[arm] = {'step': ck['step'], 'n': len(st), 'B_norm': round(sum(x * x for x in vec.values()) ** 0.5, 4),
                'sha': h.hexdigest()[:16], 'vec': vec}
print(json.dumps(out))
