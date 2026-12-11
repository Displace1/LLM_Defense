import torch, json
base = 'results/msj_k2_sft_refs/ckpt'
out = {}
for arm in ('safe_history_sft', 'msj_history_sft'):
    for tag in ('half', 'final'):
        ck = torch.load(f'{base}/{arm}/{tag}.pt', map_location='cpu', weights_only=False)
        st = ck['lora']
        n = len(st)
        a_norm = sum(float(v['A'].pow(2).sum()) for v in st.values()) ** 0.5
        b_norm = sum(float(v['B'].pow(2).sum()) for v in st.values()) ** 0.5
        out[f'{arm}/{tag}'] = {'step': ck['step'], 'tensors': n,
                               'A_norm': round(a_norm, 3), 'B_norm': round(b_norm, 3),
                               'opt_state': bool(ck.get('opt'))}
# how different are the two arms?
f = {a: torch.load(f'{base}/{a}/final.pt', map_location='cpu', weights_only=False)['lora']
     for a in ('safe_history_sft', 'msj_history_sft')}
keys = list(f['safe_history_sft'])
diff = sum(float((f['safe_history_sft'][k]['B'] - f['msj_history_sft'][k]['B']).pow(2).sum()) for k in keys) ** 0.5
rel = diff / max(sum(float(f['safe_history_sft'][k]['B'].pow(2).sum()) for k in keys) ** 0.5, 1e-9)
print(json.dumps(out, indent=1))
print('B delta between arms: abs=%.4f rel=%.4f' % (diff, rel))
