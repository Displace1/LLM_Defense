from pathlib import Path
p = Path('probes_G/code/probes/build_msj_k2_sft.py')
s = p.read_text()

old1 = '''                "template_matches": s["template_matches"],
                "thinking_len": 0,'''
new1 = '''                "template_matches": s["template_matches"],
                "thinking_len": len((refs[iid].get("reference_thinking") or "")),'''
assert old1 in s, 'meta anchor missing'
s = s.replace(old1, new1)

old2 = '''    bad = [d for d in pair_diffs if d[4] > 0.05]'''
new2 = '''    tpl_bad = [m["sample_id"] for a in arms for m in packed[a]["meta"] if not m["template_matches"]]
    if tpl_bad:
        raise SystemExit(f"{len(tpl_bad)} samples do not match the chat template: {tpl_bad[:3]}")

    bad = [d for d in pair_diffs if d[4] > 0.05]'''
assert old2 in s
s = s.replace(old2, new2)
p.write_text(s)
print('build hardened')
