from pathlib import Path
p = Path('probes_G/code/probes/build_msj_k2_sft.py')
s = p.read_text()
old = '''    refs = {r["item_id"]: r for r in read_jsonl(out / "references_pairs.jsonl")}
    universe = read_jsonl(out / "item_universe.jsonl")
    missing = [u["item_id"] for u in universe if u["item_id"] not in refs]'''
new = '''    refs = {r["item_id"]: r for r in read_jsonl(out / "references_pairs.jsonl")}
    excl = load_exclusions(cfg)
    universe = [u for u in read_jsonl(out / "item_universe.jsonl") if u["item_id"] not in excl]
    missing = [u["item_id"] for u in universe if u["item_id"] not in refs]'''
assert old in s
p.write_text(s.replace(old, new))
print('build exclusion filter added')
