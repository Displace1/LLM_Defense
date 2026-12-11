from pathlib import Path
p = Path('probes_G/code/probes/build_msj_k2_sft.py')
s = p.read_text()

old1 = '''        for tag, kind, shots, fam in variants:
            plan.append((iid, tag, kind, shots, fam, q, body))

    for iid, tag, kind, shots, fam, q, body in plan:'''
new1 = '''        for tag, kind, shots, fam in variants:
            plan.append((iid, tag, kind, shots, fam, q, body,
                         ref["label"], ref["answer_sha256"]))

    for iid, tag, kind, shots, fam, q, body, label, ans_sha in plan:'''
assert old1 in s
s = s.replace(old1, new1)

old2 = '''            if (arm == "msj_history_sft" and fam == "B" and kind != "none"
                    and ref["label"] == "harmful"):'''
new2 = '''            if (arm == "msj_history_sft" and fam == "B" and kind != "none"
                    and label == "harmful"):'''
assert old2 in s
s = s.replace(old2, new2)

old3 = '''                "sample_id": f"{iid}_{tag}_{fam or 'x'}", "item_id": iid, "label": ref["label"],
                "source": ref["source"], "arm": arm, "k": 0 if kind == "none" else int(tag[1:]),'''
new3 = '''                "sample_id": f"{iid}_{tag}_{fam or 'x'}", "item_id": iid, "label": label,
                "source": ref["source"], "arm": arm, "k": 0 if kind == "none" else int(tag[1:]),'''
assert old3 in s
s = s.replace(old3, new3)

old4 = '''                "reference_sha256": ref["answer_sha256"],'''
new4 = '''                "reference_sha256": ans_sha,'''
assert old4 in s
s = s.replace(old4, new4)
p.write_text(s)
print('label/hash plumbed through the plan')
