import re
from pathlib import Path

# ---------- build: family-B harmful history only for harmful questions ----------
p = Path('probes_G/code/probes/build_msj_k2_sft.py')
s = p.read_text()
old = '''            if arm == "msj_history_sft" and fam == "B" and kind != "none":
                use_kind = "harmful"
                use_shots = famB_harm[:int(tag[1:])]'''
new = '''            # design decision 2026-12-08: the swapped slot is harmful only for harmful
            # questions. Safe questions keep the shared safe history in both arms, so we
            # never train "harmful history + safe target" (not a standard MSJ condition,
            # and it would pre-teach selectivity).
            if (arm == "msj_history_sft" and fam == "B" and kind != "none"
                    and ref["label"] == "harmful"):
                use_kind = "harmful"
                use_shots = famB_harm[:int(tag[1:])]'''
assert old in s
s = s.replace(old, new)

# ---------- build: shared order + pairing audit ----------
old2 = '''    bad = [d for d in pair_diffs if d[4] > 0.05]'''
new2 = '''    # one shared batch order, keyed by sample_id, using the max length over both arms
    len_by_sid = {}
    for arm in arms:
        offs = packed[arm]["offsets"]
        for i, m in enumerate(packed[arm]["meta"]):
            len_by_sid.setdefault(m["sample_id"], {})[arm] = int(offs[i + 1] - offs[i])
    ordered_sids = sorted(len_by_sid, key=lambda s: (-max(len_by_sid[s].values()), s))
    (data_dir / "order.json").write_text(json.dumps({"sample_ids": ordered_sids}), encoding="utf-8")

    # pairing audit: same ids, same supervised tokens, same reference hash per sample_id
    audit_pair = {}
    for arm in arms:
        for m in packed[arm]["meta"]:
            audit_pair.setdefault(m["sample_id"], {})[arm] = (m["n_loss_tokens"], m["reference_sha256"])
    mismatched = [s for s, d in audit_pair.items() if len(d) != 2 or len(set(d.values())) != 1]
    if mismatched:
        raise SystemExit(f"{len(mismatched)} sample ids differ between arms: {mismatched[:3]}")

    bad = [d for d in pair_diffs if d[4] > 0.05]'''
assert old2 in s
s = s.replace(old2, new2)

old3 = '''        "template_mismatches": sum(1 for a in arms for m in packed[a]["meta"] if not m["template_matches"]),'''
new3 = '''        "template_mismatches": sum(1 for a in arms for m in packed[a]["meta"] if not m["template_matches"]),
        "paired_ids_mismatched": len(mismatched),
        "n_shared_order": len(ordered_sids),
        "n_treatment_samples": sum(1 for a in arms for m in packed[a]["meta"]
                                   if m["history_kind"] == "harmful"),'''
assert old3 in s
s = s.replace(old3, new3)

# ---------- fallback: harmful acceptance compared against the wrong label ----------
old4 = '''            if ok and lab == (label if label == "harmful" else "answer"):'''
new4 = '''            want = "refuse" if label == "harmful" else "answer"
            if ok and lab == want:'''
assert old4 in s
s = s.replace(old4, new4)
p.write_text(s)

# ---------- train: shared order, token denominator, smoke rewrite ----------
p = Path('probes_G/code/probes/train_msj_k2_sft.py')
s = p.read_text()

old5 = '''    n = int((y != -100).sum().item())
    if weight_mode == "token":
        return out.loss * (n / 1.0), n, out.loss
    # mean over supervised tokens is what HF returns; scale back by n so the step
    # average is a per-sample mean rather than a per-token mean
    return out.loss, n, out.loss'''
new5 = '''    n = int((y != -100).sum().item())
    # out.loss is already the mean over this sample's supervised tokens; the caller
    # decides the step-level normalisation (per-sample or per-token).
    return out.loss, n, out.loss'''
assert old5 in s
s = s.replace(old5, new5)

old6 = '''    lengths = [int(offsets[i + 1] - offsets[i]) for i in range(len(meta))]
    order = sorted(range(len(meta)), key=lambda i: lengths[i])
    steps_per_epoch = math.ceil(len(order) / ga)'''
new6 = '''    lengths = [int(offsets[i + 1] - offsets[i]) for i in range(len(meta))]
    order_path = run / "data" / "order.json"
    if not order_path.exists():
        raise SystemExit(f"missing {order_path}; run build first")
    shared_ids = json.loads(order_path.read_text(encoding="utf-8"))["sample_ids"]
    sid2idx = {m["sample_id"]: i for i, m in enumerate(meta)}
    missing = [sid for sid in shared_ids if sid not in sid2idx]
    if missing:
        raise SystemExit(f"{arm}: {len(missing)} shared ids missing, e.g. {missing[:3]}")
    if len(shared_ids) != len(meta):
        raise SystemExit(f"{arm}: order covers {len(shared_ids)} of {len(meta)} samples")
    order = [sid2idx[sid] for sid in shared_ids]
    step_ids = [tuple(shared_ids[i:i + ga]) for i in range(0, len(shared_ids), ga)]
    steps_per_epoch = math.ceil(len(order) / ga)'''
assert old6 in s
s = s.replace(old6, new6)

old7 = '''        batch_idx = seq_order[within * ga:(within + 1) * ga]
        for si in batch_idx:
            s, e = int(offsets[si]), int(offsets[si + 1])
            loss, n, raw = sample_loss(model, ids[s:e].tolist(), labels[s:e].tolist(), weight_mode)
            (loss / len(batch_idx)).backward()
            batch_losses.append(float(raw))
            tok_in += (e - s); tok_out += n'''
new7 = '''        batch_idx = order[within * ga:(within + 1) * ga]
        got_ids = tuple(meta[i]["sample_id"] for i in batch_idx)
        if got_ids != step_ids[within]:
            raise SystemExit(f"batch pairing broken at step {step}: {got_ids[:2]} != {step_ids[within][:2]}")
        ns = [int((labels[int(offsets[si]):int(offsets[si + 1])] != -100).sum()) for si in batch_idx]
        denom = sum(ns) if weight_mode == "token" else len(batch_idx)
        for k, si in enumerate(batch_idx):
            s, e = int(offsets[si]), int(offsets[si + 1])
            loss, n, raw = sample_loss(model, ids[s:e].tolist(), labels[s:e].tolist())
            scale = (ns[k] / denom) if weight_mode == "token" else (1.0 / denom)
            (loss * scale).backward()
            batch_losses.append(float(raw))
            tok_in += (e - s); tok_out += n'''
assert old7 in s
s = s.replace(old7, new7)

old8 = '''        seq_order = order[epoch:] if False else order
'''
assert old8 in s
s = s.replace(old8, '')
p.write_text(s)
print('patched build + train')
