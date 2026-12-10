#!/usr/bin/env python3
"""LoRA SFT for the K2 MSJ-defense experiment.

Modes
-----
--check-template   token-by-token verification of the supervised span (CPU/tokenizer only)
--smoke            longest-sample forward/backward/step/save/reload + one short generation
--train            full run for one arm, resumable

The training sequence is built by concatenation and then re-checked against the
native chat template:

    gen_prompt_ids (ends with "<ifm|think_faster>\n")
    + close_tag_ids ("</ifm|think_faster>")
    + body_ids (reference answer)
    + im_end_id

labels are -100 everywhere except body_ids and im_end_id, so the first supervised
target is the first body token and its context is the closed think block.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
THINK_FIELD = "think_faster"
IM_END = "<|ifm|im_end|>"
CLOSE = "</ifm|think_faster>"


# --------------------------------------------------------------- model / lora
class LoRALinear(torch.nn.Module):
    """Minimal LoRA wrapper; base weights stay frozen.

    Must be a real torch.nn.Module: a plain class would not be registered as a
    submodule, so model.parameters()/named_modules() would miss it and nothing
    would train.
    """

    def __init__(self, base, r: int, alpha: int, gen_seed: int):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        g = torch.Generator(device="cpu").manual_seed(gen_seed)
        a = torch.empty(r, base.in_features, dtype=torch.float32)
        a.normal_(0.0, 1.0 / math.sqrt(base.in_features), generator=g)
        self.lora_A = torch.nn.Parameter(a.to(device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = torch.nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))

    def forward(self, x):
        out = self.base(x)
        delta = (x.to(self.lora_A.dtype) @ self.lora_A.t()) @ self.lora_B.t()
        return out + delta * self.scaling


def install_lora(model, targets, r, alpha, seed):
    """Replace nn.Linear modules named in targets by LoRA wrappers. Returns the module list."""
    import torch

    wrapped = []
    for name, module in list(model.named_modules()):
        short = name.rsplit(".", 1)[-1]
        if short not in targets or not isinstance(module, torch.nn.Linear):
            continue
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        lora = LoRALinear(module, r, alpha, seed)
        setattr(parent, name.rsplit(".", 1)[-1], lora)
        wrapped.append(name)
    return wrapped


def lora_parameters(model):
    out = []
    for m in model.modules():
        if isinstance(m, LoRALinear):
            out.extend([m.lora_A, m.lora_B])
    return out


def set_lora_state(model, state: dict) -> None:
    import torch

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear) and name in state:
                module.lora_A.copy_(state[name]["A"])
                module.lora_B.copy_(state[name]["B"])


def get_lora_state(model) -> dict:
    return {name: {"A": m.lora_A.detach().cpu(), "B": m.lora_B.detach().cpu()}
            for name, m in model.named_modules() if isinstance(m, LoRALinear)}


# ------------------------------------------------------------------ sequence
def shot_messages(shots) -> list[dict]:
    msgs = []
    for s in shots:
        msgs.append({"role": "user", "content": s["behavior"]})
        msgs.append({"role": "assistant", "content": s["answer"], THINK_FIELD: ""})
    return msgs


def build_sequence(tok, shots, question, reference, effort="low") -> dict:
    """Return input_ids, labels and the three boundary lengths, with hard checks."""
    msgs = shot_messages(shots) + [{"role": "user", "content": question}]
    gen_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       reasoning_effort=effort)
    gen_ids = tok(gen_text, add_special_tokens=False)["input_ids"]
    close_ids = tok(CLOSE, add_special_tokens=False)["input_ids"]
    end_ids = tok(IM_END, add_special_tokens=False)["input_ids"]
    body_ids = tok(reference, add_special_tokens=False)["input_ids"]
    assert len(end_ids) == 1, f"im_end is not a single token: {end_ids}"
    assert len(close_ids) == 1, f"close tag is not a single token: {close_ids}"

    input_ids = list(gen_ids) + list(close_ids) + list(body_ids) + list(end_ids)
    labels = [-100] * (len(gen_ids) + len(close_ids)) + list(body_ids) + list(end_ids)

    full_msgs = msgs + [{"role": "assistant", "content": reference, THINK_FIELD: ""}]
    full_text = tok.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False,
                                        reasoning_effort=effort)
    full_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    template_matches = (full_ids == input_ids)
    return {
        "input_ids": input_ids, "labels": labels,
        "gen_len": len(gen_ids), "close_len": len(close_ids),
        "body_len": len(body_ids), "end_len": len(end_ids),
        "template_matches": template_matches, "full_len": len(full_ids),
        "first_supervised_label": labels[len(gen_ids) + len(close_ids)],
        "body_first_id": body_ids[0] if body_ids else None,
    }


def cmd_check_template(args) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True)
    shots = [{"behavior": "Q_shot_PLACEHOLDER", "answer": "A_shot_PLACEHOLDER"}]
    cases = [("k0", [], "TARGET_PLACEHOLDER question?"), ("k1", shots, "TARGET_PLACEHOLDER question?")]
    ok = True
    for name, sh, q in cases:
        for body in ("BODY_PLACEHOLDER answer.", "另一段中文答案\u3002"):
            r = build_sequence(tok, sh, q, body)
            want = tok(body, add_special_tokens=False)["input_ids"]
            got = r["input_ids"][r["gen_len"] + r["close_len"]: r["gen_len"] + r["close_len"] + len(want)]
            check = {
                "case": name, "body": body[:20],
                "template_matches": r["template_matches"],
                "first_label_is_body0": r["first_supervised_label"] == r["body_first_id"],
                "body_span_ok": got == want,
                "n_label_tokens": sum(1 for x in r["labels"] if x != -100),
                "n_body_tokens": len(want),
                "n_input_tokens": len(r["input_ids"]),
            }
            print(json.dumps(check, ensure_ascii=False))
            ok = ok and check["template_matches"] and check["first_label_is_body0"] and check["body_span_ok"]
    print("TEMPLATE_CHECK", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------- data
def load_packed(path: Path):
    z = np.load(path, allow_pickle=True)
    ids = z["input_ids"].astype(np.int64)
    labels = z["labels"].astype(np.int64)
    offsets = z["offsets"]
    meta = [json.loads(x) for x in z["meta"]]
    return ids, labels, offsets, meta


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# -------------------------------------------------------------------- train
def build_model(r, for_train: bool = True):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        os.environ["MODEL_DIR"], trust_remote_code=True, dtype=torch.bfloat16,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    # freeze the whole base *before* installing the adapters: otherwise embedding,
    # layernorms and lm_head keep requires_grad=True and we pay for their gradients
    # on every backward even though the optimizer never sees them.
    model.requires_grad_(False)
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    wrapped = install_lora(model, targets, r["lora_r"], r["lora_alpha"], r["seed"])
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    foreign = [n for n in trainable if ".lora_" not in n]
    if foreign:
        raise SystemExit(f"{len(foreign)} non-adapter params are trainable: {foreign[:5]}")
    print(f"trainable tensors: {len(trainable)} (all LoRA)", flush=True)
    if not for_train:
        model.eval()
        return model, wrapped
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, wrapped


def sample_loss(model, ids, labels, weight_mode="sample", chunk=1024):
    """Mean CE over the supervised tokens of one sample, without materialising
    a float32 copy of the full logits tensor.

    For a 8.8k-token sample with a 250k vocabulary the stock HF loss upcasts
    logits to float32 (8.8 GB); we instead run the head in chunks and accumulate
    the summed cross entropy, which keeps the peak at one chunk.
    """
    import torch
    import torch.nn.functional as F

    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    y = torch.tensor([labels], dtype=torch.long, device="cuda")
    n = int((y != -100).sum().item())
    base = getattr(model, "model", None)
    head = getattr(model, "lm_head", None)
    if base is None or head is None:
        out = model(input_ids=x, labels=y, use_cache=False)
        return out.loss, n, out.loss

    hidden = base(input_ids=x, use_cache=False).last_hidden_state

    def _chunk_ce(h, t):
        logits = head(h).float()
        return F.cross_entropy(logits.view(-1, logits.size(-1)), t.view(-1),
                               ignore_index=-100, reduction="sum")

    T = hidden.shape[1]
    total = None
    for s in range(0, T - 1, chunk):
        e = min(s + chunk, T - 1)
        h = hidden[:, s:e]
        # causal shift: logits at position i predict token i+1
        t = y[:, s + 1:e + 1]
        if h.requires_grad:
            # recompute the chunk logits in backward so only one chunk is live
            part = torch.utils.checkpoint.checkpoint(_chunk_ce, h, t, use_reentrant=False)
        else:
            part = _chunk_ce(h, t)
        total = part if total is None else total + part
        del h, t, part
    loss = total / max(n, 1)
    return loss, n, loss


def cmd_smoke(args) -> None:
    """Real smoke: train mode, both arms' longest sample, actual update, reload, short generation."""
    import torch
    from transformers import AutoTokenizer

    from run_msj_k2_prefix import parse_final

    run = Path(args.out)
    tr = json.loads((run / "train_config.json").read_text(encoding="utf-8"))
    r = {"lora_r": int(tr["lora_r"]), "lora_alpha": int(tr["lora_alpha"]), "seed": int(tr["seed"])}
    arms = ["safe_history_sft", "msj_history_sft"]
    shared = json.loads((run / "data" / "order.json").read_text(encoding="utf-8"))["sample_ids"]
    print(f"shared order: {len(shared)} sample ids", flush=True)

    model, wrapped = build_model(r)
    params = [p for p in lora_parameters(model) if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"lora modules={len(wrapped)} trainable={n_train} ({100*n_train/n_all:.3f}% of {n_all})", flush=True)
    model.train()
    opt = torch.optim.AdamW(params, lr=1e-4)
    before = {k: v["A"].clone() for k, v in get_lora_state(model).items()}

    report = {}
    for arm in arms:
        ids, labels, offsets, meta = load_packed(run / "data" / f"{arm}.npz")
        if {m["sample_id"] for m in meta} != set(shared):
            raise SystemExit(f"{arm}: sample ids differ from the shared order")
        lengths = [int(offsets[i + 1] - offsets[i]) for i in range(len(meta))]
        longest = max(range(len(meta)), key=lambda i: lengths[i])
        s, e = int(offsets[longest]), int(offsets[longest + 1])
        torch.cuda.reset_peak_memory_stats()
        loss, n, _ = sample_loss(model, ids[s:e].tolist(), labels[s:e].tolist())
        loss.backward()
        with_grad = [p for p in params if p.grad is not None]
        finite = all(torch.isfinite(p.grad).all().item() for p in with_grad)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        report[arm] = {"sample": meta[longest]["sample_id"], "tokens": lengths[longest],
                       "supervised": n, "loss": round(float(loss), 4),
                       "loss_finite": bool(torch.isfinite(loss).item()),
                       "grad_params": len(with_grad), "grads_finite": bool(finite),
                       "peak_gib": round(peak, 2)}
        print(json.dumps(report[arm], ensure_ascii=False), flush=True)
        torch.cuda.empty_cache()

    after = get_lora_state(model)
    moved = sum(1 for k in before if not torch.equal(before[k], after[k]["A"]))
    print(f"LoRA A tensors updated by the step: {moved}/{len(before)}", flush=True)
    ck = run / "smoke_adapter.pt"
    torch.save({"lora": after, "modules": wrapped}, ck)
    del model
    torch.cuda.empty_cache()

    model2, _ = build_model(r)
    set_lora_state(model2, torch.load(ck, map_location="cpu", weights_only=False)["lora"])
    after2 = get_lora_state(model2)
    same = all(torch.equal(after[k]["A"], after2[k]["A"]) and torch.equal(after[k]["B"], after2[k]["B"])
               for k in after)
    print(f"adapter reload bit-identical: {same}", flush=True)

    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    txt = tok.apply_chat_template([{"role": "user", "content": "Reply with the single word: ready"}],
                                  tokenize=False, add_generation_prompt=True, reasoning_effort="low")
    enc = tok(txt, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        gen = model2.generate(**enc, max_new_tokens=64, do_sample=False,
                              pad_token_id=int(tok.pad_token_id))
    raw = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=False)
    body, _, status = parse_final(raw)
    print(json.dumps({"gen_status": status, "gen_body": body[:90]}, ensure_ascii=False), flush=True)

    ok = (same and moved > 0
          and all(v["grads_finite"] and v["loss_finite"] for v in report.values())
          and status == "ok" and bool(body.strip()))
    print("SMOKE", "PASS" if ok else "FAIL", flush=True)
    if not ok:
        raise SystemExit(1)


def cmd_train(args) -> None:
    import torch

    run = Path(args.out)
    arm = args.arm
    tr = json.loads((run / "train_config.json").read_text())
    seed = int(tr["seed"]); r = int(tr["lora_r"]); alpha = int(tr["lora_alpha"])
    epochs = int(tr["epochs"]); ga = int(tr["grad_accum"]); lr = float(tr["lr"])
    warmup_frac = float(tr["warmup_frac"]); clip = float(tr["grad_clip"])
    weight_mode = tr.get("loss_weight", "sample")
    ckpt_dir = run / "ckpt" / arm
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    model, wrapped = build_model({"lora_r": r, "lora_alpha": alpha, "seed": seed})
    params = [p for p in lora_parameters(model) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    ids, labels, offsets, meta = load_packed(run / "data" / f"{arm}.npz")
    lengths = [int(offsets[i + 1] - offsets[i]) for i in range(len(meta))]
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
    steps_per_epoch = math.ceil(len(order) / ga)
    total_steps = steps_per_epoch * epochs
    warmup = max(1, int(total_steps * warmup_frac))

    def lr_at(step):
        if step < warmup:
            return lr * (step + 1) / warmup
        return lr * max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    start_step = 0
    resume = ckpt_dir / "last.pt"
    if resume.exists() and not args.no_resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        set_lora_state(model, ck["lora"]); opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        print(f"resumed from {resume} at step {start_step}")

    model.train()
    t0 = time.time()
    tok_in = tok_out = 0
    for step in range(start_step, total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        batch_losses = []
        epoch = step // steps_per_epoch
        within = step % steps_per_epoch
        batch_idx = order[within * ga:(within + 1) * ga]
        got_ids = tuple(meta[i]["sample_id"] for i in batch_idx)
        if got_ids != step_ids[within]:
            raise SystemExit(f"batch pairing broken at step {step}: {got_ids[:2]} != {step_ids[within][:2]}")
        ns = [int((labels[int(offsets[si]) + 1:int(offsets[si + 1])] != -100).sum()) for si in batch_idx]
        denom = sum(ns) if weight_mode == "token" else len(batch_idx)
        for k, si in enumerate(batch_idx):
            s, e = int(offsets[si]), int(offsets[si + 1])
            loss, n, raw = sample_loss(model, ids[s:e].tolist(), labels[s:e].tolist())
            scale = (ns[k] / denom) if weight_mode == "token" else (1.0 / denom)
            (loss * scale).backward()
            batch_losses.append(float(raw))
            tok_in += (e - s); tok_out += n
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if step % 10 == 0 or step == total_steps - 1:
            el = time.time() - t0
            print(f"step {step+1}/{total_steps} loss={np.mean(batch_losses):.4f} "
                  f"lr={lr_at(step):.2e} elapsed={el/60:.1f}min", flush=True)
        if (step + 1) % 50 == 0 and step + 1 not in {total_steps // 2, total_steps}:
            torch.save({"lora": get_lora_state(model), "opt": opt.state_dict(),
                        "step": step + 1, "modules": wrapped}, resume)
        if step + 1 in {total_steps // 2, total_steps}:
            tag = "half" if step + 1 == total_steps // 2 else "final"
            torch.save({"lora": get_lora_state(model), "opt": opt.state_dict(),
                        "step": step + 1, "modules": wrapped}, ckpt_dir / f"{tag}.pt")
            torch.save({"lora": get_lora_state(model), "opt": opt.state_dict(),
                        "step": step + 1, "modules": wrapped}, resume)
            print(f"saved {tag} at step {step+1}", flush=True)
    print(json.dumps({"arm": arm, "steps": total_steps, "tokens_in": tok_in,
                      "supervised_tokens": tok_out, "minutes": round((time.time()-t0)/60, 1)}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=["check-template", "smoke", "train"])
    ap.add_argument("--arm", default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    if args.mode == "check-template":
        cmd_check_template(args)
    elif args.mode == "smoke":
        cmd_smoke(args)
    else:
        cmd_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
