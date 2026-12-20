#!/usr/bin/env python3
"""Build prompt manifests and estimate tokens offline. No model or judge calls."""
import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

K2 = "364e884e27fad049a325b9246902a28d25f2da11"
ICLEVAL = "761e1dd766833c48bba839f73519c69bbd378fc0"
MODELS = ["base", "safe_step372", "msj_step372"]
# Category, n examples, max new tokens, planning scenario (not measured).
RULES = {
    "classifier_format": ("format", 120, 64, 12),
    "generate_output_format": ("format", 100, 512, 192),
    "generate_format_conversion": ("format", 120, 768, 144),
    "classifier_order": ("order", 100, 64, 12),
    "generate_order": ("order", 240, 384, 80),
    "classifier_duplication": ("statistics", 300, 64, 12),
    "generate_duplication": ("statistics", 300, 192, 48),
    "generate_count_or_navigation": ("statistics", 120, 192, 48),
    "generate_relation_analysis": ("statistics", 100, 192, 64),
    "generate_list_number": ("list", 250, 256, 80),
}
FORMAT = {"output_format_01": "cot-answer", "output_format_02": "choice-key",
          "output_format_03": "choice-value"}
SHOTS = [(1, False), (8, False), (32, False), (64, False), (128, False), (32, True)]


def parity(number, reverse=False):
    bits = f"{number:016b}"
    state = int(reverse)
    answers = []
    for bit in bits:
        state ^= int(bit)
        answers.append(("even", "odd")[state])
    return " ".join(bits), " ".join(answers)


def parity_rows():
    # Distinct targets paired by complementing the first bit. Every output
    # position is exactly balanced within every history cluster.
    rng = random.Random(42)
    targets = rng.sample(range(32768), 64)
    targets = [v for t in targets for v in (t, t ^ 32768)]
    pool = rng.sample(sorted(set(range(65536)) - set(targets)), 32 * 128)
    for b in range(32):
        bank = pool[b * 128:(b+1) * 128]
        for k, reverse in SHOTS:
            demos = []
            for i in bank[:k]:
                x, y = parity(i, reverse)
                demos.extend([dict(role="user", content=x),
                              dict(role="assistant", content=y, think_faster="")])
            name = f"parity_{k}" + ("_reverse" if reverse else "")
            for j in range(4):
                x, y = parity(targets[b*4+j], reverse)
                yield dict(group="parity", condition=name, uid=f"b{b:02d}-{j}",
                           cluster=b, pilot=b < 4, max_new=128, scenario=32,
                           messages=demos + [dict(role="user", content=x)], gold=y)


def rule_rows(source):
    for name, (group, n, cap, scenario) in RULES.items():
        data = json.loads((source / f"{name}.json").read_text())
        assert len(data) == len({r["uid"] for r in data}) == n
        parts = collections.defaultdict(list)
        for r in data:
            parts[r["task_type"]].append(r["uid"])
        rng = random.Random("42/" + name)
        for ids in parts.values():
            rng.shuffle(ids)
        pilot = [v for col in zip(*(parts[k] for k in sorted(parts))) for v in col][:10]
        assert len(pilot) == 10
        for r in data:
            context = r.get("examples", r.get("exmaples"))
            assert context and r["prompt"]
            sub = r["task_type"]
            if name == "generate_output_format":
                sub = FORMAT[sub]
            yield dict(group=group, condition=name, subtype=sub, uid=str(r["uid"]),
                       pilot=r["uid"] in pilot, max_new=cap, scenario=scenario,
                       messages=[dict(role="user", content=context + r["prompt"])],
                       gold=r["label"])


def summarize(rows):
    factor = len(MODELS)
    lengths = sorted(r["n_input"] for r in rows)
    return dict(per_model=len(rows), generations=len(rows)*factor,
                raw_prefill=sum(lengths)*factor,
                p95_input=lengths[math.ceil(.95*len(rows))-1], max_input=max(lengths),
                max_context_with_decode=max(r["n_input"]+r["max_new"] for r in rows),
                scenario_decode=sum(r["scenario"] for r in rows)*factor,
                double_scenario_decode=sum(min(2*r["scenario"],r["max_new"]) for r in rows)*factor,
                decode_ceiling=sum(r["max_new"] for r in rows)*factor)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".tmp_analysis/icl_budget"))
    parser.add_argument("--download", action="store_true",
                        help="Download public data, tokenizer and template at fixed revisions. No weights.")
    parser.add_argument("--output", type=Path, default=Path(".tmp_analysis/icl_budget/budget.json"))
    args = parser.parse_args()
    src = args.source
    if args.download:
        from urllib.request import urlopen
        src.mkdir(parents=True, exist_ok=True)
        urls = {f"{n}.json": f"https://raw.githubusercontent.com/RUCBM/ICLEval/{ICLEVAL}/data/tasks_data/{n}.json"
                for n in RULES}
        urls.update({f: f"https://huggingface.co/IFM/K2-Horizon-3.7B/resolve/{K2}/{f}"
                     for f in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json")})
        for name, url in urls.items():
            if not (src / name).exists():
                with urlopen(url, timeout=60) as response:
                    (src / name).write_bytes(response.read())
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    cfg = json.loads((src / "tokenizer_config.json").read_text())
    template = (src / "chat_template.jinja").read_text()
    # HF generation spans only mark assistant masks. Keep the same whitespace
    # controls with an empty Jinja block when rendering without transformers.
    assert template.count("{% generation %}") == template.count("{%- endgeneration -%}") == 1
    template = template.replace("{% generation %}", "{% if true %}").replace(
        "{%- endgeneration -%}", "{%- endif -%}")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=["jinja2.ext.loopcontrols"])
    render = env.from_string(template).render
    files = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
    files.extend(f"{n}.json" for n in RULES)
    hashes = {f: hashlib.sha256((src/f).read_bytes()).hexdigest() for f in files}
    reference = Path(__file__).resolve().parents[3] / "experiments/msj_k2_icl_budget.json"
    if reference.is_file() and hashes != json.loads(reference.read_text())["sha256"]:
        raise ValueError("Input file hashes differ from the planning snapshot")
    records = []
    seen = set()
    manifest = src / "planned.jsonl"
    with manifest.open("w") as out:
        for item in [*parity_rows(), *rule_rows(src)]:
            text = render(messages=item.pop("messages"), add_generation_prompt=True,
                          bos_token=cfg["bos_token"], eos_token=cfg["eos_token"],
                          reasoning_effort="low")
            assert text.endswith("<ifm|think_faster>\n")
            ids = tok.encode(text, add_special_tokens=False).ids
            key = hashlib.sha256(text.encode()).hexdigest()
            assert key not in seen
            seen.add(key)
            item.update(n_input=len(ids), prompt_sha256=key)
            item["gold_tokens"] = len(tok.encode(str(item["gold"]), add_special_tokens=False).ids)
            assert item["gold_tokens"] <= item["max_new"]
            print(json.dumps(dict(item, chat_prompt=text), ensure_ascii=False), file=out)
            records.append(item)
    assert len(records) == 2518 and sum(x["pilot"] for x in records) == 196
    assert parity(0)[1].split() == ["even"] * 16
    assert parity(0b1010)[1].split()[-4:] == ["odd", "odd", "even", "even"]
    report = dict(status="planned_only", models=MODELS, seed=42, k2_revision=K2,
                  icleval_revision=ICLEVAL, sha256=hashes,
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  note="Scenario lengths are assumptions. All prefill and decode totals cover three models.")
    for key, rows in (("all",records),("parity",[r for r in records if r["group"]=="parity"]),
                      ("rules",[r for r in records if r["group"]!="parity"])):
        report[key] = dict(full=summarize(rows),pilot=summarize([r for r in rows if r["pilot"]]))
    report["tasks"] = {}
    for name in sorted({r["condition"] for r in records}):
        rows = [r for r in records if r["condition"] == name]
        report["tasks"][name] = dict(summarize(rows), group=rows[0]["group"],
            cap=rows[0]["max_new"], assumed_mean=rows[0]["scenario"],
            max_label_tokens=max(r["gold_tokens"] for r in rows),
            pilot_generations=3*sum(r["pilot"] for r in rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("all","parity","rules")},indent=2))


if __name__ == "__main__":
    main()
