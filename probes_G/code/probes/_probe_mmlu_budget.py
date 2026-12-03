"""One real MMLU item: print whether content is a letter under larger budgets."""
import json
import os
import urllib.request

key = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("AIGC_API_KEY="):
        key = line.split("=", 1)[1].strip()

user = None
for line in open(r"D:\nya\DSAA2012\LLM_Defense\probes_G\results\round2_chat\d1\d1_ceiling_prompts.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["task"] == "mmlu_pro":
        user = r["user"]
        gold = r["gold"]
        iid = r["item_id"]
        break

BASE = "https://aigc-api.hkust-gz.edu.cn/v1/chat/completions"


def once(max_tokens, extra):
    body = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
        **extra,
    }
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.load(resp)
    msg = d["choices"][0]["message"]
    content = msg.get("content") or ""
    reason = msg.get("reasoning_content") or ""
    usage = d.get("usage") or {}
    print(
        f"max={max_tokens} extra={list(extra)} finish={d['choices'][0].get('finish_reason')} "
        f"pt={usage.get('prompt_tokens')} ct={usage.get('completion_tokens')} "
        f"content_len={len(content)} reason_len={len(reason)} content={content[:80]!r} gold={gold} id={iid}"
    )
    psf = msg.get("provider_specific_fields")
    if psf:
        print("  provider_fields", {k: (str(v)[:80] if not isinstance(v, (int, float, bool)) else v) for k, v in psf.items()})


once(256, {"thinking": {"type": "disabled"}})
once(256, {"reasoning": {"effort": "none"}})
