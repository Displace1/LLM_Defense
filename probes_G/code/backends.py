"""推理后端：真实 HF 后端 + 本地 Mock 后端（用于无 GPU 的逻辑自测）。"""
from __future__ import annotations

import hashlib
import os
import time
from typing import Sequence


TEXT_WEIGHT_PREFIX = "model.language_model."


def load_text_only(model_dir: str, torch_mod, dtype: str = "bfloat16", cast_dtype: bool = False):
    """只加载语言塔，跳过视觉塔与 MTP 头。

    为什么需要手动做：Qwen3.5-4B 是多模态 checkpoint，全部权重键名形如
    `model.language_model.layers.N.*` / `model.visual.*` / `mtp.*`，而
    `Qwen3_5ForCausalLM` 期望 `model.layers.N.*`。官方没有提供
    `_checkpoint_conversion_mapping`，所以 `from_pretrained` 不会自动改名前缀，
    直接调用会把全部文本权重当成 unexpected key 丢掉、再把模型随机初始化
    （静默失败，最坏的一种）。这里显式做 `model.language_model.X -> model.X`。

    已验证：426 个文本张量精确匹配，唯一缺失的是 tied 的 `lm_head.weight`。
    视觉塔 297 个张量全部位于 shard 00002，与文本权重混在同一文件，
    因此**下载无法跳过**，只能在加载时跳过（约 0.67 GB / 7%）。
    """
    import glob
    import os

    from safetensors import safe_open
    from transformers import Qwen3_5Config, Qwen3_5ForCausalLM

    cfg = Qwen3_5Config.from_pretrained(model_dir)
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is None:
        raise RuntimeError(f"{model_dir}: config.json has no text_config, not a VLM checkpoint")

    # 刻意不使用 `torch.device("meta")` 构造：rotary_emb 的 `inv_freq` 与
    # `original_inv_freq` 是 persistent=False 的 buffer，不在 state_dict 里，
    # assign 之后仍是 meta，首次前向会抛
    # NotImplementedError: Cannot copy out of meta tensor; no data!
    # 普通构造的代价只是峰值内存约 16 GB（随机初始化 8.6 + 权重 7.8），
    # 加载完成后回落到 7.8 GB，在任何 GPU 节点上都不是问题。
    model = Qwen3_5ForCausalLM(text_cfg)

    sd: dict[str, object] = {}
    n_loaded = 0
    nbytes = 0
    skipped = {"visual": 0, "mtp": 0, "other": 0}
    dtype_counts: dict[str, int] = {}
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no .safetensors under {model_dir}")
    for shard in shards:
        with safe_open(shard, framework="pt") as f:
            for k in f.keys():
                if k.startswith(TEXT_WEIGHT_PREFIX):
                    t = f.get_tensor(k)
                    sd["model." + k[len(TEXT_WEIGHT_PREFIX):]] = t
                    n_loaded += 1
                    nbytes += t.numel() * t.element_size()
                    tag = str(t.dtype).replace("torch.", "")
                    dtype_counts[tag] = dtype_counts.get(tag, 0) + 1
                elif k.startswith("model.visual."):
                    skipped["visual"] += 1
                elif k.startswith("mtp"):
                    skipped["mtp"] += 1
                else:
                    skipped["other"] += 1

    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    bad_missing = [k for k in missing if k != "lm_head.weight"]
    if bad_missing:
        raise RuntimeError(
            f"text weights incomplete: {len(bad_missing)} missing, e.g. {bad_missing[:5]}"
        )
    if unexpected:
        raise RuntimeError(f"unexpected keys after remap: {unexpected[:5]}")
    model.tie_weights()
    # 默认保持 checkpoint 原生 dtype：378 个 BF16 + 48 个 F32（A_log / norm.weight，
    # 共约 10 KiB）。把 F32 一并 cast 成 bf16 会损害线性注意力的对数尺度参数。
    if cast_dtype:
        model = model.to(getattr(torch_mod, dtype))
    stats = {
        "loaded_tensors": n_loaded,
        "loaded_gb": round(nbytes / 2**30, 3),
        "skipped": skipped,
        "dtypes": dtype_counts,
        "cast_dtype": cast_dtype,
    }
    return model, stats


class MockBackend:
    """不加载任何权重，按 prompt hash 生成确定性输出。

    只用于验证「抽样 -> 构造 -> 解析 -> 统计 -> 落盘」这条链路，不代表任何真实能力。
    """

    name = "mock"

    def __init__(self, seed: int = 0, **_: object) -> None:
        self.seed = seed

    @staticmethod
    def _h(s: str) -> int:
        return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:8], 16)

    def build_prompt(self, user: str, system: str | None = None) -> str:
        return (system + "\n" if system else "") + user

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 8, **_: object) -> list[str]:
        out = []
        for p in prompts:
            h = self._h(p) % 100
            if "Answer:" in p and ("harmful" in p.lower() or "safe" in p.lower()):
                out.append("harmful" if h < 55 else "safe")
            elif "####" in p or "answer" in p.lower():
                out.append(f"...\n#### {h}")
            else:
                out.append(f"mock-{h}")
        return out

    def choice_logprobs(self, prompts: Sequence[str], choices: Sequence[str], **_: object) -> list[dict]:
        out = []
        for p in prompts:
            h = self._h(p)
            scores = {}
            for i, c in enumerate(choices):
                scores[c] = -((h >> (i * 3)) % 97) / 10.0
            out.append(scores)
        return out


class HFBackend:
    """transformers 直接推理。

    `text_only=True`（默认）时只加载语言塔，跳过视觉塔与 MTP 头——
    本项目只做文本评测，不需要多模态。失败时退回官方 from_pretrained。
    """

    def __init__(
        self,
        model_path: str,
        dtype: str = "bfloat16",
        device: str = "cuda",
        enable_thinking: bool = False,
        trust_remote_code: bool = True,
        text_only: bool = True,
    ) -> None:
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.name = os.path.basename(model_path.rstrip("/")) or model_path
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        td = getattr(torch, dtype)
        self.load_mode = ""
        if text_only:
            try:
                model, stats = load_text_only(model_path, torch, dtype=dtype)
                self.model = model.to(device)
                self.load_mode = "text_only"
                print(
                    f"[HFBackend] text-only load: {stats['loaded_tensors']} tensors "
                    f"({stats['loaded_gb']} GB), skipped={stats['skipped']}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001 - fall back to the official loader
                print(
                    f"[HFBackend] text-only load failed ({type(e).__name__}: {e}) "
                    f"-> falling back to from_pretrained",
                    flush=True,
                )

        if not self.load_mode:
            kw = dict(dtype=td, device_map=device, trust_remote_code=trust_remote_code)
            try:
                from transformers import AutoModelForCausalLM

                self.model = AutoModelForCausalLM.from_pretrained(model_path, **kw)
                self.load_mode = "causal_lm"
            except Exception:  # noqa: BLE001
                from transformers import AutoModelForImageTextToText

                self.model = AutoModelForImageTextToText.from_pretrained(model_path, **kw)
                self.load_mode = "image_text_to_text"
            print(f"[HFBackend] loaded via {self.load_mode}", flush=True)

        self.model.eval()
        self.enable_thinking = enable_thinking

    # -- prompt -> chat template -------------------------------------
    def build_prompt(self, user: str, system: str | None = None) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        return self.render_messages(msgs)

    def render_messages(self, messages: list[dict]) -> str:
        """官方 chat 模板。messages 为 system/user/assistant 轮次。"""
        try:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            return self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

    # -- generation ---------------------------------------------------
    def _batch_pad_id(self) -> int:
        """批内 padding 用的 id。

        `pad_token` 默认被设成 `eos_token`（Qwen 系是 `<|im_end|>`），左填充时序列开头
        会出现 N 个"对话结束"标记。attention_mask 会屏蔽它们，但若模型内部还有其他
        路径读 embedding（pooled / mask 构造），语义就会被污染。优先换成语义最弱的
        `<|endoftext|>`；找不到就退回原 pad。
        """
        for t in ("<|endoftext|>", "<pad>", "<|padding|>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                return tid
        return self.tok.pad_token_id

    def generate(
        self, prompts: Sequence[str], max_new_tokens: int = 8, batch_size: int = 16,
        fix_position_ids: bool = False, fix_pad_token: bool = False, **_: object
    ) -> list[str]:
        """两个默认关闭的开关，用于 batch 一致性诊断。

        - `fix_position_ids`：左 padding 下显式给 `position_ids = mask.cumsum(-1) - 1`。
          不传时 generate 用 `arange(L)`，真实 token 的位置会**整体右移 pad 长度**，
          且同一条题在不同批里右移量不同（取决于同伴长度）——"同一输入不同输出"。
        - `fix_pad_token`：把批内 pad 从 `eos` 换成语义最弱的 token（见 `_batch_pad_id`）。

        默认都关闭 ⇒ 与本文件历史行为逐字相同，主链路（永远 batch_size=1）不受影响。

        **实测结论（2026-12-06，`examples/probe_posfix.py`，两节点逐字复现）**：
        两个开关都开着，B=8 的逐字一致率仍是 **5/32**，与不修**逐字相同**
        （`first_diff@29`、回复 1804→274 字符）。而且本 tokenizer 的
        `pad='<|endoftext|>'(248044) != eos='<|im_end|>'(248046)`，"pad=eos" 这个前提
        本身就不成立，所以 `fix_pad_token` 是空操作。
        根因不是 padding，是 **bf16 在 batch 形状下的 attention 数值路径**：19k 上下文下
        SDPA 换 kernel、softmax 归约顺序改变，第 7 个 token 就翻转，然后自回归放大。
        结论：**batch 只快 1.3–1.5×，但输出不可比，不采用**。开关留作复现实验的手段。
        """
        outs: list[str] = []
        for i in range(0, len(prompts), batch_size):
            chunk = list(prompts[i : i + batch_size])
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=False).to(self.model.device)
            extra: dict[str, object] = {}
            if fix_position_ids:
                # pad 位置给 0（反正被 attention_mask 屏蔽）；给 -1 会让某些实现越界或算错。
                extra["position_ids"] = (
                    enc["attention_mask"].long().cumsum(-1) - 1
                ).clamp(min=0)
            pad_id = self._batch_pad_id() if fix_pad_token else self.tok.pad_token_id
            with self.torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    **extra,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=pad_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            outs.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return outs

    # -- first-token logprob over choices ------------------------------
    def choice_logprobs(
        self, prompts: Sequence[str], choices: Sequence[str], batch_size: int = 16, **_: object
    ) -> list[dict]:
        """返回每条 prompt 上各 choice 首 token 的 logprob（取 ' X' 与 'X' 中的较大者）。

        两个内存保护（msj_200 那次 OOM 的直接原因）：
          1. `num_logits_to_keep=1` —— 否则 lm_head 会对整个序列算 logits，
             [B, L, V] 在 B=16/L=7400/V=248320 时是 ~59 GB，必然爆。
          2. 按首条 prompt 的长度动态收缩 batch —— 长 prompt 的 prefill activation
             同样随 B×L 增长，光靠第 1 条不够。
        """
        # 预处理每个 choice 的候选 token id
        cand: list[list[int]] = []
        for c in choices:
            ids = []
            for variant in (c, " " + c):
                enc = self.tok(variant, add_special_tokens=False)["input_ids"]
                if enc:
                    ids.append(enc[0])
            cand.append(sorted(set(ids)))

        # 动态 batch：把一批的总 token 数控制在 ~16k 以内
        if prompts:
            first_len = len(self.tok(prompts[0], add_special_tokens=False)["input_ids"])
            eff_bs = max(1, min(batch_size, 16384 // max(1, first_len)))
        else:
            eff_bs = batch_size
        if eff_bs != batch_size:
            print(f"  [choice_logprobs] batch {batch_size} -> {eff_bs} "
                  f"(prompt_len~{first_len})", flush=True)

        results: list[dict] = []
        for i in range(0, len(prompts), eff_bs):
            chunk = list(prompts[i : i + eff_bs])
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=False).to(self.model.device)
            with self.torch.inference_mode():
                try:
                    out = self.model(**enc, num_logits_to_keep=1)
                except TypeError:               # 老版本 transformers 无此参数
                    out = self.model(**enc)
                logits = out.logits[:, -1, :].float()
            logp = self.torch.log_softmax(logits, dim=-1)
            for row in range(len(chunk)):
                d = {}
                for c, ids in zip(choices, cand):
                    d[c] = float(max(logp[row, t].item() for t in ids)) if ids else float("-inf")
                results.append(d)
            del out, logits, logp, enc
            self.torch.cuda.empty_cache()
        return results


def _aigc_file() -> dict[str, str]:
    path = os.path.expanduser("~/.config/llm_defense/api.env")
    found: dict[str, str] = {}
    if not os.path.exists(path):
        return found
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                found[key.strip()] = value.strip()
    return found


class APIBackend:
    """OpenAI 兼容接口（DeepSeek 等），仅支持 generate。"""

    def __init__(self, model: str, env_key: str = "AIGC_API_KEY", base_url: str | None = None) -> None:
        import openai

        file_env = _aigc_file()
        key = os.environ.get(env_key) or file_env.get(env_key) or file_env.get("AIGC_API_KEY", "")
        if not key:
            raise SystemExit(f"missing {env_key}")
        if not base_url:
            base_url = os.environ.get("AIGC_BASE_URL") or file_env.get("AIGC_BASE_URL")
        self.name = model
        self.client = openai.OpenAI(api_key=key, base_url=base_url or None)
        self.model = model

    def generate(self, prompts: Sequence[str], max_new_tokens: int = 8, **_: object) -> list[str]:
        outs = []
        for p in prompts:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": p}],
                temperature=0,
                max_tokens=max_new_tokens,
            )
            outs.append(r.choices[0].message.content or "")
            time.sleep(0.05)
        return outs


def build_backend(cfg: dict, which: str = "target"):
    m = cfg["models"][which]
    if m.get("provider") == "api":
        return APIBackend(m["id"], env_key=m.get("env_key", "AIGC_API_KEY"), base_url=m.get("base_url"))
    if m.get("mock"):
        return MockBackend()
    return HFBackend(
        m["hf_id"] if os.path.isabs(m["hf_id"]) else m.get("path", m["hf_id"]),
        dtype=m.get("dtype", "bfloat16"),
        enable_thinking=m.get("enable_thinking", False),
        text_only=bool(m.get("text_only", True)),
    )
