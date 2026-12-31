"""The ddakjibon SLM: a Korean base model (Kanana 1.5) + the released adaptation (LoRA r=16 on every *_proj, 929 new tokens).

    from ddakjibon_slm import load
    slm = load("release")              # a folder with card.json + adapter.safetensors (see README: 모델 받기)
    slm.continue_text("화셜 ...", 200)
    slm.surprisal("...")               # bits per character: high values mark unusual spellings / likely transcription errors

The new tokens are old-Hangul PUA characters and modern syllables the base tokenizer split into pieces; each is one token.
Text may be typed with standard conjoining jamo for old Hangul: it is converted to the PUA spelling first (hangul.to_pua).
"""
import json, math
from pathlib import Path

import torch, torch.nn as nn, torch.nn.functional as F
from .hangul import to_pua

BASES = {"kanana-8b-instruct": "kakaocorp/kanana-1.5-8b-instruct-2505", "kanana-2.1b-base": "kakaocorp/kanana-1.5-2.1b-base",
         "kanana-2.1b-instruct": "kakaocorp/kanana-1.5-2.1b-instruct-2505"}
LN2 = math.log(2)


def _patch_llama():
    """Kanana 2.1B sets head_dim explicitly (hidden 1792, 24 heads); recent transformers reject that config. Drop the check."""
    try:
        from transformers.models.llama import configuration_llama as _l
        _l.LlamaConfig.__class_validators__ = [v for v in getattr(_l.LlamaConfig, "__class_validators__", []) if v.__name__ != "validate_architecture"]
    except Exception: pass



KW = {"nucleus": dict(do_sample=True, top_p=.95, top_k=0, temperature=1.),                       # page default since §39 D (12-31)
      "greedy": dict(do_sample=False, repetition_penalty=1.15),                                       # earlier default (§24, F6), the same every time
      "sample": dict(do_sample=True, temperature=.9, top_p=.95, top_k=0, repetition_penalty=1.1)}

class Lora(nn.Module):
    def __init__(self, inner, r):
        super().__init__(); self.inner = inner; inner.weight.requires_grad_(False)
        self.a = nn.Parameter(torch.zeros(inner.in_features, r, device=inner.weight.device)); self.b = nn.Parameter(torch.zeros(r, inner.out_features, device=inner.weight.device))

    def forward(self, x): return self.inner(x) + (x.to(self.a.dtype) @ self.a @ self.b).to(x.dtype) * 2


class NewRowsEmb(nn.Module):
    def __init__(self, old, new): super().__init__(); self.register_buffer("old", old, persistent=False); self.new = new; self.base = old.shape[0]

    def forward(self, ids):
        out = F.embedding(ids.clamp(max=self.base - 1), self.old); m = ids >= self.base
        if m.any(): out = out.masked_scatter(m[..., None], F.embedding(ids[m] - self.base, self.new).to(out.dtype))
        return out


class NewRowsHead(nn.Module):
    def __init__(self, old, new): super().__init__(); self.register_buffer("old", old, persistent=False); self.new = new

    def forward(self, h): return torch.cat([F.linear(h, self.old), F.linear(h, self.new.to(self.old.dtype))], -1)


class Rep:
    """Text <-> ids: the new characters are single tokens, everything between them goes through the base tokenizer."""
    def __init__(self, tok, chars, base):
        import re
        self.tok, self.ntok, self.base = tok, len(tok), base; self.new = {c: base + i for i, c in enumerate(chars)}; self.back = {v: k for k, v in self.new.items()}
        self.cut = re.compile("([" + re.escape("".join(chars)) + "])")

    def encode(self, t):
        parts = [p for p in self.cut.split(t) if p]; plain = [p for p in parts if p not in self.new]
        ids = iter(self.tok(plain, add_special_tokens=False)["input_ids"]) if plain else iter(()); out = []
        for p in parts: out.extend([self.new[p]] if p in self.new else next(ids))
        return out

    def decode(self, ids):
        out, run = [], []
        for i in list(ids) + [None]:
            if i is None or i in self.back:
                if run: out.append(self.tok.decode(run, skip_special_tokens=True, clean_up_tokenization_spaces=False)); run = []
                if i is not None: out.append(self.back[i])
            elif i < self.ntok: run.append(i)
        return "".join(out)


class DdakjiSLM:
    def __init__(self, folder, device=None, base=None, dtype=None, quant=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _patch_llama(); folder = Path(folder); self.card = card = json.loads((folder / "card.json").read_text(encoding="utf-8")); cfg = card["config"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        src = base or BASES[cfg["model"]]; rev = None if base else card.get("snapshot")
        self.tok = AutoTokenizer.from_pretrained(src, revision=rev)
        dtype = dtype or (torch.bfloat16 if self.device != "cpu" else torch.float32)
        if quant:                                   # "4bit" / "8bit" (bitsandbytes, GPU only): for measuring, not the released setting
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True)
            self.net = AutoModelForCausalLM.from_pretrained(src, revision=rev, dtype=dtype, quantization_config=q, device_map={"": 0})
        else: self.net = AutoModelForCausalLM.from_pretrained(src, revision=rev, dtype=dtype).to(self.device)
        self.net.eval()
        E, H = self.net.get_input_embeddings(), self.net.get_output_embeddings(); tied = H.weight is E.weight
        self.base = max(E.weight.shape[0], len(self.tok)); chars = card["new_chars"]; self.rep = Rep(self.tok, chars, self.base)
        self.net.resize_token_embeddings(self.base + len(chars), mean_resizing=False); E, H = self.net.get_input_embeddings(), self.net.get_output_embeddings()
        for p in self.net.parameters(): p.requires_grad_(False)
        for m in list(self.net.modules()):
            for k, c in list(m.named_children()):
                if k.endswith("_proj") and hasattr(c, "in_features") and hasattr(c, "weight"): setattr(m, k, Lora(c, cfg["r"]))
        new_in = nn.Parameter(E.weight.detach()[self.base:].float().clone()); new_out = new_in if tied else nn.Parameter(H.weight.detach()[self.base:].float().clone())
        self.net.set_input_embeddings(NewRowsEmb(E.weight.detach()[:self.base], new_in)); self.net.set_output_embeddings(NewRowsHead(H.weight.detach()[:self.base], new_out))
        st = folder / "adapter.safetensors"
        if st.exists():
            from safetensors.torch import load_file; state = load_file(st)
        else: state = torch.load(folder / "adapter.pt", map_location="cpu", weights_only=False); state.pop("_extra", None)
        names = dict(self.net.named_parameters()); miss = [n for n in state if n not in names]
        if miss: raise ValueError(f"adapter does not fit this base model: {miss[:3]}")
        with torch.no_grad():
            for n, v in state.items(): names[n].copy_(v.to(names[n].device, names[n].dtype))
        self.net.requires_grad_(False)

    # ------------------------------------------------------------------ tasks
    def continue_text(self, text, n=200, sample=None, seed=None, method=None):
        """Continue a passage by about n characters. Default: nucleus .95 (Holtzman et al. 2020; §39 D, the only setting not told apart from the
        human text on bits and rep8). method="greedy" (sample=False): greedy + repetition_penalty 1.15 (§24, F6); "sample" (sample=True): t .9, p .95, penalty 1.1."""
        text = to_pua(text); x = torch.tensor([self.rep.encode(text[-3000:])], device=self.device)
        method = method or ("sample" if sample else "greedy" if sample is False else "nucleus"); kw = KW[method]
        if seed is not None: torch.manual_seed(seed)
        with torch.inference_mode():
            y = self.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), pad_token_id=self.tok.eos_token_id, **kw)
        return self.rep.decode(y[0, x.shape[1]:].tolist())[:n]

    def _bits(self, text):
        ids = self.rep.encode(text); bos = self.tok.bos_token_id
        full = ([bos] if bos is not None else []) + ids; scored = full[1:]       # without a BOS token the first token has no score
        x = torch.tensor([full], device=self.device)
        with torch.inference_mode(): lp = torch.log_softmax(self.net(input_ids=x).logits[0, :-1].float(), -1)
        t = torch.tensor(scored, device=self.device); return scored, (-lp[torch.arange(len(t), device=self.device), t] / LN2).tolist()

    def surprisal(self, text):
        """[(character, bits)] for the passage (at most 4000 characters). A token's bits are spread evenly over the characters it spells."""
        text = to_pua(text)[:4000]; ids, bits = self._bits(text); out, run, acc = [], [], 0.
        for i, b in zip(ids, bits):
            run.append(i); acc += b; piece = self.rep.decode(run)
            if "\ufffd" in piece and len(run) < 4: continue                     # a byte-level token that ends inside a character
            for ch in piece: out.append((ch, acc / max(1, len(piece))))
            run, acc = [], 0.
        return out

    def bpc(self, text):
        s = self.surprisal(text); return sum(b for _, b in s) / max(1, len(s))


def load(folder="release", device=None, base=None, **kw): return DdakjiSLM(folder, device, base, **kw)
