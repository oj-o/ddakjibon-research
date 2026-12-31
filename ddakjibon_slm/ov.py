"""The same SLM served by OpenVINO on the CPU (EXPERIMENT_SLM.md §41): the adapter merged into the base model, exported to OpenVINO IR
with 8-bit weights (NNCF). The only runtime that met the pre-registered bar on the 8B: scoring 1.8x and generation 1.7x faster than
torch bf16, BPC change -0.0003. Same interface as model.DdakjiSLM (continue_text, surprisal, bpc).

The folder holds openvino_model.xml/.bin, config.json and the tokenizer with the 929 new characters as added tokens (ids equal to the
R3 representation, checked by hash), plus card.json of the release. Needs: pip install "optimum-intel[openvino]"."""
import json, math
from pathlib import Path

import numpy as np
from .hangul import to_pua

LN2 = math.log(2)



KW = {"nucleus": dict(do_sample=True, top_p=.95, top_k=0, temperature=1.),                       # page default since §39 D (12-31)
      "greedy": dict(do_sample=False, repetition_penalty=1.15),                                       # earlier default (§24, F6), the same every time
      "sample": dict(do_sample=True, temperature=.9, top_p=.95, top_k=0, repetition_penalty=1.1)}

class OVSLM:
    def __init__(self, folder, threads=8):
        from optimum.intel import OVModelForCausalLM
        from transformers import AutoTokenizer
        folder = Path(folder); self.card = json.loads((folder / "card.json").read_text(encoding="utf-8")); self.device = "cpu (OpenVINO int8)"
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.net = OVModelForCausalLM.from_pretrained(folder, ov_config={"INFERENCE_NUM_THREADS": str(threads), "PERFORMANCE_HINT": "LATENCY"})

    def continue_text(self, text, n=200, sample=None, seed=None, method=None):
        import torch
        text = to_pua(text); x = torch.tensor([self.tok(text[-3000:], add_special_tokens=False).input_ids])
        method = method or ("sample" if sample else "greedy" if sample is False else "nucleus"); kw = KW[method]
        if seed is not None: torch.manual_seed(seed)
        y = self.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)[:n]

    def surprisal(self, text):
        """[(character, bits)], as model.DdakjiSLM.surprisal: BOS first, a token's bits spread over the characters it spells."""
        import torch
        text = to_pua(text)[:4000]; ids = self.tok(text, add_special_tokens=False).input_ids; bos = self.tok.bos_token_id
        full = ([bos] if bos is not None else []) + ids; scored = full[1:]; x = torch.tensor([full])
        lg = self.net(input_ids=x, attention_mask=torch.ones_like(x)).logits[0, :-1].float().numpy().astype(np.float64)
        lg -= lg.max(-1, keepdims=True); lp = lg - np.log(np.exp(lg).sum(-1, keepdims=True)); bits = (-lp[np.arange(len(scored)), scored] / LN2).tolist()
        out, run, acc = [], [], 0.
        for i, b in zip(scored, bits):
            run.append(i); acc += b; piece = self.tok.decode(run)
            if "\ufffd" in piece and len(run) < 4: continue
            for ch in piece: out.append((ch, acc / max(1, len(piece))))
            run, acc = [], 0.
        return out

    def bpc(self, text):
        s = self.surprisal(text); return sum(b for _, b in s) / max(1, len(s))
