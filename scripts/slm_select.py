"""Study ⑪ stage A (EXPERIMENT_SLM.md §2): one arm of the method selection per call, on study ⑥'s fold 0. Resumes: an arm already in
data/slm/select.jsonl is skipped. A2-A4 arms read the winners so far from data/slm/decision.json (written by slm_decide.py) when they start.

  slm_select.py A1-R1                      one arm (names in ARMS)
  slm_select.py A1-R1 --smoke DIR          30 steps, 3 test books, 20 items; results to DIR, not data/slm
"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")]   # CPU: at most 8 threads
import argparse, gc, json, math, re, subprocess, sys, threading, time, traceback
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
import ml_compare as mc                      # study ⑥: LoRA, the HF wrapper, judge (T2 story continuation, T5 copying); applies the Llama patch
import slm_common as sc
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(min(8, torch.get_num_threads())); DEV = "cuda"; LIMIT = 20e9; LN2 = math.log(2); REF_BPC = 3.6794; SESSION = "딱지본 SLM 제작"
BASE = dict(model="kanana-2.1b-instruct", rep="R1", r=16, emb=False, seed=1)
ARMS = {"A1-R1": ("A1", dict(rep="R1")), "A1-R2": ("A1", dict(rep="R2")), "A1-R3": ("A1", dict(rep="R3")),
        "A2-kanana-base": ("A2", dict(model="kanana-2.1b-base")), "A2-midm": ("A2", dict(model="midm-2.0-mini")),
        "A2-qwen": ("A2", dict(model="qwen3-0.6b")), "A2-kanana8b": ("A2", dict(model="kanana-8b-instruct")),
        "A3-r64": ("A3", dict(r=64)), "A3-r64emb": ("A3", dict(r=64, emb=True)),
        **{f"A4-top{k}-s{s}": ("A4", dict(top=k, seed=s)) for k in (1, 2) for s in (2, 3)},
        # loser analysis of A1 (12-25): R3 with only the 626 PUA characters as new tokens, not the 303 split modern syllables; outside the duels
        "X-R3pua": ("X", dict(rep="R3", new="pua")),
        # A3 could not run on the 8B winner with full embedding training under 20 GB (12-25): the same capacity question on the 2.1B base, outside the duels
        "X-base-r64": ("X", dict(rep="R3", model="kanana-2.1b-base", r=64)), "X-base-r64emb": ("X", dict(rep="R3", model="kanana-2.1b-base", r=64, emb=True))}
# stage B (§4): the A4 winner on ⑥'s folds 1 and 2 with three seeds; fold 0 is the A4 runs themselves (their training books are all books but the test books,
# so the fold-0 run of the best seed is also the release model; slm_release.py copies it)
ARMS.update({f"B-f{f}-s{s}": ("B", dict(fold=f, seed=s)) for f in (1, 2) for s in (1, 2, 3)})
# follow-up F3 (12-27, EXPERIMENT_SLM.md §13): the data-size curve. A share of the fold-0 training books (drawn with a fixed seed; the validation
# and test books are unchanged), on the release setting (8B instruct) and on the 2.1B base, seed 1; 100% is A2-kanana8b and A2-kanana-base
ARMS.update({f"F3-{m}-d{int(d * 100)}": ("X", dict(rep="R3", model=mdl, data=d)) for m, mdl in (("8b", "kanana-8b-instruct"), ("21b", "kanana-2.1b-base")) for d in (.25, .5)})
# follow-up F1 (12-28, EXPERIMENT_SLM.md §19): the training-side context. A1-R1 trained on 686-token sequences (the text of R3's 512; batch 12 keeps
# ~8,200 tokens a step) and A1-R3 on 382-token ones (the text of R1's 512; batch 21); measured by slm_context.py f1 at the matching windows
ARMS.update({"F1-R1-s686": ("X", dict(rep="R1", seq=686, batch=12)), "F1-R3-s382": ("X", dict(rep="R3", seq=382, batch=21))})
# F3 seed 2 (12-28, §21): the curve again with seed 2, 100% included (the 100% points of seed 1 are A2-kanana8b and A2-kanana-base)
ARMS.update({f"F3-{m}-d{int(d * 100)}-s2": ("X", dict(rep="R3", model=mdl, data=d, seed=2)) for m, mdl in (("8b", "kanana-8b-instruct"), ("21b", "kanana-2.1b-base")) for d in (.25, .5, 1.)})
# F7 (12-29, EXPERIMENT_SLM.md §25): learning rate, all data, seed 2 (the F3 seed-2 runs are the 2e-4 reference); 2.1B also seed 1 (A2-kanana-base)
ARMS.update({f"F7-{m}-lr{n}-s2": ("X", dict(rep="R3", model=mdl, data=1., seed=2, lr=lr)) for m, mdl in (("8b", "kanana-8b-instruct"), ("21b", "kanana-2.1b-base")) for n, lr in (("1e4", 1e-4), ("4e4", 4e-4))})
# F10 (12-30, §30): lr 1e-4 on 8B with the other two seeds (references A2-kanana8b, A4-top2-s3 = the release), and 5e-5 on seed 2
ARMS.update({f"F10-8b-lr1e4-s{s}": ("X", dict(rep="R3", model="kanana-8b-instruct", data=1., seed=s, lr=1e-4)) for s in (1, 3)})
ARMS["F10-8b-lr5e5-s2"] = ("X", dict(rep="R3", model="kanana-8b-instruct", data=1., seed=2, lr=5e-5))
# F11 (12-31, §32): the release setting on folds 3 and 4 (never run), and lr 1e-4 on folds 1-4 with seed 1 (pairs: B-f1-s1, B-f2-s1, F11-8b-f3-s1, F11-8b-f4-s1)
ARMS.update({f"F11-8b-f{f}-s1": ("X", dict(rep="R3", model="kanana-8b-instruct", r=16, emb=False, data=1., seed=1, fold=f)) for f in (3, 4)})
ARMS.update({f"F11-8b-lr1e4-f{f}-s1": ("X", dict(rep="R3", model="kanana-8b-instruct", r=16, emb=False, data=1., seed=1, fold=f, lr=1e-4)) for f in (1, 2, 3, 4)})
# F12 (12-31, §37 backlog): the release setting on folds 3 and 4 with seeds 2 and 3 (seed spread on every fold); patience 2 (§36 M1)
ARMS.update({f"F12-8b-f{f}-s{s}": ("X", dict(rep="R3", model="kanana-8b-instruct", r=16, emb=False, data=1., seed=s, fold=f, patience=2)) for f in (3, 4) for s in (2, 3)})
# F13 (12-31, §37 backlog): the 2.1B in the release setting on folds 1-4 (fold 0 is A2-kanana-base): the size gap book by book over all 303 books
ARMS.update({f"F13-21b-f{f}-s1": ("X", dict(rep="R3", model="kanana-2.1b-base", r=16, emb=False, data=1., seed=1, fold=f, patience=2)) for f in (1, 2, 3, 4)})
# §38 (12-31): new questions on the release setting (8B, R3, r16, 2e-4), seeds 1-3, patience 2; references A2-kanana8b, F3-8b-d100-s2, A4-top2-s3
REL8 = dict(rep="R3", model="kanana-8b-instruct", r=16, emb=False, data=1., patience=2)
ARMS.update({f"F14-8b-p2-s{s}": ("X", dict(REL8, seed=s, passes=2)) for s in (1, 2, 3)})          # F14: 2 passes instead of 4 (Muennighoff et al. 2023)
ARMS.update({f"F15-8b-attn-s{s}": ("X", dict(REL8, seed=s, target="attn")) for s in (1, 2, 3)})   # F15: LoRA on attention only (Hu et al. 2021 vs Dettmers et al. 2023)
# F18/F19 (01-02, §38 results): F14's two passes beat the release setting post hoc (-0.023), so confirm over folds 1-4 (pairs F11-8b-lr1e4-f*-s1) and split lr from passes
ARMS.update({f"F18-8b-p2-f{f}-s1": ("X", dict(REL8, seed=1, fold=f, passes=2)) for f in (1, 2, 3, 4)})
ARMS.update({f"F19-8b-p2-lr1e4-s{s}": ("X", dict(REL8, seed=s, passes=2, lr=1e-4)) for s in (1, 2, 3)})
ARMS["M2-8b-q4-s3"] = ("X", dict(rep="R3", model="kanana-8b-instruct", r=16, emb=False, seed=3, quant="4bit"))   # M2 check: the release run (A4-top2-s3) again on a 4-bit base, same seed and patience
ARMS.update({f"F17-8b-seq1024-s{s}": ("X", dict(REL8, seed=s, seq=1024, batch=8)) for s in (1, 2, 3)})   # F17: training on the scoring window (same tokens a step)
ARMS.update({f"F13-21b-f{f}-s2": ("X", dict(rep="R3", model="kanana-2.1b-base", r=16, emb=False, data=1., seed=2, fold=f, patience=2)) for f in (1, 2, 3, 4)})
# §38 R block: earlier verdicts that had fewer than 3 seeds ("선별용") run again with the missing seeds, the same config as the first run, patience 2
def _cfg(key):
    try: return next(dict(r["config"]) for r in map(json.loads, open("data/slm/select.jsonl", encoding="utf-8")) if r["key"] == key and r.get("status") == "done" and not r.get("smoke"))
    except (StopIteration, FileNotFoundError): return None
for _src, _name, _seeds in [("A1-R3", "R-21i-R3", (2, 3)), ("A1-R1", "R-21i-R1", (2, 3)), ("X-base-r64", "R-21b-r64", (2, 3)), ("F1-R3-s382", "R-F1-R3", (2, 3)),
                            ("F1-R1-s686", "R-F1-R1", (2, 3)), ("F7-21b-lr4e4-s2", "R-21b-lr4e4", (1, 3)), ("F7-8b-lr4e4-s2", "R-8b-lr4e4", (1, 3)),
                            ("F7-21b-lr1e4-s1", "R-21b-lr1e4", (3,)), ("F8-21b-lr1e4-p6-s1", "R-21b-lr1e4-p6", (3,)), ("F10-8b-lr5e5-s2", "R-8b-lr5e5", (1, 3)),
                            ("F3-8b-d50", "R-8b-d50", (3,)), ("F3-21b-d50", "R-21b-d50", (3,)), ("F9-21b-ext1-s2", "R-21b-ext1", (1, 3)),
                            ("F9-21b-ext3-s2", "R-21b-ext3", (1, 3)), ("F9-8b-ext1-s2", "R-8b-ext1", (1, 3))]:
    _c = _cfg(_src)
    if _c: ARMS.update({f"{_name}-s{s}": ("X", dict(_c, seed=s, patience=2)) for s in _seeds})
# F9 (12-29, §28): the Open Korean Historical Corpus (public domain, before 1946) mixed into training, 1x and 3x the ddakjibon characters
ARMS.update({f"F9-21b-ext{x}-s2": ("X", dict(rep="R3", model="kanana-2.1b-base", data=1., seed=2, ext=x)) for x in (1, 3)})
ARMS["F9-8b-ext1-s2"] = ("X", dict(rep="R3", model="kanana-8b-instruct", data=1., seed=2, ext=1))
# F8 (12-29, §27): lr 1e-4 was still improving at the last step, so 6 passes instead of 4
ARMS.update({f"F8-21b-lr1e4-p6-s{s}": ("X", dict(rep="R3", model="kanana-2.1b-base", data=1., seed=s, lr=1e-4, passes=6)) for s in (1, 2)})
ARMS["F7-21b-lr1e4-s1"] = ("X", dict(rep="R3", model="kanana-2.1b-base", data=1., seed=1, lr=1e-4))
OFFLOAD = os.environ.get("SLM_OFFLOAD") == "1"     # AdamW states on the CPU (same fp32 AdamW math); used for A3-r64 on the 8B model (12-25)


class CpuAdamW:
    """AdamW whose fp32 master weights and moments live on the CPU: the gradients go down, the updated weights come back."""
    def __init__(self, groups, **kw):
        self.gpu = [g["params"] for g in groups]
        self.opt = torch.optim.AdamW([{**{k: v for k, v in g.items() if k != "params"}, "params": [p.detach().to("cpu", torch.float32, copy=True) for p in g["params"]]} for g in groups], **kw)
        self.param_groups = self.opt.param_groups

    def zero_grad(self, set_to_none=True):
        for ps in self.gpu:
            for p in ps: p.grad = None

    @torch.no_grad()
    def step(self):
        for ps, g in zip(self.gpu, self.opt.param_groups):
            for p, m in zip(ps, g["params"]): m.grad = None if p.grad is None else p.grad.to("cpu", torch.float32)
        self.opt.step()
        for ps, g in zip(self.gpu, self.opt.param_groups):
            for p, m in zip(ps, g["params"]): p.copy_(m.to(p.device, p.dtype))


LAST = {}


def progress(name, title, done, total, state="running", unit="단계"):
    LAST.update(args=(name, title, done, total, state, unit)); subprocess.run(["python3", "scripts/job_progress.py", "slm-" + name, "--session", SESSION, "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def config(arm, decision_path):
    """The full setting of an arm. A2 takes A1's representation, A3 takes A2's model and representation, A4 one of A3's top two."""
    stage, extra = ARMS[arm]; cfg = dict(BASE)
    if stage in ("A1", "X"): return {**cfg, **extra}
    dec = json.loads(Path(decision_path).read_text(encoding="utf-8")) if Path(decision_path).exists() else {}
    need = {"A2": "A1", "A3": "A2", "A4": "A3", "B": "A4"}[stage]; got = dec.get(need, {})
    if got.get("status") != "decided": sys.exit(f"{arm}: stage {need} is not decided yet in {decision_path} ({got.get('status', 'missing')}); run slm_decide.py first")
    if stage == "A2": return {**cfg, "rep": got["config"]["rep"], **extra}
    if stage == "B": return {**got["config"], **extra}
    if stage == "A3": return {**cfg, "rep": got["config"]["rep"], "model": got["config"]["model"], **extra}
    top = got["top2"][extra["top"] - 1]["config"]; return {**top, "seed": extra["seed"]}


class Lora(mc.Lora):
    def __init__(self, inner, r): super().__init__(inner, r)


class NewRowsEmb(nn.Module):
    """Embedding = frozen old rows + trainable new rows (ids >= base). Same lookup as the resized matrix, without its dense gradient."""
    def __init__(self, old, new): super().__init__(); self.register_buffer("old", old, persistent=False); self.new = new; self.base = old.shape[0]

    def forward(self, ids):
        out = F.embedding(ids.clamp(max=self.base - 1), self.old); m = ids >= self.base
        if m.any(): out = out.masked_scatter(m[..., None], F.embedding(ids[m] - self.base, self.new).to(out.dtype))
        return out


class NewRowsHead(nn.Module):
    """Output layer = frozen old rows + trainable new rows; logits of the new tokens are appended after the old ones."""
    def __init__(self, old, new): super().__init__(); self.register_buffer("old", old, persistent=False); self.new = new

    def forward(self, h): return torch.cat([F.linear(h, self.old), F.linear(h, self.new.to(self.old.dtype))], -1)


class Slm(mc.Big):
    """Study ⑥'s Big with a representation (R1/R2/R3), a LoRA rank, optional embedding training and a seed."""
    def __init__(self, cfg):
        self.cfg, self.mode, self.lr = cfg, "lora", cfg.get("lr", 2e-4); snap = sc.snapshot(cfg["model"]); self.tok = AutoTokenizer.from_pretrained(snap)
        if cfg.get("quant") == "4bit":             # M2 (§35/§42): QLoRA base (Dettmers et al. 2023), NF4 with bf16 compute; embeddings and output layer stay bf16
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            self.net = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, quantization_config=q, device_map={"": 0})
        else: self.net = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16).to(DEV)
        self.size = sum(p.numel() for p in self.net.parameters()); self.micro = 4
        rows = self.net.get_input_embeddings().weight.shape[0]; self.base = max(rows, len(self.tok)); self.tied = self.net.get_output_embeddings().weight is self.net.get_input_embeddings().weight
        chars = sc.vocab(cfg["model"]) if cfg["rep"] == "R3" else None
        if chars and cfg.get("new") == "pua": chars = [c for c in chars if 0xE000 <= ord(c) <= 0xF8FF]
        self.rep = sc.Rep(cfg["rep"], self.tok, chars, self.base)
        if chars:
            pieces = [self.rep.pieces(c) for c in chars]; self.net.resize_token_embeddings(self.base + len(chars), mean_resizing=False)
            with torch.no_grad():
                for w in {id(x.weight): x.weight for x in (self.net.get_input_embeddings(), self.net.get_output_embeddings())}.values():
                    for k, p in enumerate(pieces): w[self.base + k] = w[p].float().mean(0).to(w.dtype)
        self.size = sum(p.numel() for p in self.net.parameters())

    def ids(self, t): return torch.tensor(self.rep.encode(t))

    def write(self, prompt, n):
        x = self.ids(prompt)[None].to(DEV)
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): y = self.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), do_sample=True, temperature=.9, top_p=.95, top_k=0, pad_token_id=self.tok.eos_token_id)
        return self.rep.decode(y[0, x.shape[1]:].tolist())[:n]

    def adapt(self):
        """LoRA r on every *_proj (as ⑥); R3: the new rows of embedding and output layer as well; emb: the whole embedding (and output layer)."""
        for p in self.net.parameters(): p.requires_grad_(False)
        torch.manual_seed(self.cfg["seed"])
        for m in list(self.net.modules()):
            for k, c in list(m.named_children()):
                if isinstance(c, nn.Linear) and k.endswith("_proj") and (self.cfg.get("target") != "attn" or k in ("q_proj", "k_proj", "v_proj", "o_proj")):   # F15: attention only
                    setattr(m, k, Lora(c, self.cfg["r"]))
        lora = [p for p in self.net.parameters() if p.requires_grad]; emb = []; E, H = self.net.get_input_embeddings(), self.net.get_output_embeddings()
        if self.cfg["emb"]:                        # the whole embedding (and output layer), kept in bf16: an fp32 copy with Adam does not fit in 20 GB
            for w in {id(x.weight): x.weight for x in (E, H)}.values(): w.requires_grad_(True); emb.append(w)
        elif self.cfg["rep"] == "R3":              # only the new rows learn: they become their own fp32 parameter, the old rows stay frozen as they were
            new_in = nn.Parameter(E.weight.detach()[self.base:].float().clone()); new_out = new_in if self.tied else nn.Parameter(H.weight.detach()[self.base:].float().clone())
            self.net.set_input_embeddings(NewRowsEmb(E.weight.detach()[:self.base], new_in)); self.net.set_output_embeddings(NewRowsHead(H.weight.detach()[:self.base], new_out))
            emb = list({id(p): p for p in (new_in, new_out)}.values())
        self.trainable = sum(p.numel() for p in lora) + sum(p.numel() for p in emb)
        return [dict(params=lora, weight_decay=.01)] + ([dict(params=emb, weight_decay=0.)] if emb else [])

    def step(self, x):
        loss = 0.
        for xs in x.chunk(self.micro):
            with torch.autocast("cuda", torch.bfloat16): part = self.net(input_ids=xs, labels=xs).loss / self.micro
            part.backward(); loss += part.detach()
        return loss

    def probe(self, m, flat):
        """Peak memory of one full step with m micro-batches, or None when it does not fit (the failed graph is freed on return)."""
        self.micro = m; torch.cuda.reset_peak_memory_stats()
        try:
            x = torch.stack([flat[a:a + 512] for a in range(0, 16 * 512, 512)]).to(DEV); self.step(x); return torch.cuda.max_memory_allocated()
        except torch.cuda.OutOfMemoryError: return None
        finally: self.net.zero_grad(set_to_none=True)

    def fit(self, flat):
        """8B only: gradient checkpointing, then the fewest micro-batches (same batch of 16) whose trial step leaves 2 GB under the limit
        (for Adam, the validation logits and fragmentation)."""
        self.fits = []
        if self.cfg.get("quant"):                  # 4-bit base: first without checkpointing (the §35 bench's fastest fit, micro 8 at 15.1 GB)
            for m in (8, 16):
                peak = self.probe(m, flat); gc.collect(); torch.cuda.empty_cache(); self.fits.append((m, "no ckpt", round(peak / 1e9, 2) if peak else "OOM"))
                if peak and peak < LIMIT - 2e9: return True
        self.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); self.net.config.use_cache = False
        for m in (4, 8, 16):
            peak = self.probe(m, flat); gc.collect(); torch.cuda.empty_cache(); self.fits.append((m, round(peak / 1e9, 2) if peak else "OOM"))
            if peak and peak < LIMIT - (1e9 if OFFLOAD else 2e9): return True     # with the moments on the CPU only the validation and fragmentation need room
        return False

    def train(self, texts, passes, valid=None, smoke=0):
        """Study ⑥'s loop (lr 2e-4, warm-up 50, linear decay, sequences of 512, batch 16 in micro-batches, clip 1, validation every
        steps / (2 passes), patience 3, the best state kept) with the seed of the arm; smoke > 0: that many steps, validation every 10."""
        groups = self.adapt(); ps = [p for g in groups for p in g["params"]]
        flat = torch.cat([self.ids(t) for t in texts]); self.train_tokens = len(flat); opt = (CpuAdamW if OFFLOAD else torch.optim.AdamW)(groups, lr=self.lr, weight_decay=.01); size, batch = self.cfg.get("seq", 512), self.cfg.get("batch", 16)   # F1 (§19) changes both, keeping tokens per step
        steps = int(len(flat) * passes / size / batch); rng = np.random.default_rng(self.cfg["seed"]); self.net.train(); self.net.gradient_checkpointing_disable()
        if self.cfg["model"] == "kanana-8b-instruct" and not self.fit(flat): raise torch.cuda.OutOfMemoryError(f"no micro-batch size fits: {self.fits}")
        if smoke: steps = smoke
        keep = lambda: {n: p.detach().to("cpu", copy=True) for n, p in self.net.named_parameters() if p.requires_grad}
        best = (self.score(valid), 0, keep()); self.net.train(); self.curve = [(0, round(best[0], 4))]; every = 10 if smoke else max(200, steps // (2 * passes)); bad = 0; self.steps = steps; began = time.time()
        # (⑥ stayed in eval mode until the first validation: the same for these models without dropout, but gradient checkpointing needs train mode)
        for k in range(steps):
            if k and k % every == 0:
                v = self.score(valid); self.curve.append((k, round(v, 4))); self.net.train(); print("    valid", k, round(v, 4), flush=True)
                if v < best[0]: best, bad = (v, k, keep()), 0
                else:
                    bad += 1
                    if bad >= self.cfg.get("patience", 3): break     # §36: 2 for arms designed after 12-31 (same best in all 48 earlier runs, ~14% fewer steps)
            for q in opt.param_groups: q["lr"] = self.lr * min(1, (k + 1) / 50) * (.05 + .95 * (1 - k / steps))
            x = torch.stack([flat[a:a + size] for a in rng.integers(0, len(flat) - size, batch)]).to(DEV)
            opt.zero_grad(set_to_none=True); loss = self.step(x); nn.utils.clip_grad_norm_(ps, 1.); opt.step()
            if k % 500 == 0:
                print("   ", k, steps, round(loss.item(), 3), f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                if not smoke: progress(self.arm, f"{self.arm} 학습", k, steps)
        v = self.score(valid); self.curve.append((steps, round(v, 4)))
        if v >= best[0]:
            with torch.no_grad():
                for n, p in self.net.named_parameters():
                    if n in best[2]: p.copy_(best[2][n].to(DEV))
        self.best = best[1] if v >= best[0] else steps; self.train_seconds = round(time.time() - began)
        self.net.gradient_checkpointing_disable(); self.net.config.use_cache = True


def pairs(model, items):
    """1 when the original gets the lower NLL; and the margin (NLL altered - NLL original, nats)."""
    out = []
    for it in items: x, y = model.nll([it["orig"], it["alt"]]); out.append((int(x < y), round(y - x, 3)))
    return [a for a, _ in out], [b for _, b in out]


def run(arm, out, decision, smoke):
    results = out / "select.jsonl"; done = {json.loads(l)["key"] for l in results.open()} if results.exists() else set()
    if arm in done: print(arm, "already done", flush=True); return
    cfg = config(arm, decision); print(time.strftime("%F %T"), arm, cfg, flush=True); began = time.time()
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT / torch.cuda.get_device_properties(0).total_memory)); torch.set_float32_matmul_precision("high")
    row = dict(key=arm, stage=ARMS[arm][0], config=cfg, smoke=bool(smoke))
    if not (sc.HUB / sc.MODELS[cfg["model"]]).exists():
        row.update(status="skipped: unavailable", note=f"{sc.MODELS[cfg['model']]} is not in the local Hugging Face cache"); return save(results, row)
    f = cfg.get("fold", 0); docs, texts, test, train = sc.load_data(f); valid, train = sc.hold_out(docs, train, f); t3, t4 = sc.items(texts, test, out if f == 0 else out / f"fold{f}")
    if smoke: test, t3, t4 = test[:3], t3[:20], t4[:20]
    if cfg.get("data"): train = sorted(int(i) for i in np.random.default_rng(41).permutation(train)[:round(len(train) * cfg["data"])])
    body = [texts[i] for i in train]
    if cfg.get("ext"): body += [json.loads(l)["text"] for l in open(f"runs/slm/external/okhc_{cfg['ext']}x.jsonl", encoding="utf-8")]   # F9 (§28): outside text mixed in (slm_external.py)
    seen = {h[i:i + 12] for h in (re.sub(r"[^가-힣]", "", t) for t in body) for i in range(len(h) - 11)}; exp = mc.gt.Experiment(Path("data/transfer"))
    torch.cuda.reset_peak_memory_stats(); stop = threading.Event()
    if not smoke:
        progress(arm, f"{arm} 학습", 0, 1)
        threading.Thread(target=lambda: [progress(*LAST["args"]) for _ in iter(lambda: stop.wait(600), True)], daemon=True).start()     # the monitor calls a stage stalled after 40 min without news
    try:
        model = Slm(cfg); model.arm = arm; model.train(body, cfg.get("passes", 4), [texts[i] for i in valid][:3 if smoke else 12], smoke=30 if smoke else 0)
        if not smoke:                     # keep the trained parts (LoRA, new token rows) for the loser analysis (slm_loser.py); runs/ is not in git
            keep = Path("runs/slm"); keep.mkdir(parents=True, exist_ok=True)
            torch.save({n: p.detach().cpu() for n, p in model.net.named_parameters() if p.requires_grad} | {"_extra": {n: t.detach().cpu() for n, t in getattr(model, "extra_params", {}).items()}}, keep / f"{arm}.pt")
            progress(arm, f"{arm} 시험 (T1~T5)", 0, 1)
        r = mc.judge(model, texts, test, seen, exp.stoi, bool(smoke)); c3, m3 = pairs(model, t3); c4, m4 = pairs(model, t4); stop.set()
    except torch.cuda.OutOfMemoryError as e:
        if cfg["model"] != "kanana-8b-instruct": raise
        row.update(status="skipped: memory", peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), limit_gb=LIMIT / 1e9, tried=getattr(locals().get("model"), "fits", None), error=str(e)[:300], where=traceback.format_exc().splitlines()[-12:]); stop.set(); return save(results, row)
    row.update(status="done", optimizer="AdamW, moments on CPU" if OFFLOAD else "AdamW", size=model.size, trainable=model.trainable, micro_batches=model.micro, fits=getattr(model, "fits", None), new_tokens=len(model.rep.chars),
               train_tokens=model.train_tokens, train_chars=sum(map(len, body)), tokens_per_char=round(model.train_tokens / sum(map(len, body)), 4), steps=model.steps,
               best_step=model.best, curve=model.curve, train_books=len(train), valid_books=[docs[i]["id"] for i in valid], train_seconds=model.train_seconds,
               seconds=round(time.time() - began), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 1e9, 2),
               books=[docs[i]["id"] for i in test], bpc_mean=round(float(np.mean(r["bpc"])), 4), **r, t3=round(float(np.mean(c3)), 4), t3_correct=c3, t3_margin=m3,
               t4=round(float(np.mean(c4)), 4), t4_correct=c4, t4_margin=m4)
    if cfg["rep"] == "R2":                   # R2's BPC is a reference value; the bits to restore the shared PUA spellings make it a code length
        cost, _ = sc.r2_extra_bits(body); extra = [sum(cost.get(ch, 0.) for ch in texts[i][:40000][1:]) / (len(texts[i][:40000]) - 1) for i in test]
        row.update(bpc_extra=[round(e, 5) for e in extra], bpc_adjusted=[round(b + e, 4) for b, e in zip(r["bpc"], extra)])
    if arm == "A1-R1" and not smoke and abs(row["bpc_mean"] - REF_BPC) > .02:
        row["warning"] = f"A1-R1 BPC {row['bpc_mean']} differs from study ⑥ fold 0 ({REF_BPC}) by more than 0.02"; print("WARNING:", row["warning"], flush=True)
    print(time.strftime("%F %T"), arm, {k: row[k] for k in ("bpc_mean", "repair", "follow", "copied", "t3", "t4", "best_step", "steps", "peak_gb", "seconds")}, flush=True)
    save(results, row); del model; gc.collect(); torch.cuda.empty_cache()
    if not smoke: progress(arm, f"{arm} 끝 (BPC {row['bpc_mean']})", 1, 1, "done")


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("saved", row["key"], row["status"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("arm", choices=list(ARMS)); a.add_argument("--smoke"); a.add_argument("--decision"); a = a.parse_args()
    out = Path(a.smoke) if a.smoke else sc.OUT
    try:
        run(a.arm, out, a.decision or out / "decision.json", a.smoke)
    except BaseException:
        if not a.smoke: progress(a.arm, f"{a.arm} 실패 (대기열이 다시 시도)", 0, 1, "failed")
        raise
