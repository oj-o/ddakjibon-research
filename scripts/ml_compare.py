"""Part 4 of EXPERIMENT_NARRATIVE.md: which way of making a ddakjibon language model? Same test books for every arm. Resumes."""
import gc, json, math, re, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import genre_transfer as gt
from dh_data import documents
from dh_neural import raw_texts
from nv_models import Books, CTX, DEV, learn, progress, split
from train_char_lm import CharLM
import transformers.models.llama.configuration_llama as _llama
# Kanana sets head_dim itself (1792 = 14 x 128 with 24 heads is not required); this check of the installed transformers refuses it wrongly
_llama.LlamaConfig.__class_validators__ = [v for v in _llama.LlamaConfig.__class_validators__ if v.__name__ != "validate_architecture"]

OUT = Path("data/nv"); RESULTS = OUT / "compare.jsonl"; LN2 = math.log(2); HUB = Path.home() / ".cache/huggingface/hub"
HF = {"Qwen3-0.6B": ("models--Qwen--Qwen3-0.6B", "full", 2e-5), "Kanana-1.5-2.1B": ("models--kakaocorp--kanana-1.5-2.1b-instruct-2505", "lora", 2e-4)}
TITLE = "4. 언어모델 방식 비교"


class Char:
    def __init__(self, exp, width, layers, heads, seed=1):
        torch.manual_seed(seed); self.exp = exp; self.net = gt.init_small(CharLM(**{**gt.base_config(exp, width, layers, heads, .1), "context": CTX})).to(DEV); self.size = sum(p.numel() for p in self.net.parameters())

    def ids(self, t): return torch.tensor(self.exp.encode(t), dtype=torch.int32)

    def train(self, texts, steps, lr, valid):
        """Up to `steps` in rounds of 1,000; the state that does best on the validation books is kept (patience 5 rounds)."""
        data = Books([[i] for i in range(len(texts))], [self.ids(t) for t in texts], 1); opt = None; best = (self.score(valid), 0, {k: v.clone() for k, v in self.net.state_dict().items()}); bad = 0; self.curve = [(0, round(best[0], 4))]
        for k in range(1000, steps + 1, 1000):
            opt = learn(self.net, data, 1000, lr, 300, opt=opt); v = self.score(valid); self.curve.append((k, round(v, 4))); print("   ", k, round(v, 4), flush=True)
            if v < best[0]: best, bad = (v, k, {q: w.clone() for q, w in self.net.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= 5: break
        self.net.load_state_dict(best[2]); self.best = best[1]

    def score(self, valid): return float(np.mean([self.bpc(t[:20000]) for t in valid]))

    def bpc(self, t):
        with torch.autocast("cuda", torch.bfloat16): v = gt.char_nll(self.net, self.exp.encode(t), DEV, batch=32)
        return float(v.sum()) / LN2 / (len(t) - 1)

    def nll(self, texts):
        self.net.eval(); out = []
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for t in texts: x = self.ids(t)[None].long().to(DEV); logits, _ = self.net(x[:, :-1]); out.append(F.cross_entropy(logits[0].float(), x[0, 1:], reduction="sum").item())
        return out

    def write(self, prompt, n):
        self.net.eval(); x = self.ids(prompt)[None].long().to(DEV); back = {v: k for k, v in self.exp.stoi.items()}
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for _ in range(n): x = torch.cat([x, pick(self.net(x[:, -CTX:])[0][0, -1].float(), gt.UNK)[None]], 1)
        return "".join(back[i] for i in x[0, -n:].tolist() if i > 1)


def pick(logits, ban=None):
    if ban is not None: logits[ban] = -1e9
    p, i = (logits / .9).softmax(0).sort(descending=True); p[p.cumsum(0) - p > .95] = 0; return i[torch.multinomial(p / p.sum(), 1)]


class Lora(nn.Module):
    def __init__(self, inner, r=16):
        super().__init__(); self.inner = inner; inner.weight.requires_grad_(False); self.a = nn.Parameter(torch.randn(inner.in_features, r, device=DEV) / r ** .5 / 10); self.b = nn.Parameter(torch.zeros(r, inner.out_features, device=DEV))

    def forward(self, x): return self.inner(x) + (x.to(self.a.dtype) @ self.a @ self.b).to(x.dtype) * 2


class Big:
    def __init__(self, name):
        folder, self.mode, self.lr = HF[name]; snap = next((HUB / folder / "snapshots").iterdir()); self.tok = AutoTokenizer.from_pretrained(snap); self.net = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.float32 if self.mode == "full" else torch.bfloat16).to(DEV); self.size = sum(p.numel() for p in self.net.parameters())

    def ids(self, t): return torch.tensor(self.tok(t, add_special_tokens=False)["input_ids"])

    def score(self, valid): return float(np.mean([self.bpc(t[:12000]) for t in valid]))

    def train(self, texts, passes, valid=None):
        if self.mode == "lora":
            for p in self.net.parameters(): p.requires_grad_(False)
            for m in list(self.net.modules()):
                for k, c in list(m.named_children()):
                    if isinstance(c, nn.Linear) and k.endswith("_proj"): setattr(m, k, Lora(c))
        flat = torch.cat([self.ids(t) for t in texts]); ps = [p for p in self.net.parameters() if p.requires_grad]; opt = torch.optim.AdamW(ps, lr=self.lr, weight_decay=.01); size, batch = 512, 16; steps = int(len(flat) * passes / size / batch); rng = np.random.default_rng(1); self.net.train(); self.net.gradient_checkpointing_disable()
        keep = lambda: {n: p.detach().to("cpu", copy=True) for n, p in self.net.named_parameters() if p.requires_grad}
        best = (self.score(valid), 0, keep()) if valid else None; self.curve = [(0, round(best[0], 4))] if valid else []; every = max(200, steps // (2 * passes)); bad = 0
        for k in range(steps):
            if valid and k and k % every == 0:
                v = self.score(valid); self.curve.append((k, round(v, 4))); self.net.train(); print("    valid", k, round(v, 4), flush=True)
                if v < best[0]: best, bad = (v, k, keep()), 0
                else:
                    bad += 1
                    if bad >= 3: break
            for q in opt.param_groups: q["lr"] = self.lr * min(1, (k + 1) / 50) * (.05 + .95 * (1 - k / steps))
            x = torch.stack([flat[a:a + size] for a in rng.integers(0, len(flat) - size, batch)]).to(DEV)
            opt.zero_grad(set_to_none=True); loss = 0.          # four micro-batches of 4: same batch of 16, a quarter of the logits in memory
            for xs in x.chunk(4):
                with torch.autocast("cuda", torch.bfloat16): part = self.net(input_ids=xs, labels=xs).loss / 4
                part.backward(); loss += part.detach()
            nn.utils.clip_grad_norm_(ps, 1.); opt.step()
            if k % 500 == 0: print("   ", k, steps, round(loss.item(), 3), flush=True)
        if valid:
            v = self.score(valid); self.curve.append((steps, round(v, 4)))
            if v >= best[0]:
                with torch.no_grad():
                    for n, p in self.net.named_parameters():
                        if n in best[2]: p.copy_(best[2][n].to(DEV))
            self.best = best[1] if v >= best[0] else steps

    def losses(self, ids):
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): z = self.net(input_ids=ids[None].to(DEV)).logits[0].float(); return F.cross_entropy(z[:-1], ids[1:].to(DEV), reduction="none")

    def bpc(self, t):
        self.net.eval(); x = self.ids(t); s = 0.; size, step = 1024, 768          # at least 256 tokens of context after the first window
        for a in range(0, max(1, len(x) - 1), step):
            v = self.losses(x[a:a + size]); s += float(v[(0 if a == 0 else size - step - 1):].sum())
            if a + size >= len(x): break
        return s / LN2 / (len(t) - 1)

    def nll(self, texts): self.net.eval(); return [float(self.losses(self.ids(t)).sum()) for t in texts]

    def write(self, prompt, n):
        x = self.ids(prompt)[None].to(DEV)
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16): y = self.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), do_sample=True, temperature=.9, top_p=.95, top_k=0, pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(y[0, x.shape[1]:], skip_special_tokens=True)[:n]


def misread(t, rng, stoi):
    """Three syllables with one letter (initial, vowel or final) changed, as a transcriber might misread."""
    c = list(t); spots = [i for i, q in enumerate(c) if "가" <= q <= "힣"]
    for i in rng.choice(spots, 3, replace=False):
        for _ in range(50):
            o = ord(c[i]) - 0xAC00; a, b, e = o // 588, o % 588 // 28, o % 28; k = rng.integers(3); a, b, e = (rng.integers(19) if k == 0 else a), (rng.integers(21) if k == 1 else b), (rng.integers(28) if k == 2 else e); q = chr(0xAC00 + int(a) * 588 + int(b) * 28 + int(e))
            if q != c[i] and q in stoi: c[i] = q; break
    return "".join(c)


def copied(t, seen, n=12):
    h = re.sub(r"[^가-힣]", "", t); m = np.zeros(len(h), bool)
    for i in range(len(h) - n + 1):
        if h[i:i + n] in seen: m[i:i + n] = True
    return float(m.mean()) if len(h) >= n else None


def judge(model, texts, test, seen, stoi, quick):
    rng = np.random.default_rng(5); b = [model.bpc(texts[i][:40000]) for i in (test[:3] if quick else test)]; n = 20 if quick else 600; good, hop = [], []
    for k in range(n):
        t = texts[test[rng.integers(len(test))]]; a = rng.integers(len(t) - 160); p = t[a:a + 160]
        if len(re.findall("[가-힣]", p)) < 60: continue
        x, y = model.nll([p, misread(p, rng, stoi)]); good.append(x < y)
    for k in range(n // 2):
        t = texts[test[rng.integers(len(test))]]; a = rng.integers(len(t) - 500); far = [q for q in rng.integers(len(t) - 100, size=200) if abs(q - a - 400) > 1000][:4]
        if len(far) == 4: hop.append(int(np.argmin(model.nll([t[a:a + 400] + t[q:q + 100] for q in (a + 400, *far)]))) == 0)
    torch.manual_seed(3); out, real, sample = [], [], []
    for k in range(3 if quick else 40):
        t = texts[test[rng.integers(len(test))]]; a = rng.integers(len(t) - 600); w = model.write(t[a:a + 200], 300); sample.append(dict(prompt=t[a + 120:a + 200], text=w)); out.append(copied(w, seen)); real.append(copied(t[a + 200:a + 500], seen))
    m = lambda v: round(float(np.mean([q for q in v if q is not None])), 4); return dict(bpc=[round(q, 4) for q in b], repair=m(good), n_repair=len(good), follow=m(hop), n_follow=len(hop), copied=m(out), copied_real=m(real), samples=sample[:4])


def beat(jobs, done):
    """Rewrite the progress every 10 minutes: one arm (or the 60,000-step pretraining) can take
    hours, and the monitor calls a stage stalled after 40 minutes without news."""
    import threading
    def run():
        while True:
            time.sleep(600); progress("4-compare", TITLE, len(done), len(jobs))
    threading.Thread(target=run, daemon=True).start()


def main():
    quick = "quick" in sys.argv; docs = documents(); exp = gt.Experiment(Path("data/transfer")); texts = raw_texts(docs); parts = split(docs); done = {tuple(json.loads(l)["key"]) for l in RESULTS.open()} if RESULTS.exists() and not quick else set(); torch.set_float32_matmul_precision("high"); arms = ["문자, 처음부터", "문자, 옛글 사전학습", "문자, 크게", *[f"{k} {w}" for k in HF for w in ("그대로", "미세조정")]]
    jobs = [(a, f, 1.) for f in range(3) for a in arms] + [(a, 0, q) for q in (.1, .3) for a in ("문자, 옛글 사전학습", "문자, 크게", "Qwen3-0.6B 미세조정", "Kanana-1.5-2.1B 미세조정")]; None if quick else (progress("4-compare", TITLE, len(done), len(jobs)), beat(jobs, done)); ext = torch.load("runs/followup/ext_1024_seed1.pt", map_location="cpu", weights_only=False)["model"]; big = OUT / "big_ext.pt"
    for job in jobs if not quick else [("문자, 옛글 사전학습", 0, .1), ("Qwen3-0.6B 그대로", 0, 1.), ("Kanana-1.5-2.1B 미세조정", 0, .02)]:
        if job in done: continue
        arm, f, share = job; began = time.time(); test = parts[f]; train = [i for k, p in enumerate(parts) if k != f for i in p]
        if share < 1: order = np.random.default_rng(9).permutation(train); lim = share * sum(len(texts[i]) for i in train); n = 0; chosen = []; [(chosen.append(int(i)), n := n + len(texts[i])) for i in order if n < lim]; train = chosen
        gs = sorted({docs[i]["group"] for i in train}); hold = set(np.random.default_rng(f).choice(gs, max(3, len(gs) // 10), replace=False).tolist()); valid = [texts[i] for i in train if docs[i]["group"] in hold][:12]; train = [i for i in train if docs[i]["group"] not in hold]
        body = [texts[i] for i in train]; seen = {h[i:i + 12] for h in (re.sub(r"[^가-힣]", "", t) for t in body) for i in range(len(h) - 11)}; steps = 2000 if quick else 40000
        if arm.startswith("문자"):
            model = Char(exp, *((768, 12, 12) if "크게" in arm else (384, 6, 6)))
            if "사전학습" in arm: model.net.load_state_dict(ext)
            if "크게" in arm:
                if not big.exists():
                    flat = torch.load("data/external/okhc_pretrain.pt", weights_only=True); print("pretraining the large character model", len(flat), flush=True); learn(model.net, Books([[0]], [flat], 1), 60000, 4e-4, 500, True); torch.save(model.net.state_dict(), big)
                model.net.load_state_dict(torch.load(big, map_location=DEV, weights_only=True))
            model.train(body, steps, 6e-4 if "크게" not in arm else 3e-4, valid)
        else:
            model = Big(arm.rsplit(" ", 1)[0])
            if arm.endswith("미세조정"): model.train(body, .05 if quick else 4 if share == 1 else 8, valid)
        r = judge(model, texts, test, seen, exp.stoi, quick); row = dict(key=list(job), size=model.size, best_step=getattr(model, "best", None), curve=getattr(model, "curve", None), train_books=len(train), seconds=round(time.time() - began), books=[docs[i]["id"] for i in test], groups=[docs[i]["group"] for i in test], **r); print(time.strftime("%H:%M:%S"), job, {k: (round(float(np.mean(v)), 3) if k == "bpc" else v) for k, v in r.items() if k != "samples"}, row["seconds"], flush=True)
        if not quick:
            with RESULTS.open("a") as out: out.write(json.dumps(row, ensure_ascii=False) + "\n")
            done.add(job); progress("4-compare", TITLE, len(done), len(jobs))
        else: print(r["samples"][0])
        del model; gc.collect(); torch.cuda.empty_cache()
    if not quick: progress("4-compare", TITLE, len(jobs), len(jobs), "done")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if "quick" not in sys.argv: progress("4-compare", TITLE, 0, 29, "failed")  # shown as failed, not stalled; the queue retries
        raise
