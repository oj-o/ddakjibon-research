"""Neural networks on passages: classification (pretrained on ddakjibon, from scratch, KURE-v1) and label-free contrastive learning. Resumes."""
import collections, json, re, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer
import genre_transfer as gt
import openai_study as s
from dh_data import OUT, TAIL, documents, progress
from dh_embed import SNAP
from genre_catalog import load
from train_char_lm import CharLM

RESULTS, DEV, SEEDS = OUT / "neural.jsonl", "cuda", (1, 2, 3)
WINDOW, EVAL_WINDOWS, STEPS, EVERY, PATIENCE = 512, 16, 1500, 100, 4
KINDS = {"딱지본 사전학습": ("char", 3e-4, 32), "처음부터": ("scratch", 3e-4, 32), "KURE 미세조정": ("kure", 2e-5, 16)}


def raw_texts(docs):
    """Spelling as printed (the language model learned it so), without Chinese characters, page marks, title words, first and last 3%."""
    rows = {r["id"]: r for r in load()}; out = []
    for d in docs:
        t = re.sub(r"^\s*\d{8}\s*$", "", rows[d["id"]]["text"], flags=re.M); cut = int(len(t) * .03); t = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\r]", "", t[cut:len(t) - cut]); t = re.sub(r"\(\s*\)", "", t)
        for w in re.findall(r"[가-힣]{2,}", re.sub(r"\(.*?\)", "", d["title"])):
            for n in (w, TAIL.sub("", w)):
                if len(n) >= 2: t = t.replace(n, "○" * len(n))
        out.append(re.sub(r"\n\s*\n+", "\n", t))
    return out


class Reader(nn.Module):
    """Passages -> vectors."""
    def __init__(self, kind, exp, seed):
        super().__init__(); self.kind = kind
        if kind == "kure":
            self.net = AutoModel.from_pretrained(SNAP, dtype=torch.float32); self.width = 1024
        else:
            self.net = CharLM(**{**gt.base_config(exp, 384, 6, 6, .1), "context": 1024}); gt.init_small(self.net); self.width = 384
            if kind == "char": self.net.load_state_dict(torch.load(f"runs/followup/pre_1024_external_seed{seed}.pt", map_location="cpu", weights_only=False)["model"])

    def forward(self, x):
        if self.kind == "kure": return self.net(**x).last_hidden_state[:, 0]
        n = self.net; h = n.norm(n.blocks(n.token(x) + n.position(torch.arange(x.shape[1], device=x.device))[None])); return h.mean(1)


class Passages:
    def __init__(self, docs, kind, exp):
        self.kind = kind
        if kind == "kure": self.text = [d["plain"] for d in docs]; self.tok = AutoTokenizer.from_pretrained(SNAP)
        else: self.ids = [torch.tensor(exp.encode(t)) for t in raw_texts(docs)]

    def get(self, picks):
        """picks: (book, place 0..1)"""
        if self.kind == "kure":
            t = [self.text[b][(a := int(p * max(0, len(self.text[b]) - WINDOW))):a + WINDOW] for b, p in picks]
            return self.tok(t, padding=True, truncation=True, max_length=384, return_tensors="pt").to(DEV)
        return torch.stack([self.ids[b][(a := int(p * (len(self.ids[b]) - WINDOW))):a + WINDOW] for b, p in picks]).to(DEV)


def auto(): return torch.autocast("cuda", torch.bfloat16)


def embed(model, data, books, head=None):
    model.eval(); out = []
    with torch.inference_mode(), auto():
        for b in books:
            v = model(data.get([(b, k / (EVAL_WINDOWS - 1)) for k in range(EVAL_WINDOWS)])).float(); out.append(head(v).log_softmax(1).mean(0) if head else v)
    model.train(); return torch.stack(out).float()


def optimiser(model, lr, steps):
    o = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01); return o, torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 50) * max(.05, 1 - i / steps))


def classify(data, kind, lr, batch, exp, y, train, valid, test, classes, seed):
    from sklearn.metrics import f1_score
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Reader(kind, exp, seed).to(DEV); head = nn.Linear(net.width, classes).to(DEV); both = nn.ModuleList([net, head])
    by = [[i for i in train if y[i] == c] for c in range(classes)]; by = [(c, b) for c, b in enumerate(by) if b]; o, sch = optimiser(both, lr, STEPS); best = (-1, None, None); bad = 0
    for step in range(1, STEPS + 1):
        pick = [(c, b[rng.integers(len(b))]) for c, b in (by[k] for k in rng.integers(len(by), size=batch))]
        with auto(): loss = F.cross_entropy(head(net(data.get([(i, rng.random()) for _, i in pick]))).float(), torch.tensor([c for c, _ in pick], device=DEV))
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(both.parameters(), 1.); o.step(); sch.step()
        if step % EVERY == 0:
            p = embed(net, data, valid, head); nll = -p[torch.arange(len(valid)), torch.tensor([y[i] for i in valid], device=DEV)].mean().item(); f = f1_score([y[i] for i in valid], p.argmax(1).cpu().numpy(), average="macro")
            if f - .01 * nll > best[0]: best = (f - .01 * nll, step, embed(net, data, test, head).exp().cpu().numpy()); bad = 0
            else: bad += 1
            if bad >= PATIENCE: break
    return best


def contrast(data, kind, lr, batch, exp, group, train, test, types, seed, steps=1200):
    """Two distant passages of one book attract each other; passages of unrelated books repel. Judged on books of unseen groups."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Reader(kind, exp, seed).to(DEV); proj = nn.Linear(net.width, 128).to(DEV); both = nn.ModuleList([net, proj]); o, sch = optimiser(both, lr, steps)
    def judge(use_proj):
        v = embed(net, data, test); v = proj(v).detach() if use_proj else v; v = v - v.mean((0, 1)); v = F.normalize(v, dim=-1)
        left, right = v[:, 0:6], v[:, 10:16]; sim = torch.einsum("aik,bjk->aibj", left, right).amax(3)          # passage of the first third -> closest passage of the last third
        own = torch.arange(len(test), device=DEV); hit = (sim.argmax(2) == own[:, None]).float().mean().item()
        m = F.normalize(v.mean(1), dim=1); s_ = m @ m.T; g = torch.tensor([group[i] for i in test], device=DEV); s_[g[:, None] == g[None]] = -9; near = s_.topk(3, 1).indices.cpu().numpy()
        same = np.mean([[types[test[b]] == types[a] for b in r] for a, r in zip(test, near)]); rand = np.mean([[types[a] == types[b] for b in test if group[a] != group[b]].count(True) / max(1, sum(group[a] != group[b] for b in test)) for a in test])
        return dict(same_book=round(hit, 4), chance_book=round(1 / len(test), 4), same_type=round(float(same), 4), chance_type=round(float(rand), 4))
    before = judge(False); groups = collections.defaultdict(list)
    for i in train: groups[group[i]].append(i)
    keys = list(groups)
    for step in range(steps):
        chosen = [groups[k][rng.integers(len(groups[k]))] for k in rng.choice(keys, batch, replace=False)]; a = rng.random(batch) * .45; b = .55 + rng.random(batch) * .45
        with auto(): za, zb = (proj(net(data.get(list(zip(chosen, p))))) for p in (a, b))
        za, zb = F.normalize(za.float(), dim=1), F.normalize(zb.float(), dim=1); logits = za @ zb.T / .07; t = torch.arange(batch, device=DEV); loss = (F.cross_entropy(logits, t) + F.cross_entropy(logits.T, t)) / 2
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(both.parameters(), 1.); o.step(); sch.step()
    return before, judge(True)


def main():
    docs = documents(); exp = gt.Experiment(Path("data/transfer")); g = [d["group"] for d in docs]; quick = "quick" in sys.argv
    done = {tuple(r["key"]) for r in map(json.loads, RESULTS.open())} if RESULTS.exists() and not quick else set()
    tasks = {"총서 구분": ([i for i, d in enumerate(docs) if d["series"] in ("고대", "신")], "series"), "12유형": (list(range(len(docs))), "type")}
    jobs = [("분류", t, k, f, sd) for sd in SEEDS for t in tasks for k in KINDS for f in range(5)] + [("대조", "작품", k, f, 1) for k in ("딱지본 사전학습", "KURE 미세조정") for f in range(5)]
    cache = {}; n = len(done); title = "4. 신경망 학습 (분류와 대조학습)"
    for job in jobs if not quick else [jobs[0], jobs[10], jobs[-1]]:
        if job in done: continue
        what, task, name, fold, seed = job; kind, lr, batch = KINDS[name]; began = time.time(); form = "kure" if kind == "kure" else "char"
        data = cache.setdefault(form, None) or cache.__setitem__(form, Passages(docs, form, exp)) or cache[form]
        if what == "분류":
            use, field = tasks[task]; names = sorted({docs[i][field] for i in use}); y = {i: names.index(docs[i][field]) for i in use}; gg = np.array([g[i] for i in use]); lab = np.array([y[i] for i in use])
            parts = [[use[j] for j in b] for _, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(lab, lab, gg)]
            test, valid = parts[fold], parts[(fold + 1) % 5]; train = [i for k in range(5) if k not in (fold, (fold + 1) % 5) for i in parts[k]]
            score, step, p = classify(data, kind, lr, batch, exp, y, train, valid, test, len(names), seed)
            row = dict(key=job, names=names, step=step, valid=round(score, 4), ids=[docs[i]["id"] for i in test], truth=[names[y[i]] for i in test], prob=np.round(p, 4).tolist())
            print(job, "step", step, "valid", round(score, 3), "test acc", round(float(np.mean([names[a] == b for a, b in zip(p.argmax(1), row["truth"])])), 3), f"{time.time() - began:.0f}s", flush=True)
        else:
            lab = np.array([d["type"] for d in docs]); parts = [b.tolist() for _, b in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(lab, lab, np.array(g))]; test = parts[fold]; train = [i for k in range(5) if k != fold for i in parts[k]]
            before, after = contrast(data, kind, lr, batch if kind == "kure" else 64, exp, g, train, test, lab.tolist(), seed); row = dict(key=job, before=before, after=after); print(job, before, after, f"{time.time() - began:.0f}s", flush=True)
        torch.cuda.empty_cache()
        if not quick:
            with RESULTS.open("a") as out: out.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1; progress("4-neural", title, n, len(jobs), unit="모델")
    if not quick: progress("4-neural", title, len(jobs), len(jobs), "done", "모델")


if __name__ == "__main__":
    main()
