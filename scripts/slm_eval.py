"""Study ⑪, stage E: the performance evaluation of the release SLM (EXPERIMENT_SLM.md §10).

    slm_eval.py MODEL        MODEL: release (the release adapter), small (the best 2.1B Kanana fold-0 run of stage A, same representation),
                             zero (the release's base model with its own tokenizer and no training)

On study ⑥'s fold-0 test books (63) it runs, per model, and saves each test as it ends (data/slm/eval/<MODEL>.json; done tests are skipped):
  E1 bpc      per-book BPC of the first 40,000 characters (release/small: copied from select.jsonl, the same computation)
  E2 t3t4     NLL margins on the T3 and T4 items (release/small: copied from select.jsonl)
  E3 order    600 story items, harder than T2: near distractors (the 100 characters after a point 1,000-3,000 characters on), and
              600 order items: a 200-character continuation against the same with its halves swapped
  E4 write    120 test-book prompts (200 characters): a sampled continuation of 300 characters (T 0.9, top-p 0.95) and a greedy one of 100
  E5 recall   120 training-book prompts: the greedy continuation of 100 characters, against the true one (memorization)
  E7 errors   300 test passages of 300 characters with 3 confusion-pair changes each (as T4): the surprisal of every character
The CPU summary (bootstrap, calibration, detectability, the error-finding AUC against a character trigram) is slm_eval_report.py.
GPU ≤ 20 GB. Run from the repository root with PYTHONPATH=scripts."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")]
import json, math, re, sys, time
import numpy as np, torch, torch.nn.functional as F
from pathlib import Path
import slm_common as sc, slm_select as ss, slm_distill as sd

OUT = Path("data/slm/eval"); REL = Path(os.environ.get("SLM_REL", "runs/slm/release")); SMOKE = os.environ.get("SLM_SMOKE") == "1"
N = dict(order=600, write=120, recall=120, errors=300) if not SMOKE else dict(order=10, write=3, recall=3, errors=5)


def rows():
    return [json.loads(l) for l in open("data/slm/select.jsonl", encoding="utf-8")]


def load(which):
    """(model, select.jsonl row or None, description)."""
    card = json.loads((REL / "card.json").read_text(encoding="utf-8"))
    if which == "release":
        m = sd.model("slm"); return m, next(r for r in rows() if r["key"] == card["source_run"]), f"release ({card['source_run']})"
    if which == "zero":
        m = sd.model("base"); return m, None, f"{card['config']['model']}, R1, untrained"        # a fresh LoRA has b = 0: the base model itself
    small = [r for r in rows() if r.get("status") == "done" and r["config"]["model"].startswith("kanana-2.1b") and r["stage"] in ("A1", "A2", "A3", "A4", "A4old")
             and r["config"].get("fold", 0) == 0 and r["config"].get("rep") == card["config"]["rep"]]       # the best 2.1B Kanana run of stage A with the release's representation
    best = min(small, key=lambda r: r["bpc_mean"]); cfg = dict(best["config"]); m = ss.Slm(cfg); m.adapt()
    state = torch.load(Path("runs/slm") / f"{best['key']}.pt", map_location="cpu", weights_only=False); state.pop("_extra", None); names = dict(m.net.named_parameters())
    with torch.no_grad():
        for n, v in state.items(): names[n].copy_(v.to(names[n].device, names[n].dtype))
    return m, best, f"{cfg['model']} {cfg['rep']} r{cfg['r']} ({best['key']})"


def cont_nll(m, head, conts):
    """NLL (nats) of each continuation after the same head, and its length in characters."""
    h = m.rep.encode(head); out = []
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        for c in conts:
            ids = m.rep.encode(head + c); k = 0
            while k < min(len(h), len(ids)) and h[k] == ids[k]: k += 1          # the shared prefix; the rest is scored
            k = max(1, min(k, len(ids) - 1)); x = torch.tensor([ids], device="cuda")
            lp = torch.log_softmax(m.net(input_ids=x[:, :-1]).logits[0, k - 1:].float(), -1); y = x[0, k:]
            out.append(-float(lp[torch.arange(len(y), device="cuda"), y].sum()))
    return out


def greedy(m, prompt, n):
    x = m.ids(prompt)[None].to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), do_sample=False, pad_token_id=m.tok.eos_token_id)
    return m.rep.decode(y[0, x.shape[1]:].tolist())[:n]


def surprisal(m, t):
    """Per-character surprisal (bits) for ranking: every character a token's decoding adds gets that token's bits (a character split over
    several tokens gets their sum), so a multi-character token marks all of its characters and no tokenizer is favoured by position."""
    ids = m.rep.encode(t); x = torch.tensor([ids], device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
        lp = torch.log_softmax(m.net(input_ids=x[:, :-1]).logits[0].float(), -1)
    bits = (-lp[torch.arange(len(ids) - 1, device="cuda"), x[0, 1:]] / math.log(2)).tolist()
    s = np.zeros(len(t)); prev = len(m.rep.decode(ids[:1])); pend = 0.
    for k in range(1, len(ids)):
        cur = len(m.rep.decode(ids[:k + 1])); pend += bits[k - 1]
        if cur > prev and "\ufffd" not in m.rep.decode(ids[:k + 1])[prev:cur]:
            s[prev:min(cur, len(t))] = pend; pend = 0.; prev = cur
    return s.round(3).tolist()


def main():
    which = sys.argv[1]; assert which in ("release", "small", "zero"); OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{which}{'.smoke' if SMOKE else ''}.json"
    res = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    save = lambda: path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    torch.cuda.set_per_process_memory_fraction(min(1., ss.LIMIT / torch.cuda.get_device_properties(0).total_memory)); torch.set_float32_matmul_precision("high")
    docs, texts, test, train = sc.load_data(0); valid, train = sc.hold_out(docs, train, 0)
    t3, t4 = sc.items(texts, test)
    if SMOKE: test = test[:3]
    m, row, desc = load(which); m.net.eval(); res["model"] = desc; res.setdefault("books", [docs[i]["id"] for i in test]); began = time.time()
    print(time.strftime("%F %T"), which, desc, flush=True)
    if "bpc" not in res:
        res["bpc"] = row["bpc"] if row and not SMOKE else [round(m.bpc(texts[i][:40000]), 4) for i in test]; save(); print("E1", np.mean(res["bpc"]), flush=True)
    if "t3t4" not in res:
        if row and not SMOKE: res["t3t4"] = dict(t3=row["t3_margin"], t4=row["t4_margin"])
        else:
            a, b = (t3[:10], t4[:10]) if SMOKE else (t3, t4); res["t3t4"] = dict(t3=ss.pairs(m, a)[1], t4=ss.pairs(m, b)[1])
        save(); print("E2", np.mean(np.array(res["t3t4"]["t3"]) > 0), np.mean(np.array(res["t3t4"]["t4"]) > 0), flush=True)
    if "order" not in res:
        rng = np.random.default_rng(21); near, order = [], []
        while len(near) < N["order"]:
            b = int(test[rng.integers(len(test))]); t = texts[b]
            if len(t) < 4200: continue
            a = int(rng.integers(len(t) - 3600)); far = [a + 400 + int(d) for d in rng.integers(1000, 3000, 4)]
            v = cont_nll(m, t[a:a + 400], [t[q:q + 100] for q in (a + 400, *far)]); near.append(dict(book=b, at=a, nll=[round(q, 3) for q in v]))
        while len(order) < N["order"]:
            b = int(test[rng.integers(len(test))]); t = texts[b]; a = int(rng.integers(len(t) - 700)); c = t[a + 400:a + 600]
            v = cont_nll(m, t[a:a + 400], [c, c[100:] + c[:100]]); order.append(dict(book=b, at=a, nll=[round(q, 3) for q in v]))
        res["order"] = dict(near=near, order=order); save()
        print("E3", np.mean([int(np.argmin(r["nll"]) == 0) for r in near]), np.mean([int(r["nll"][0] < r["nll"][1]) for r in order]), flush=True)
    if "write" not in res:
        rng = np.random.default_rng(22); torch.manual_seed(7); out = []
        for k in range(N["write"]):
            b = int(test[rng.integers(len(test))]); t = texts[b]; a = int(rng.integers(len(t) - 600)); p = t[a:a + 200]
            out.append(dict(book=b, at=a, real=t[a + 200:a + 500], sample=m.write(p, 300), greedy=greedy(m, p, 100)))
        res["write"] = out; save(); print("E4", len(out), round(time.time() - began), flush=True)
    if "recall" not in res:
        rng = np.random.default_rng(23); out = []
        for k in range(N["recall"]):
            b = int(train[rng.integers(len(train))]); t = texts[b]; a = int(rng.integers(len(t) - 400)); p = t[a:a + 200]
            out.append(dict(book=b, at=a, real=t[a + 200:a + 300], greedy=greedy(m, p, 100)))
        res["recall"] = out; save(); print("E5", len(out), round(time.time() - began), flush=True)
    if "errors" not in res:
        rng = np.random.default_rng(24); known = {c for t in texts for c in t if sc.is_syll(c)}; out = []
        while len(out) < N["errors"]:
            b = int(test[rng.integers(len(test))]); t = texts[b]; a = int(rng.integers(len(t) - 300)); p = list(t[a:a + 300])
            spots = [i for i in range(20, 300) if sc.is_syll(p[i]) and sc.swaps(p[i], known)]
            if len(spots) < 30: continue
            at = sorted(int(i) for i in rng.choice(spots, 3, replace=False))
            for i in at: s = sc.swaps(p[i], known); p[i] = s[int(rng.integers(len(s)))][0]
            q = "".join(p); out.append(dict(book=b, at=a, text=q, errors=at, bits=surprisal(m, q)))
        res["errors"] = out; save(); print("E7", len(out), round(time.time() - began), flush=True)
    res["seconds"] = round(time.time() - began); res["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2); save()
    print(time.strftime("%F %T"), which, "done", res["seconds"], "s", res["peak_gb"], "GB", flush=True)


if __name__ == "__main__":
    main()
