"""Study ⑪ stage C (EXPERIMENT_SLM.md §5): distil the two 31B teachers' readings into the SLM, on study ⑥'s fold 0 (test = 63 books;
training = the other four parts). One arm per call; results are appended to data/slm/distill_runs.jsonl (an arm already there is skipped).

  slm_distill.py prep            CPU: the inputs in the SLM's own spelling (Hanyang PUA, no Chinese characters), aligned to the teachers' text
  slm_distill.py <arm>           GPU (20 GB cap): one arm of ARMS

C-b (pair given, one of 15 tie types; scored by comparing the 15 log-probabilities, no generation):
  Cb-zero-slm / Cb-zero-base    prompt only: the release SLM / the same base model without the ddakjibon adaptation
  Cb-sft-slm  / Cb-sft-base     SFT on the training items (gold = the type both teachers gave), then scored
C-a (open reading of the first 6,000 characters; greedy JSON; strict format check by ⑩'s checker; name Jaccard and tie F1 against each teacher):
  Ca-zero-slm                   prompt only
  Ca-sft-slm-gemma / Ca-sft-slm-qwen / Ca-sft-base-gemma   SFT on one teacher's restricted readings of the training books
The release SLM is runs/slm/release/ (scripts/slm_release.py). The base control is the same base model with its own tokenizer (R1) and a fresh
LoRA of the same rank. Both see the same SLM-spelling text. Run from the repository root with PYTHONPATH=scripts and PYTHONHASHSEED=0."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")]
import gc, json, math, re, subprocess, sys, time, traceback, unicodedata
from pathlib import Path
import numpy as np

OUT = Path("data/slm"); RUNS = Path(os.environ.get("SLM_RUNS", OUT / "distill_runs.jsonl")); INPUTS = OUT / "distill_inputs.jsonl"; REL = Path(os.environ.get("SLM_REL", "runs/slm/release"))
SMOKE = int(os.environ.get("SLM_SMOKE", "0"))     # > 0: that many training and test examples (a check of the code, not a result)
TYPES = ["어버이와 자식", "해침", "도움", "부부", "주인과 하인", "동기간", "벗", "정혼·연인", "전쟁 상대", "군신", "상관과 부하", "스승과 제자", "친척", "첩과 남편", "기타"]
ASK_B = "다음은 옛 소설의 한 대목이다.\n\n{p}\n\n이 대목에서 '{a}'와(과) '{b}'의 관계는 다음 가운데 무엇인가: " + ", ".join(TYPES) + ".\n관계: "
HEAD_A = ("다음은 1910~30년대 한국에서 나온 책 한 권의 앞부분이다. 옛 표기를 그대로 읽고, 본문에 실제로 있는 내용만으로 판단하라.\n\n<본문>\n{}\n</본문>\n\n"
          "중요한 인물을 12명까지 중요한 순서로 적고(people: name, who, sex, side), 인물 사이의 관계를 18개까지 적어라(ties: a, b, quote, what, tie). "
          "quote는 본문을 글자 그대로 15~40자 옮긴다. sex는 남, 여, 알 수 없음 가운데 하나, side는 중심인물, 돕는 편, 해치는 편, 양쪽 다 아님 가운데 하나다. "
          "tie는 다음 가운데 하나다: " + ", ".join(TYPES) + ". JSON 하나로만 답하라.\n")
ARMS = {"Cb-zero-slm": ("b", "slm", None), "Cb-zero-base": ("b", "base", None), "Cb-sft-slm": ("b", "slm", "agreed"), "Cb-sft-base": ("b", "base", "agreed"),
        "Ca-zero-slm": ("a", "slm", None), "Ca-sft-slm-gemma": ("a", "slm", "gemma"), "Ca-sft-slm-qwen": ("a", "slm", "qwen"), "Ca-sft-base-gemma": ("a", "base", "gemma")}
# follow-up D1 (12-28, EXPERIMENT_SLM.md §19): both teachers' readings of each training book as two SFT examples (twice the examples)
ARMS["Ca-sft-slm-both"] = ("a", "slm", "both")
# follow-up D2 (12-28, §22): each training book as its whole opening and its two halves (split at half the syllables; each half's reading is
# the teacher's reading restricted to the names and quotes found in that half), three examples a book without running the teachers again
ARMS.update({f"Ca-sft-slm-{t}-split": ("a", "slm", f"{t}+split") for t in ("gemma", "qwen")})


def halves(b, teacher, flat):
    """[(SLM text, reading)] for the whole opening and its two halves."""
    from slm_distill_data import restrict
    label = b[f"label_{teacher}"]; key = flat(b["prefix"], ready=True); h = len(key) // 2
    cum = np.cumsum([len(flat(c)) for c in b["slm_text"]]); cut = int(np.searchsorted(cum, h)) + 1
    out = [(b["slm_text"], label)]
    for k, t in ((key[:h], b["slm_text"][:cut]), (key[h:], b["slm_text"][cut:])): out.append((t, restrict(label, k, None)))
    return out
SFT = dict(lr=1e-4, epochs=2, accum=8, warmup=10)       # fixed before the runs; no validation split (the test books are never seen)
# follow-up F5 (12-27, EXPERIMENT_SLM.md §15): SLM_EPOCHS changes the SFT epochs; SLM_PREFILL=1 loads the arm's saved SFT parts instead of training and
# starts every C-a answer with PREFILL (the greedy path otherwise closes the people list at once); SLM_TAG is added to the run key
SFT["epochs"] = int(os.environ.get("SLM_EPOCHS", SFT["epochs"])); PREFILL_ON = os.environ.get("SLM_PREFILL") == "1"; TAG = os.environ.get("SLM_TAG", "")
PREFILL = '{"people":[{"name":"'
LIMIT = 20e9


# ---------------------------------------------------------------- prep (CPU)

def slm_spelling(text, title):
    """The SLM's training spelling (dh_neural.raw_texts) without its 3% cuts: page marks, Chinese characters and \\r out, title words as ○."""
    from dh_neural import TAIL
    t = re.sub(r"^\s*\d{8}\s*$", "", text, flags=re.M); t = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\r]", "", t); t = re.sub(r"\(\s*\)", "", t)
    for w in re.findall(r"[가-힣]{2,}", re.sub(r"\(.*?\)", "", title)):
        for n in (w, TAIL.sub("", w)):
            if len(n) >= 2: t = t.replace(n, "○" * len(n))
    return re.sub(r"\n\s*\n+", "\n", t)


def anchor(key, q, n=24):
    """(start, end) in key of the syllables q, by short anchors at each end (title words masked differently break a whole-passage match):
    the first window of n syllables that is found, then the last one found after it; None when either end is missing."""
    if len(q) < 2 * n: return (key.find(q), key.find(q) + len(q)) if q and key.find(q) >= 0 else None
    for k in range(0, len(q) // 2 - n, n):
        s = key.find(q[k:k + n])
        if s >= 0: s -= k; break
    else: return None
    for k in range(len(q), len(q) // 2 + n, -n):
        e = key.find(q[k - n:k], max(0, s))
        if e >= 0: e += n + (len(q) - k); break
    else: return None
    return (max(0, s), e) if 0 < e - s < 1.5 * len(q) else None


def prep():
    """For each book: the SLM-spelling opening that covers the same syllables as the teachers' 6,000-character prefix; for each tie item:
    the SLM-spelling passage over the same syllables (located through genre_reuse.flat, which ignores spelling variants). Falls back to
    the teachers' text when a passage is not found (counted)."""
    from dh_data import documents
    from genre_reuse import flat
    docs = {d["id"]: d for d in documents()}; raw = {d["record_id"]: d["text"] for d in map(json.loads, open("data/processed/documents.jsonl", encoding="utf-8")) if d["record_id"] in docs}
    cache = {}; count = lambda c: cache.setdefault(c, len(flat(c)))
    books = {}; rows = []; lost = 0
    for line in open(OUT / "distill.jsonl", encoding="utf-8"):
        r = json.loads(line); t = slm_spelling(raw[r["doc"]], docs[r["doc"]]["title"]); cum = np.cumsum([count(c) for c in t]); key = flat(t)
        books[r["doc"]] = (t, cum, key)
        need = len(flat(r["prefix"], ready=True)); n = int(np.searchsorted(cum, need)) + 1
        rows.append(dict(kind="a", doc=r["doc"], text=t[:n], syll_teacher=need, syll_slm=int(cum[min(n, len(cum)) - 1]), chars=n, drift=round(abs(len(key) - int(cum[-1])) / max(1, len(key)), 4)))
    for line in open(OUT / "tie_items.jsonl", encoding="utf-8"):
        it = json.loads(line); t, cum, key = books.get(it["doc"], (None, None, None)); q = flat(it["passage"], ready=True); span = anchor(key, q) if key is not None else None
        if span is None: lost += 1; rows.append(dict(kind="b", doc=it["doc"], a=it["a"], b=it["b"], text=it["passage"], found=False)); continue
        i0, i1 = int(np.searchsorted(cum, span[0] + 1)), int(np.searchsorted(cum, span[1])) + 1
        seg = t[i0:i1]; c2 = np.cumsum([count(c) for c in seg]); k2 = flat(seg); sp = {}
        for w in ("a", "b"):                                   # the name as the SLM's text spells it (old letters in PUA), when it occurs there
            fw = flat(it[w], ready=True); at = k2.find(fw) if fw else -1
            sp[w] = seg[int(np.searchsorted(c2, at + 1)):int(np.searchsorted(c2, at + len(fw))) + 1] if at >= 0 else it[w]
        rows.append(dict(kind="b", doc=it["doc"], a=it["a"], b=it["b"], a_slm=sp["a"], b_slm=sp["b"], text=seg, found=True))
    with open(INPUTS, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    a = [r for r in rows if r["kind"] == "a"]
    print(json.dumps(dict(books=len(a), mean_chars=round(float(np.mean([r["chars"] for r in a]))), max_drift=max(r["drift"] for r in a), items=len(rows) - len(a), passages_not_found=lost), ensure_ascii=False))


# ---------------------------------------------------------------- data

def load():
    from genre_reuse import flat
    books = [json.loads(l) for l in open(OUT / "distill.jsonl", encoding="utf-8")]; items = [json.loads(l) for l in open(OUT / "tie_items.jsonl", encoding="utf-8")]
    inp = [json.loads(l) for l in open(INPUTS, encoding="utf-8")]; ia = {r["doc"]: r["text"] for r in inp if r["kind"] == "a"}; ib = [r for r in inp if r["kind"] == "b"]
    assert len(ib) == len(items) and all(x["doc"] == y["doc"] and x["a"] == y["a"] for x, y in zip(ib, items)), "run prep again"
    for b in books: b["slm_text"] = ia[b["doc"]]
    for it, x in zip(items, ib): it["slm_passage"], it["a_slm"], it["b_slm"] = x["text"], x.get("a_slm", it["a"]), x.get("b_slm", it["b"])
    return books, items, flat


def target(label):
    """A teacher's restricted reading as the answer text, in the teachers' own field order."""
    people = [{k: p[k] for k in ("name", "who", "sex", "side")} for p in label["people"]]
    ties = [{k: t[k] for k in ("a", "b", "quote", "what", "tie")} for t in label["ties"]]
    return json.dumps({"people": people, "ties": ties}, ensure_ascii=False, separators=(",", ":"))


# ---------------------------------------------------------------- model

def model(which):
    """(Slm, setting): the release SLM with its trained parts loaded, or the same base model with R1 and a fresh LoRA of the same rank."""
    import torch, slm_select as ss
    card = json.loads((REL / "card.json").read_text(encoding="utf-8")); cfg = dict(card["config"])
    if which == "base": cfg.update(rep="R1", emb=False, seed=1)
    m = ss.Slm(cfg); groups = m.adapt()
    if which == "slm":
        state = torch.load(REL / "adapter.pt", map_location="cpu", weights_only=False); state.pop("_extra", None); names = dict(m.net.named_parameters()); miss = [n for n in state if n not in names]
        assert not miss, f"release parameters not in the model: {miss[:3]}"
        with torch.no_grad():
            for n, v in state.items(): names[n].copy_(v.to(names[n].device, names[n].dtype))
    m.groups = groups; m.setting = cfg; return m


def seq_logp(m, head, cont):
    """Sum and mean log-probability of the token list cont after head (logits only for the last positions)."""
    import torch
    x = torch.tensor([head + cont], device="cuda"); lp = torch.log_softmax(m.net(input_ids=x, logits_to_keep=len(cont) + 1).logits[0, :-1].float(), -1)
    v = lp[torch.arange(len(cont), device="cuda"), torch.tensor(cont, device="cuda")]; return float(v.sum()), float(v.mean())


def choose(m, it):
    import torch
    head = m.rep.encode(ASK_B.format(p=it["slm_passage"], a=it["a_slm"], b=it["b_slm"])); out = []
    with torch.no_grad():
        for t in TYPES: out.append(seq_logp(m, head, m.rep.encode(t)))
    return TYPES[int(np.argmax([s for s, _ in out]))], TYPES[int(np.argmax([u for _, u in out]))]


def sft(m, pairs, log):
    """LoRA (and, for the SLM, its new token rows) trained further on (prompt, answer) pairs; loss on the answer and the end token only.
    Gradient checkpointing, one sequence at a time, SFT['accum'] sequences per step, AdamW with the moments on the CPU when the model is 8B."""
    import torch, torch.nn as nn, slm_select as ss
    ps = [p for g in m.groups for p in g["params"]]; big = m.setting["model"] == "kanana-8b-instruct"
    opt = (ss.CpuAdamW if big else torch.optim.AdamW)(m.groups, lr=SFT["lr"], weight_decay=.01)
    m.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.net.config.use_cache = False; m.net.train()
    eos = m.tok.eos_token_id; rng = np.random.default_rng(1); order = [i for _ in range(SFT["epochs"]) for i in rng.permutation(len(pairs))]
    steps = math.ceil(len(order) / SFT["accum"]); curve = []; began = time.time(); run = 0.
    for k in range(steps):
        for q in opt.param_groups: q["lr"] = SFT["lr"] * min(1, (k + 1) / SFT["warmup"]) * (1 - k / steps)
        opt.zero_grad(set_to_none=True); batch = order[k * SFT["accum"]:(k + 1) * SFT["accum"]]; tot = 0.
        for i in batch:
            head, ans = pairs[i]; y = ans + [eos]; x = torch.tensor([head + y], device="cuda")
            logits = m.net(input_ids=x, logits_to_keep=len(y) + 1).logits[0, :-1].float()
            loss = nn.functional.cross_entropy(logits, torch.tensor(y, device="cuda")) / len(batch); loss.backward(); tot += loss.item()
        nn.utils.clip_grad_norm_(ps, 1.); opt.step(); run = tot if k == 0 else .9 * run + .1 * tot
        if k % 10 == 0 or k == steps - 1:
            curve.append((k, round(run, 4))); log(f"    sft {k}/{steps} loss {run:.4f} {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
            progress(f"{m.arm} SFT", k + 1, steps)
    m.net.gradient_checkpointing_disable(); m.net.config.use_cache = True; m.net.eval()
    return dict(steps=steps, sequences=len(order), curve=curve, seconds=round(time.time() - began))


def progress(title, done, total):
    subprocess.run(["python3", "scripts/job_progress.py", "slm-distill", "--session", "딱지본 SLM 제작", "--title", title, "--done", str(done), "--total", str(total), "--unit", "단계", "--state", "running"], check=False)


# ---------------------------------------------------------------- C-a scoring

def parse(text):
    """The first balanced {...} of the reply as JSON, or None."""
    s = text.find("{"); depth = 0
    if s < 0: return None
    for k in range(s, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            try: return json.loads(text[s:k + 1])
            except Exception: return None
    return None


def strict(outputs):
    """⑩ C1's strict types (rust_lang_study/c1c2, mode diag-output) on each parsed reply: 'ok', 'link: …' or 'parse error: …'."""
    exe = Path("rust_lang_study/c1c2/target/release/c1_schema")
    if not exe.exists(): return None
    tmp = OUT / "distill_strict_input.jsonl"; tmp.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outputs), encoding="utf-8")
    return subprocess.run([str(exe), "diag-output", str(tmp)], capture_output=True, text=True, check=True).stdout.splitlines()


def agree(pred, label, flat, prefix):
    from slm_distill_data import restrict, keys, jaccard, tie_f1
    p = restrict(pred, flat(prefix, ready=True), prefix); (pn, pt), (ln, lt) = keys(p), keys(label)
    return jaccard(pn, ln), tie_f1(pt, lt), len(p["people"]), len(p["ties"])


def clean(o):
    """A parsed reply reduced to the fields restrict() and keys() read; anything malformed is dropped (counted by the strict check)."""
    ok = lambda d, ks: isinstance(d, dict) and all(isinstance(d.get(k), str) for k in ks)
    return {"people": [p for p in (o or {}).get("people", []) if ok(p, ("name",))] if isinstance((o or {}).get("people"), list) else [],
            "ties": [t for t in (o or {}).get("ties", []) if ok(t, ("a", "b", "quote", "tie"))] if isinstance((o or {}).get("ties"), list) else []}


# ---------------------------------------------------------------- run

def run(arm):
    import torch
    done = {json.loads(l)["key"] for l in RUNS.open()} if RUNS.exists() else set()
    if arm + TAG in done: print(arm + TAG, "already done"); return
    task, which, teacher = ARMS[arm]; began = time.time(); log = lambda s: print(time.strftime("%T"), s, flush=True)
    torch.cuda.set_per_process_memory_fraction(min(1., LIMIT / torch.cuda.get_device_properties(0).total_memory)); torch.manual_seed(1)
    books, items, flat = load(); train_b = [b for b in books if b["fold"] != 0]; test_b = [b for b in books if b["fold"] == 0]
    train_i = [it for it in items if it["fold"] != 0]; test_i = [it for it in items if it["fold"] == 0]
    if SMOKE: train_b, test_b, train_i, test_i = train_b[:SMOKE], test_b[:SMOKE], train_i[:SMOKE * 4], test_i[:SMOKE * 4]
    m = model(which); m.arm = arm; torch.cuda.reset_peak_memory_stats(); row = dict(key=arm + TAG, task=task, model=which, teacher=teacher, setting=m.setting)
    log(f"{arm} {m.setting}")
    try:
        if teacher and PREFILL_ON:
            src = Path("runs/slm/distill" + ("" if REL.name == "release" else "_" + REL.name)) / f"{arm}.pt"; state = torch.load(src, map_location="cpu"); names = dict(m.net.named_parameters())
            with torch.no_grad():
                for n, v in state.items(): names[n].copy_(v.to(names[n].device, names[n].dtype))
            row["loaded"] = str(src); row["prefill"] = PREFILL
        elif teacher:
            if task == "b": pairs = [(m.rep.encode(ASK_B.format(p=it["slm_passage"], a=it["a_slm"], b=it["b_slm"])), m.rep.encode(it["gold"])) for it in train_i]
            elif teacher.endswith("+split"): pairs = [(m.rep.encode(HEAD_A.format(x)), m.rep.encode(target(y))) for b in train_b for x, y in halves(b, teacher.split("+")[0], flat)]
            else: pairs = [(m.rep.encode(HEAD_A.format(b["slm_text"])), m.rep.encode(target(b[f"label_{t}"]))) for b in train_b for t in (("gemma", "qwen") if teacher == "both" else (teacher,))]
            row["prompt_tokens_max"] = max(len(h) for h, _ in pairs); row["answer_tokens_mean"] = round(float(np.mean([len(a) for _, a in pairs])), 1)
            row["sft"] = sft(m, pairs, log)
            if not SMOKE:                 # the trained parts, for the web page (slm_serve.py) and later reuse; runs/ is not in git
                keep = Path("runs/slm/distill" + ("" if REL.name == "release" else "_" + REL.name)); keep.mkdir(parents=True, exist_ok=True)
                torch.save({n: q.detach().cpu() for n, q in m.net.named_parameters() if q.requires_grad}, keep / f"{arm}{TAG}.pt"); row["saved"] = str(keep / f"{arm}{TAG}.pt")
        if task == "b":
            ans = []
            for k, it in enumerate(test_i):
                s_, u_ = choose(m, it); ans.append(dict(doc=it["doc"], gold=it["gold"], by_sum=s_, by_mean=u_))
                if k % 50 == 0: progress(f"{arm} 시험", k + 1, len(test_i))
            acc = lambda key: round(float(np.mean([a[key] == a["gold"] for a in ans])), 4)
            boot = np.random.default_rng(0); hit = np.array([a["by_sum"] == a["gold"] for a in ans], float); bs = [hit[boot.integers(0, len(hit), len(hit))].mean() for _ in range(2000)]
            row.update(items=len(ans), acc_sum=acc("by_sum"), acc_mean=acc("by_mean"), acc_sum_ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                       majority=round(float(max(np.mean([a["gold"] == t for a in ans]) for t in TYPES)), 4), answers=ans)
        else:
            outs = []
            for k, b in enumerate(test_b):
                x = torch.tensor([m.rep.encode(HEAD_A.format(b["slm_text"]) + (PREFILL if PREFILL_ON else ""))], device="cuda")
                with torch.inference_mode(): y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=1500, do_sample=False, pad_token_id=m.tok.eos_token_id)
                reply = (PREFILL if PREFILL_ON else "") + m.rep.decode(y[0, x.shape[1]:].tolist()); o = parse(reply); outs.append(dict(doc=b["doc"], reply=reply, parsed=o is not None, output=o))
                progress(f"{arm} 판독", k + 1, len(test_b))
            chk = strict([o["output"] if o["parsed"] else {} for o in outs]); res = {}
            for t in ("gemma", "qwen"):
                sc = [agree(clean(o["output"]), b[f"label_{t}"], flat, b["prefix"]) for o, b in zip(outs, test_b)]
                res[t] = dict(name_jaccard=round(float(np.mean([s[0] for s in sc])), 4), tie_f1=round(float(np.mean([s[1] for s in sc])), 4),
                              people_kept=round(float(np.mean([s[2] for s in sc])), 2), ties_kept=round(float(np.mean([s[3] for s in sc])), 2))
            row.update(books=len(outs), parsed=round(float(np.mean([o["parsed"] for o in outs])), 4), strict_ok=None if chk is None else round(float(np.mean([c == "ok" for c in chk])), 4),
                       strict=chk, agreement=res, bar=json.load(open(OUT / "distill_baseline.json"))["bar_80pct"], outputs=outs)
        row.update(status="done")
    except torch.cuda.OutOfMemoryError as e:
        row.update(status="skipped: memory", error=str(e)[:300], where=traceback.format_exc().splitlines()[-8:])
    row.update(peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), seconds=round(time.time() - began))
    with RUNS.open("a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log({k: v for k, v in row.items() if k not in ("answers", "outputs", "strict", "sft")})


if __name__ == "__main__":
    sys.argv[1:] or sys.exit(__doc__)
    prep() if sys.argv[1] == "prep" else run(sys.argv[1])
