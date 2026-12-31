"""Study ⑪ §39 (12-31): efficient training and inference techniques compared on the release models (8B, and the 2.1B in the same setting).
Rows go to data/slm/efficiency.jsonl (ignored) and data/slm/efficiency.json (tracked). Our GPU limit is 20 GB (memory fraction).

  train   one training step (16 x 512 tokens, the release setting: gradient checkpointing, 16 micro-batches on 8B; none x 4 on 2.1B) with:
          attention eager / sdpa (default); torch.compile; 8-bit AdamW (Dettmers et al. 2022, arXiv:2110.02861); Liger kernels (Hsu et al. 2024) if installed
  infer   8B on the GPU: KV cache on/off; batch 1/4/16 generation throughput; speculative decoding with the 2.1B (4-bit) as draft
          (Leviathan et al. 2023, arXiv:2211.17192; greedy verification, so the output must equal plain greedy); attention eager / sdpa prefill
  decode  8B, 100 prompts (200 characters of a test book), 150 new tokens: greedy, greedy + repetition penalty 1.15 (the page's default, Keskar
          et al. 2019), beam 4, top-k 40, nucleus .95 (Holtzman et al. 2020), typical .95 (Meister et al. 2023), min-p .05 (Nguyen et al. 2024),
          contrastive search a=.6 k=4 (Su et al. 2022). Against the book's own next characters: bits/char under the model (Holtzman's gap),
          rep8 (repeated 8-character strings, as G1; Welleck et al. 2020's seq-rep-n on characters), loops (rep8 > .5), old-Hangul share, speed
  cpu     the 2.1B and 8B on the CPU: threads 4 / 8, bf16 / fp32, dynamic int8 (torch.ao) for the 2.1B: speed and BPC change
slm_efficiency.py train|infer|decode|cpu [--smoke]"""
import os, sys; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import gc, json, time
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
OUT = Path("data/slm"); LIMIT = 20e9; SLM8, SLM21 = "runs/slm/public", "runs/slm/compute_21b"; SMOKE = "--smoke" in sys.argv
TEXT = lambda: open("data/processed/test.txt", encoding="utf-8").read()[:400000]


def put(row):
    row["at"] = time.strftime("%F %T"); row["smoke"] = SMOKE; print(json.dumps(row, ensure_ascii=False), flush=True)
    with open(OUT / "efficiency.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows = [json.loads(l) for l in open(OUT / "efficiency.jsonl", encoding="utf-8") if not json.loads(l).get("smoke")]
    (OUT / "efficiency.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def cuda():
    import torch; torch.cuda.set_per_process_memory_fraction(min(1., LIMIT / torch.cuda.get_device_properties(0).total_memory)); return torch


def peak():
    import torch; return round(torch.cuda.max_memory_allocated() / 1e9, 2)


def free():
    import torch; gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()


# ------------------------------------------------------------------ training techniques
def step_bench(net, x16, micro, opt, reps=3):
    import torch
    for rep in range(reps):
        if rep == 1: torch.cuda.synchronize(); t0 = time.time()
        for xs in x16.chunk(micro):
            with torch.autocast("cuda", torch.bfloat16): (net(input_ids=xs, labels=xs).loss / micro).backward()
        opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); s = (time.time() - t0) / (reps - 1); return dict(step_s=round(s, 3), tokens_s=round(16 * 512 / s))


def train():
    torch = cuda(); from ddakjibon_slm import load
    text = TEXT()
    try: import liger_kernel; liger = True
    except ImportError: liger = False
    for folder, name, ckpt, micro in ((SLM21, "2.1B", False, 4), (SLM8, "8B", True, 16)):
        variants = [("sdpa (기준)", {}), ("eager", dict(attn="eager")), ("torch.compile", dict(compile=True)), ("8-bit AdamW", dict(opt8=True))] + ([("Liger", dict(liger=True))] if liger else [])
        for label, v in variants:
            free(); put(one_train(folder, name, ckpt, micro, label, v, text)); free()
            if v.get("liger") or SMOKE: break     # Liger patches the model classes for the rest of the process


def one_train(folder, name, ckpt, micro, label, v, text):
    import torch; from ddakjibon_slm import load
    row = dict(mode="train", model=name, variant=label, ckpt=ckpt, micro_batches=micro)
    try:
        if v.get("liger"):
            from liger_kernel.transformers import apply_liger_kernel_to_llama
            apply_liger_kernel_to_llama(rope=True, rms_norm=True, swiglu=True, cross_entropy=False, fused_linear_cross_entropy=False)   # our output layer is custom (new rows)
        slm = load(folder, device="cuda"); net = slm.net
        if v.get("attn"): net.config._attn_implementation = v["attn"]
        for n, p in net.named_parameters(): p.requires_grad_(n.endswith((".a", ".b", ".new")))
        ps = [p for p in net.parameters() if p.requires_grad]
        if v.get("opt8"): import bitsandbytes as bnb; opt = bnb.optim.AdamW8bit(ps, lr=1e-5)
        else: opt = torch.optim.AdamW(ps, lr=1e-5)
        if ckpt: net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); net.config.use_cache = False
        net.train(); ids = torch.tensor(slm.rep.encode(text)); x16 = torch.stack([ids[i * 512:(i + 1) * 512] for i in range(16)]).cuda()
        run = torch.compile(net) if v.get("compile") else net
        row.update(step_bench(run, x16, micro, opt, reps=4 if v.get("compile") else 3), status="ok", peak_gb=peak())
    except torch.cuda.OutOfMemoryError: row.update(status="oom")
    except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:240])
    return row


# ------------------------------------------------------------------ inference techniques
def spec_greedy(t, d, ids, n, k, tmap):
    """Greedy speculative decoding: the draft d proposes k tokens, the target t checks them in one pass; the longest agreeing prefix is
    kept plus the target's own next token. Exact: the output equals the target's greedy output. Both use their KV caches."""
    import torch
    out = list(ids); acc = drafted = 0; tp = dp = None; tlen = dlen = 0
    while len(out) - len(ids) < n:
        # draft: extend its cache from dlen, then k greedy tokens
        dx = torch.tensor([out[dlen:]], device="cuda"); prop = []
        with torch.inference_mode():
            for j in range(k):
                o = d(input_ids=dx, past_key_values=dp, use_cache=True); dp = o.past_key_values; nxt = int(o.logits[0, -1].argmax()); prop.append(nxt); dx = torch.tensor([[nxt]], device="cuda")
            tx = torch.tensor([out[tlen:] + [tmap(p) for p in prop]], device="cuda")
            o = t(input_ids=tx, past_key_values=tp, use_cache=True); tp = o.past_key_values; g = o.logits[0, -(k + 1):].argmax(-1).tolist()
        m = 0
        while m < k and tmap(prop[m]) == g[m]: m += 1
        acc += m; drafted += k; new = [tmap(p) for p in prop[:m]] + [g[m]]
        base = len(out); out += new
        # roll both caches back to the kept text (target saw base + k tokens; keep base + m; draft saw base + k - 1)
        # crop() takes only a negative count in transformers 5.x (tokens to drop from the end)
        if k - m: tp.crop(-(k - m))
        tlen = base + m; dlen = min(base + m, base + k - 1)
        if base + k - 1 - dlen: dp.crop(-(base + k - 1 - dlen))
    return out[len(ids):len(ids) + n], acc / max(1, drafted)


def infer():
    torch = cuda(); from ddakjibon_slm import load
    text = TEXT(); free(); t8 = load(SLM8, device="cuda"); ids = t8.rep.encode(text); N = 32 if SMOKE else 128
    prompts = [ids[i * 3000:i * 3000 + 300] for i in range(16)]
    def gen(x, **kw):
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode(): y = t8.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N, min_new_tokens=N, do_sample=False, pad_token_id=t8.tok.eos_token_id, **kw)
        torch.cuda.synchronize(); return y, time.time() - t0
    x = torch.tensor([prompts[0]], device="cuda"); gen(x)
    y, s = gen(x); put(dict(mode="infer", variant="greedy, KV 캐시 (기준)", batch=1, tok_s=round(N / s, 1), peak_gb=peak())); ref = y[0, x.shape[1]:].tolist()
    y, s = gen(x, use_cache=False); put(dict(mode="infer", variant="KV 캐시 끔", batch=1, tok_s=round(N / s, 1), same_output=y[0, x.shape[1]:].tolist() == ref))
    for b in (4, 16):
        free(); xb = torch.tensor(prompts[:b], device="cuda")
        try: y, s = gen(xb); put(dict(mode="infer", variant=f"배치 {b}", batch=b, tok_s=round(b * N / s, 1), per_seq_tok_s=round(N / s, 1), peak_gb=peak()))
        except torch.cuda.OutOfMemoryError: put(dict(mode="infer", variant=f"배치 {b}", batch=b, status="oom"))
    for impl in ("eager", "sdpa"):
        t8.net.config._attn_implementation = impl; xx = torch.tensor([ids[:2048]], device="cuda")
        with torch.inference_mode():
            t8.net(input_ids=xx); torch.cuda.synchronize(); t0 = time.time(); t8.net(input_ids=xx); torch.cuda.synchronize()
        put(dict(mode="infer", variant=f"attention {impl}: 읽기 2048", tok_s=round(2048 / (time.time() - t0))))
    spec_rows(t8, prompts, ref, N)


def spec_rows(t8, prompts, ref, N):
    import torch; from ddakjibon_slm import load
    # speculative decoding: the 2.1B in 4 bit as draft (both fit in 20 GB only so)
    free(); row = dict(mode="infer", variant="추측 디코딩 (2.1B 4bit 초안)")
    try:
        d21 = load(SLM21, device="cuda", quant="4bit"); shift = t8.base - d21.base
        tmap = lambda i: i + shift if i >= d21.base else i
        for k in (2, 4, 6):
            torch.cuda.synchronize(); t0 = time.time(); out, rate = spec_greedy(t8.net, d21.net, prompts[0], N, k, tmap); torch.cuda.synchronize(); s = time.time() - t0
            put(dict(row, k=k, tok_s=round(N / s, 1), acceptance=round(rate, 3), same_output=out == ref, peak_gb=peak()))
    except torch.cuda.OutOfMemoryError: put(dict(row, status="oom"))
    except Exception as e: put(dict(row, status="error", error=f"{type(e).__name__}: {e}"[:240]))


# ------------------------------------------------------------------ decoding methods
METHODS = [("greedy", dict(do_sample=False)), ("greedy + 반복 벌점 1.15 (페이지 기본)", dict(do_sample=False, repetition_penalty=1.15)),
           ("beam 4", dict(do_sample=False, num_beams=4)), ("top-k 40", dict(do_sample=True, top_k=40, top_p=1., temperature=1.)),
           ("nucleus .95, t .9, 벌점 1.1 (페이지 표본)", dict(do_sample=True, top_p=.95, top_k=0, temperature=.9, repetition_penalty=1.1)),
           ("nucleus .95", dict(do_sample=True, top_p=.95, top_k=0, temperature=1.)), ("typical .95", dict(do_sample=True, typical_p=.95, top_k=0, temperature=1.)),
           ("min-p .05", dict(do_sample=True, min_p=.05, top_k=0, temperature=1.)), ("contrastive a .6 k 4", dict(do_sample=False, penalty_alpha=.6, top_k=4))]


def rep8(s):
    from collections import Counter
    c = Counter(s[a:a + 8] for a in range(len(s) - 8)); n = sum(c.values()); return sum(v for v in c.values() if v > 1) / max(1, n)


def decode():
    torch = cuda(); from ddakjibon_slm import load
    import slm_common as sc
    docs, texts, test, _ = sc.load_data(0); rng = np.random.default_rng(39); P = []
    for k in range(10 if SMOKE else 100):
        t = texts[int(test[k % len(test)])]; a = int(rng.integers(0, max(1, len(t) - 600))); P.append((t[a:a + 200], t[a + 200:a + 600]))
    free(); m = load(SLM8, device="cuda"); N = 150; pua = lambda s: float(np.mean([sc.is_pua(c) for c in s])) if s else 0.
    def bits_after(prefix, cont):          # mean bits of the continuation's characters given the prefix
        if not cont: return float("nan")
        s = m.surprisal(prefix + cont); return float(np.mean([b for _, b in s[-len(cont):]]))
    hum = [nxt for _, nxt in P]
    for name, kw in METHODS:
        try: put(one_decode(m, P, hum, name, kw, N, bits_after, pua))
        except Exception as e: put(dict(mode="decode", method=name, status="error", error=f"{type(e).__name__}: {e}"[:240]))


def one_decode(m, P, hum, name, kw, N, bits_after, pua):
    import torch
    if True:
        gens, secs = [], 0.
        for i, (pre, _) in enumerate(P):
            torch.manual_seed(i); x = torch.tensor([m.rep.encode(pre)], device="cuda"); torch.cuda.synchronize(); t0 = time.time()
            with torch.inference_mode(): y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N, pad_token_id=m.tok.eos_token_id, **kw)
            torch.cuda.synchronize(); secs += time.time() - t0; gens.append(m.rep.decode(y[0, x.shape[1]:].tolist()))
        L = [len(g) for g in gens]; hm = [h[:l] for h, l in zip(hum, L)]
        G = [bits_after(pre, g) for (pre, _), g in zip(P, gens)]; Hc = [bits_after(pre, h) for (pre, _), h in zip(P, hm)]
        d_bits = np.array(G) - np.array(Hc); r_g = np.array([rep8(g) for g in gens]); r_h = np.array([rep8(h) for h in hm])
        p_g = np.array([pua(g) for g in gens]); p_h = np.array([pua(h) for h in hm])
        def ci(v):
            b = np.random.default_rng(0).integers(0, len(v), (5000, len(v))); return [round(float(x), 3) for x in np.percentile(v[b].mean(1), [2.5, 97.5])]
        return (dict(mode="decode", method=name, status="ok", prompts=len(P), chars=round(float(np.mean(L)), 1), sec_per_prompt=round(secs / len(P), 2),
                 bits_gen=round(float(np.nanmean(G)), 3), bits_human=round(float(np.nanmean(Hc)), 3), bits_gap=round(float(np.nanmean(d_bits)), 3), bits_gap_ci=ci(d_bits[~np.isnan(d_bits)]),
                 rep8_gen=round(float(r_g.mean()), 3), rep8_human=round(float(r_h.mean()), 3), rep8_gap_ci=ci(r_g - r_h), loops=int((r_g > .5).sum()),
                 pua_gen=round(float(p_g.mean()), 4), pua_human=round(float(p_h.mean()), 4), sample=gens[0][:120]))


# ------------------------------------------------------------------ CPU serving
def cpu():
    import torch; from ddakjibon_slm import load
    text = TEXT()[30000:30600]
    for folder, name, dts in ((SLM21, "2.1B", ("bf16", "fp32", "int8")), (SLM8, "8B", ("bf16",))):
        for dt in dts:
            for th in (4, 8):
                torch.set_num_threads(th); gc.collect(); row = dict(mode="cpu", model=name, precision=dt, threads=th)
                try:
                    m = load(folder, device="cpu", dtype=torch.bfloat16 if dt == "bf16" else torch.float32)
                    if dt == "int8":
                        import torch.ao.quantization as q; m.net = q.quantize_dynamic(m.net, {torch.nn.Linear}, dtype=torch.qint8)
                    t0 = time.time(); b = m.bpc(text); row["score600_s"] = round(time.time() - t0, 2); row["bpc600"] = round(b, 4)
                    x = torch.tensor([m.rep.encode(text[:200])])
                    with torch.inference_mode():
                        t0 = time.time(); m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=32, min_new_tokens=32, do_sample=False, pad_token_id=m.tok.eos_token_id)
                    row.update(gen_tok_s=round(32 / (time.time() - t0), 2), status="ok"); del m
                except Exception as e: row.update(status="error", error=f"{type(e).__name__}: {e}"[:240])
                put(row)
                if SMOKE: return


def spec():
    """Only the speculative-decoding rows of infer (rerun after the crop fix, 12-31)."""
    torch = cuda(); from ddakjibon_slm import load
    text = TEXT(); free(); t8 = load(SLM8, device="cuda"); ids = t8.rep.encode(text); N = 32 if SMOKE else 128; prompts = [ids[:300]]
    x = torch.tensor([prompts[0]], device="cuda")
    with torch.inference_mode(): y = t8.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N, min_new_tokens=N, do_sample=False, pad_token_id=t8.tok.eos_token_id)
    torch.cuda.synchronize(); t0 = time.time()
    with torch.inference_mode(): y = t8.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=N, min_new_tokens=N, do_sample=False, pad_token_id=t8.tok.eos_token_id)
    torch.cuda.synchronize(); put(dict(mode="infer", variant="greedy, KV 캐시 (추측 디코딩 비교 기준)", batch=1, tok_s=round(N / (time.time() - t0), 1)))
    spec_rows(t8, prompts, y[0, x.shape[1]:].tolist(), N)


if __name__ == "__main__": {"train": train, "infer": infer, "decode": decode, "cpu": cpu, "spec": spec}[sys.argv[1]]()
