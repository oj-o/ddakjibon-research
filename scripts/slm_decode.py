"""Study ⑪ follow-up F6 (12-28, EXPERIMENT_SLM.md §21): does a repetition-reducing decoding make the release SLM's continuations closer to real
ddakjibon text? E4 found greedy continuations repeat (4-gram repetition 0.20) and sampled ones are easy to tell from real text (AUC 0.875).

    slm_decode.py run       GPU: the same 120 test-book prompts as E4 (data/slm/eval/release.json), continued with each setting of SETTINGS
    slm_decode.py report    CPU: repetition, distinct 3-grams and detectability against the real continuations -> data/slm/decode.json, decode.txt

Greedy settings write 100 characters (as E4's greedy), sampled ones 300 (as E4's sample). Run from the repository root with PYTHONPATH=scripts."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")]
import json, sys, time
import numpy as np, torch
from pathlib import Path

OUT = Path(os.environ.get("DECODE_OUT", "data/slm")); RAW = OUT / "decode_raw.json"   # DECODE_OUT: a test folder
SMOKE = os.environ.get("SLM_SMOKE") == "1"   # 3 prompts only, results not kept
SETTINGS = {  # name: (characters, generate() arguments)
    "greedy": (100, dict(do_sample=False)),
    "greedy-rp1.15": (100, dict(do_sample=False, repetition_penalty=1.15)),
    "greedy-nr4": (100, dict(do_sample=False, no_repeat_ngram_size=4)),
    "sample": (300, dict(do_sample=True, temperature=.9, top_p=.95)),
    "sample-rp1.1": (300, dict(do_sample=True, temperature=.9, top_p=.95, repetition_penalty=1.1)),
    # §43 S1 (01-01): the two settings §39 D found closest to the human text on bits and rep8, now against the n-gram discriminator
    "nucleus.95": (300, dict(do_sample=True, temperature=1., top_p=.95, top_k=0)),
    "typical.95": (300, dict(do_sample=True, temperature=1., typical_p=.95, top_k=0)),
}


def run():
    import slm_common as sc, slm_eval as se
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    E = json.loads(Path("data/slm/eval/release.json").read_text(encoding="utf-8"))["write"]; docs, texts, test, train = sc.load_data()
    if SMOKE: E = E[:3]
    m, _, desc = se.load("release"); res = json.loads(RAW.read_text(encoding="utf-8")) if RAW.exists() and not SMOKE else {}
    res["model"] = desc
    for name, (n, kw) in SETTINGS.items():
        if name in res: continue
        torch.manual_seed(7); out = []; began = time.time()
        for r in E:
            t = texts[int(r["book"])]; a = int(r["at"]); x = m.ids(t[a:a + 200])[None].to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(n * 1.6), pad_token_id=m.tok.eos_token_id, **kw)
            out.append(m.rep.decode(y[0, x.shape[1]:].tolist())[:n])
        res[name] = out; print(name, len(out), round(time.time() - began), flush=True)
        if not SMOKE: RAW.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if SMOKE: print({k: v[0][:60] for k, v in res.items() if k != "model"})


def report():
    import slm_eval_report as er
    E = json.loads(Path("data/slm/eval/release.json").read_text(encoding="utf-8"))["write"]; R = json.loads(RAW.read_text(encoding="utf-8"))
    real300 = [r["real"] for r in E]; real100 = [t[:100] for t in real300]; out = dict(model=R["model"], prompts=len(E))
    out["real"] = {"100": dict(rep4=round(float(np.mean([er.rep4(t) for t in real100])), 4), distinct3=round(float(np.mean([er.distinct3(t) for t in real100])), 4)),
                   "300": dict(rep4=round(float(np.mean([er.rep4(t) for t in real300])), 4), distinct3=round(float(np.mean([er.distinct3(t) for t in real300])), 4))}
    for name, (n, _) in SETTINGS.items():
        g = R[name]; real = real100 if n == 100 else real300
        out[name] = dict(chars=n, rep4=er.boot([er.rep4(t) for t in g]), distinct3=er.boot([er.distinct3(t) for t in g]), detect_auc=er.detect(g, real),
                         same_pos50=er.boot([np.mean([a == b for a, b in zip(t[:50], r[:50])]) for t, r in zip(g, real)]))
    (OUT / "decode.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    L = ["# F6 반복 줄이는 생성 (공개 SLM, E4와 같은 120개 대목)", f"- 실제 글: {out['real']}"] + [f"- {k}: {v}" for k, v in out.items() if k in SETTINGS]
    (OUT / "decode.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__": {"run": run, "report": report}[sys.argv[1]]()
