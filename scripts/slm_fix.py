"""Study ⑪, follow-up F2: correction suggestions (EXPERIMENT_SLM.md §11, §13). E7 showed the SLM finds confusion-pair errors (AUC 0.943);
here it is asked to name the right syllable.

    slm_fix.py MODEL      GPU (20 GB cap), MODEL release or small (as in slm_eval.py). On the 300 E7 passages (data/slm/eval/<MODEL>.json,
                          3 changed syllables each) it scores, at chosen positions, every candidate = the syllable there and each confusion-pair
                          change of it that occurs in the corpus (sc.swaps): the NLL of candidate + the next 40 characters after the 60 before.
                          Positions: the 3 changed ones (oracle location), 3 clean syllables with candidates (decoys), and the model's own
                          top 3 by surprisal from character 20 on (end to end). Output data/slm/fix/<MODEL>.json.
    slm_fix.py report     CPU: the same candidates scored by the E7 character trigram (fold-0 training books), then for each scorer:
                          oracle fix rate, decoy keep rate, end to end (errors fixed, clean syllables broken, of 3 per passage), all with
                          bootstrap 95% intervals over passages; and the same with a margin rule (change only if the best other candidate
                          beats the syllable there by more than 1 nat). Output data/slm/fix.json and fix.txt.
Run from the repository root with PYTHONPATH=scripts; PYTHONHASHSEED=0."""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")]
import json, math, sys, time
import numpy as np
from pathlib import Path
import slm_common as sc

N = int(os.environ.get("FIX_N", "0")); EV = Path("data/slm/eval"); OUT = Path(os.environ.get("FIX_OUT", "data/slm/fix")); HEAD, TAIL, MARGIN = 60, 40, 1.0


def positions(r, known, rng):
    t = r["text"]; err = list(r["errors"])
    clean = [i for i in range(20, len(t)) if i not in err and sc.is_syll(t[i]) and sc.swaps(t[i], known)]
    decoy = sorted(int(i) for i in rng.choice(clean, 3, replace=False))
    syl = [i for i in range(20, len(t)) if sc.is_syll(t[i])]; top = sorted(sorted(syl, key=lambda i: -r["bits"][i])[:3])
    return dict(oracle=err, decoy=decoy, top=top)


def cands(t, i, known):
    return [t[i]] + [c for c, _, _ in sc.swaps(t[i], known)] if sc.is_syll(t[i]) else [t[i]]


def gpu(which):
    import torch, slm_eval as se, slm_select as ss
    torch.cuda.set_per_process_memory_fraction(min(1., ss.LIMIT / torch.cuda.get_device_properties(0).total_memory))
    docs, texts, test, train = sc.load_data(0); known = {c for t in texts for c in t if sc.is_syll(c)}
    E = json.loads((EV / f"{which}.json").read_text(encoding="utf-8"))["errors"][:N or None]; m, _, desc = se.load(which); m.net.eval()
    rng = np.random.default_rng(31); out = []; began = time.time()
    for k, r in enumerate(E):
        t = r["text"]; pos = positions(r, known, rng); orig = texts[r["book"]][r["at"]:r["at"] + len(t)]; scored = {}
        for i in sorted({i for v in pos.values() for i in v}):
            cs = cands(t, i, known); nll = se.cont_nll(m, t[max(0, i - HEAD):i], [c + t[i + 1:i + 1 + TAIL] for c in cs])
            scored[str(i)] = dict(cands=cs, nll=[round(v, 3) for v in nll], truth=orig[i])
        out.append(dict(book=r["book"], at=r["at"], pos=pos, scored=scored))
        if k % 50 == 0: print(time.strftime("%T"), which, k, round(time.time() - began), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{which}.json").write_text(json.dumps(dict(model=desc, seconds=round(time.time() - began), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
                                                       passages=out), ensure_ascii=False), encoding="utf-8")
    print(time.strftime("%T"), which, "done", round(time.time() - began), "s", flush=True)


def boot(v, B=2000):
    v = np.asarray(v, float); rng = np.random.default_rng(0); bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return [round(float(v.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def pick(s, margin):
    """The chosen candidate: the lowest NLL; with a margin, keep the syllable there unless another beats it by more than the margin."""
    nll = np.array(s["nll"]); j = int(np.argmin(nll))
    return s["cands"][0] if margin and j and nll[0] - nll[j] <= margin else s["cands"][j]


def summary(P, key, margin):
    orc, dec, fixed, broke = [], [], [], []
    for p in P:
        S = p[key]; err = set(p["pos"]["oracle"])
        orc.append(np.mean([pick(S[str(i)], margin) == S[str(i)]["truth"] for i in p["pos"]["oracle"]]))
        dec.append(np.mean([pick(S[str(i)], margin) == S[str(i)]["truth"] for i in p["pos"]["decoy"]]))
        f = b = 0
        for i in p["pos"]["top"]:
            s = S[str(i)]; c = pick(s, margin)
            if i in err: f += c == s["truth"]
            else: b += c != s["truth"]
        fixed.append(f / 3); broke.append(b / 3)
    return dict(oracle_fix=boot(orc), decoy_keep=boot(dec), e2e_fixed=boot(fixed), e2e_broken=boot(broke), net=boot(np.subtract(fixed, broke)))


def report():
    import slm_eval_report as rep
    docs, texts, test, train = sc.load_data(0); tri = rep.Trigram([texts[i] for i in train])
    names = [w for w in ("release", "small") if (OUT / f"{w}.json").exists()]; R = {w: json.loads((OUT / f"{w}.json").read_text(encoding="utf-8")) for w in names}
    E = {w: json.loads((EV / f"{w}.json").read_text(encoding="utf-8"))["errors"] for w in names}; res = {}; L = ["# ⑪ F2 교정 제안", ""]
    for w in names:
        P = R[w]["passages"]
        for p, r in zip(P, E[w]):
            t = r["text"]; p["model"] = p["scored"]; p["trigram"] = {}
            for i, s in p["scored"].items():
                i = int(i); lo, hi = max(0, i - HEAD), i + 1 + TAIL
                p["trigram"][str(i)] = dict(cands=s["cands"], truth=s["truth"],
                                            nll=[sum(tri.bits(t[lo:i] + c + t[i + 1:hi])[i - lo:]) * math.log(2) for c in s["cands"]])
        for key, label in (("model", w), ("trigram", f"trigram (위치: {w}의 상위 3)")):
            for mg, tag in ((0, "그대로"), (MARGIN, f"차 > {MARGIN} nat일 때만 바꿈")):
                res[f"{label} | {tag}"] = v = summary(P, key, mg); L.append(f"- {label} | {tag}: {v}")
        L.append("")
    L += ["oracle_fix: 바뀐 자리를 알려 줄 때 원래 음절을 고른 비율. decoy_keep: 멀쩡한 음절을 그대로 둔 비율.",
          "e2e: 모델이 놀람값 상위 3자리를 골라 고쳤을 때, 3개 오류 가운데 고친 비율(fixed)과 멀쩡한 음절을 망친 비율(broken); net = fixed − broken."]
    Path("data/slm/fix.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); Path("data/slm/fix.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.argv[1:] or sys.exit(__doc__)
    report() if sys.argv[1] == "report" else gpu(sys.argv[1])
