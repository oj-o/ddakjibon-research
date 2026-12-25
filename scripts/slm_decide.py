"""Study ⑪ stage A: apply the decision rule fixed in EXPERIMENT_SLM.md §3 to the arms finished so far (data/slm/select.jsonl);
writes data/slm/decision.json (read by the A2-A4 arms of slm_select.py) and data/slm/decision.txt (readable summary).

Rule, one duel at a time in the order of the design (the champion so far against the next candidate):
  the candidate wins when its BPC is lower by more than 0.02 bits and the 95% interval of the per-book difference (book bootstrap,
  B = 2,000) lies above 0; the champion stays by the same test the other way round. Otherwise the BPC is a tie: then T3+T4 decide
  (item bootstrap of the paired correctness, interval excluding 0); if they do not, the cheaper setting (fewer parameters, then fewer
  trainable parameters, then shorter training) wins.
  slm_decide.py [--dir DIR]
"""
import argparse, json
import numpy as np
from pathlib import Path

B, MARGIN, REF = 2000, .02, 3.6794
ORDER = {"A1": ["A1-R1", "A1-R2", "A1-R3"], "A2": ["A2-kanana-base", "A2-midm", "A2-qwen", "A2-kanana8b"], "A3": ["A3-r64", "A3-r64emb"]}
REFERENCE = {"A1-R2"}   # design §2: R2 is not lossless (PUA next to loose jamo merge under NFC), so its BPC is reported, not dueled
NAME = {"A1": "옛 한글 표현", "A2": "바탕 모델", "A3": "적응 용량", "A4": "시드"}


def bpc(r): return np.array(r.get("bpc_adjusted") or r["bpc"], float)


def boot(diff, seed=0):
    rng = np.random.default_rng(seed); n = len(diff); m = diff[rng.integers(0, n, (B, n))].mean(1); return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def cost(r): return (r["size"], r["trainable"], r.get("train_seconds") or r["seconds"])


def items(r): return np.array(r["t3_correct"] + r["t4_correct"], float)


def duel(a, b):
    """a: champion, b: candidate. Returns (winner, record)."""
    assert a["books"] == b["books"], "different test books"
    d, lo, hi = boot(bpc(a) - bpc(b)); rec = dict(champion=a["key"], candidate=b["key"], bpc=[round(float(bpc(a).mean()), 4), round(float(bpc(b).mean()), 4)], gain=round(d, 4), ci=[round(lo, 4), round(hi, 4)])
    if d > MARGIN and lo > 0: return b, {**rec, "winner": b["key"], "by": "BPC"}
    if d < -MARGIN and hi < 0: return a, {**rec, "winner": a["key"], "by": "BPC"}
    t, tlo, thi = boot(items(b) - items(a), 1); rec.update(t34=[round(float(items(a).mean()), 4), round(float(items(b).mean()), 4)], t34_gain=round(t, 4), t34_ci=[round(tlo, 4), round(thi, 4)])
    if tlo > 0: return b, {**rec, "winner": b["key"], "by": "BPC 비김 → T3·T4"}
    if thi < 0: return a, {**rec, "winner": a["key"], "by": "BPC 비김 → T3·T4"}
    w = min((a, b), key=cost); return w, {**rec, "winner": w["key"], "by": "BPC·T3·T4 비김 → 더 싼 쪽", "cost": [list(cost(a)), list(cost(b))]}


def stage(keys, rows):
    """Decided when every arm of the stage has a row (finished or skipped)."""
    missing = [k for k in keys if k not in rows]
    if missing: return dict(status="waiting", missing=missing)
    live = [rows[k] for k in keys if rows[k]["status"] == "done" and k not in REFERENCE]; out = dict(skipped={k: rows[k]["status"] for k in keys if rows[k]["status"] != "done"}, duels=[],
        reference={k: round(float(bpc(rows[k]).mean()), 4) for k in keys if k in REFERENCE and rows[k]["status"] == "done"})
    champ = live[0]
    for r in live[1:]: champ, rec = duel(champ, r); out["duels"].append(rec)
    return dict(status="decided", winner=champ["key"], config=champ["config"], bpc=round(float(bpc(champ).mean()), 4), **out)


def pooled(rows, key, seeds):
    """One setting over its seeds: per-book BPC and per-item correctness averaged."""
    rs = [rows[key]] + [rows[s] for s in seeds]; r = dict(rs[0]); r["key"] = key + " (시드 3개)"
    r["bpc"] = list(np.mean([bpc(x) for x in rs], 0)); r.pop("bpc_adjusted", None)
    for t in ("t3_correct", "t4_correct"): r[t] = list(np.mean([x[t] for x in rs], 0))
    r["seed_bpc"] = [round(float(bpc(x).mean()), 4) for x in rs]; return r


def decide(folder):
    rows = {}
    if (folder / "select.jsonl").exists():
        for line in (folder / "select.jsonl").open(): r = json.loads(line); rows[r["key"]] = r
    dec = {}
    a1 = stage(ORDER["A1"], rows); r1 = rows.get("A1-R1")
    if r1 and r1["status"] == "done" and not r1.get("smoke") and abs(r1["bpc_mean"] - REF) > MARGIN:
        a1 = dict(status="blocked", reason=f"A1-R1 BPC {r1['bpc_mean']} ≠ ⑥ 첫 겹 {REF} (±{MARGIN}): 설계대로 멈추고 원인을 찾는다", partial=a1)
    dec["A1"] = a1
    if a1["status"] == "decided":
        dec["A2"] = a2 = stage([a1["winner"]] + ORDER["A2"], rows)
        if a2["status"] == "decided":
            dec["A3"] = a3 = stage([a2["winner"]] + ORDER["A3"], rows)
            if a3["status"] == "decided":
                done = [r for k, r in rows.items() if r["status"] == "done" and r["stage"] in ("A1", "A2", "A3") and k not in REFERENCE]
                other = min((r for r in done if r["key"] != a3["winner"]), key=lambda r: bpc(r).mean())
                a3["top2"] = [dict(key=k, config=rows[k]["config"], bpc=round(float(bpc(rows[k]).mean()), 4)) for k in (a3["winner"], other["key"])]
                a3["top2_rule"] = "A3의 승자 + 나머지 A1~A3 설정 가운데 평균 BPC가 가장 낮은 것"
                seeds = {k: [f"A4-top{k}-s{s}" for s in (2, 3)] for k in (1, 2)}; miss = [s for v in seeds.values() for s in v if s not in rows]
                same = lambda c, d: {k: v for k, v in c.items() if k != "seed"} == {k: v for k, v in d.items() if k != "seed"}
                stale = [s for k, v in seeds.items() for s in v if s in rows and not same(rows[s]["config"], a3["top2"][k - 1]["config"])]
                if stale: dec["A4"] = dict(status="stale", stale=stale, note="A4 runs were made for an earlier A3 top two; run them again (slm_unskip.py does not remove them)")
                elif miss: dec["A4"] = dict(status="waiting", missing=miss)
                else:
                    p = [pooled(rows, a3["top2"][k - 1]["key"], seeds[k]) for k in (1, 2)]; w, rec = duel(*p)
                    dec["A4"] = dict(status="decided", winner=w["key"], config=rows[w["key"].split(" (")[0]]["config"], bpc=round(float(np.mean(w["bpc"])), 4), seed_bpc={x["key"]: x["seed_bpc"] for x in p},
                                     seed_sd={x["key"]: round(float(np.std(x["seed_bpc"], ddof=1)), 4) for x in p}, duels=[rec])
    dec["rows"] = {k: dict(status=r["status"], config=r["config"], **({m: r.get(m) for m in ("bpc_mean", "follow", "t3", "t4", "repair", "copied", "best_step", "steps", "tokens_per_char", "new_tokens", "trainable", "size", "peak_gb", "seconds", "warning")} if r["status"] == "done" else {"note": r.get("note") or r.get("error"), "peak_gb": r.get("peak_gb")}))
                   for k, r in rows.items()}
    (folder / "decision.json").write_text(json.dumps(dec, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "decision.txt").write_text(summary(dec), encoding="utf-8"); print(summary(dec))


def summary(dec):
    out = ["연구 ⑪ A단계 판정 (slm_decide.py; 규칙은 EXPERIMENT_SLM.md §3)", ""]
    out.append("팔별 결과: BPC(T1, 낮을수록 좋음) · T2 이야기 잇기 · T3 옛 표기 · T4 혼동 오류 · T5 베끼기 · 학습 단계 · GPU 최대 · 시간")
    for k, r in dec["rows"].items():
        if r["status"] != "done": out.append(f"  {k}: {r['status']} {r.get('note') or ''} (최대 {r.get('peak_gb')} GB)"); continue
        out.append(f"  {k}: BPC {r['bpc_mean']} · T2 {r['follow']} · T3 {r['t3']} · T4 {r['t4']} · T5 {r['copied']} · {r['best_step']}/{r['steps']}단계 · {r['peak_gb']} GB · {r['seconds'] // 60}분"
                   + (f" · 토큰/글자 {r['tokens_per_char']}" if r.get("tokens_per_char") else "") + (f" · 경고: {r['warning']}" if r.get("warning") else ""))
    for s in ("A1", "A2", "A3", "A4"):
        d = dec.get(s)
        if not d: out.append(f"\n{s} {NAME[s]}: 앞 단계가 정해지지 않음"); continue
        out.append(f"\n{s} {NAME[s]}: {d['status']}" + (f" → 승자 {d['winner']} (BPC {d.get('bpc', '')})" if d["status"] == "decided" else f" {d.get('missing') or d.get('reason')}"))
        for x in d.get("duels", []):
            out.append(f"  {x['champion']} 대 {x['candidate']}: BPC {x['bpc'][0]} 대 {x['bpc'][1]}, 차 {x['gain']} [{x['ci'][0]}, {x['ci'][1]}]"
                       + (f"; T3·T4 {x['t34'][0]} 대 {x['t34'][1]} [{x['t34_ci'][0]}, {x['t34_ci'][1]}]" if "t34" in x else "") + f" → {x['winner']} ({x['by']})")
        if d.get("skipped"): out.append(f"  건너뜀: {d['skipped']}")
        if d.get("top2"): out.append(f"  A4로 가는 두 설정: {[x['key'] for x in d['top2']]} ({d['top2_rule']})")
        if d.get("seed_bpc"): out.append(f"  시드별 BPC: {d['seed_bpc']}, 표준편차 {d['seed_sd']}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--dir", default="data/slm"); decide(Path(a.parse_args().dir))
