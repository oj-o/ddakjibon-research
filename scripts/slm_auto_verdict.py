"""Study ⑪: the numbers of the pre-set readings of EXPERIMENT_SLM.md §19 and §21, computed by a fixed script (no judgement) as soon as the
runs exist, so a verdict is ready even when no one is there to read the logs (§20). Writes data/slm/auto_verdict.json and auto_verdict.txt;
parts whose runs are missing say so. CPU only. Run from the repository root with PYTHONPATH=scripts."""
import json
import numpy as np
from pathlib import Path

OUT = Path("data/slm"); BAR = .02; L = []; res = {}


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if Path(p).exists() else []


def f1():
    p = OUT / "context_f1.json"
    if not p.exists(): return "F1: 아직 없음 (context_f1.json)"
    c = json.loads(p.read_text()); a = json.loads((OUT / "context.json").read_text()); r = {}
    for arm, ref_arm in (("F1-R1-s686", "A1-R1"), ("F1-R3-s382", "A1-R3")):
        if c.get(arm) == "missing" or arm not in c: r[arm] = "missing"; continue
        other = [k for k in c[arm] if k != "1024"][0]; r[arm] = dict(at1024=c[arm]["1024"]["bpc"], at_other=c[arm][other]["bpc"], window=int(other),
                                                                    a1_at1024=a[ref_arm]["1024"]["bpc"], a1_at_other=a[ref_arm][other]["bpc"])
        r[arm]["diff_other"] = round(r[arm]["at_other"] - r[arm]["a1_at_other"], 4)
    res["F1"] = r; s = ["F1 (학습 쪽 문맥, §19; 기준 0.02)"]
    if isinstance(r.get("F1-R1-s686"), dict):
        d = r["F1-R1-s686"]["diff_other"]; s.append(f"- R1을 긴 구간으로 학습: {r['F1-R1-s686']['window']}창 {r['F1-R1-s686']['at_other']} vs A1-R1 {r['F1-R1-s686']['a1_at_other']} (차 {d:+.4f}) -> "
                                                   + ("학습 구간에 본문이 더 드는 것도 효과 있음" if d < -BAR else "효과 기준 안"))
    if isinstance(r.get("F1-R3-s382"), dict):
        d = r["F1-R3-s382"]["diff_other"]; s.append(f"- R3를 짧은 구간으로 학습: {r['F1-R3-s382']['window']}창 {r['F1-R3-s382']['at_other']} vs A1-R3 {r['F1-R3-s382']['a1_at_other']} (차 {d:+.4f}) -> "
                                                   + ("R3 이점 일부가 학습 문맥에서 옴" if d > BAR else "효과 기준 안"))
    return "\n".join(s)


def d1():
    rows = {r["key"]: r for r in jl(OUT / "distill_runs_21b.jsonl")}
    if "Ca-sft-slm-both-ep6" not in rows: return "D1: 아직 없음 (Ca-sft-slm-both-ep6)"
    b = rows["Ca-sft-slm-both-ep6"]["agreement"]; s = ["D1 (두 교사 함께, §19; 기준 +0.05, 같은 걸음 수의 한 교사 12회분과 비교)"]; r = {"both": b}
    for t in ("gemma", "qwen"):
        ref = rows.get(f"Ca-sft-slm-{t}-ep12", {}).get("agreement", {}).get(t)
        if not ref: s.append(f"- {t}: 비교 행 없음"); continue
        d = round(b[t]["name_jaccard"] - ref["name_jaccard"], 4); r[t] = d
        s.append(f"- {t} 기준 이름 J: 함께 {b[t]['name_jaccard']} vs {t} 12회분 {ref['name_jaccard']} (차 {d:+.4f}) -> " + ("다른 사례가 반복보다 나음" if d > .05 else "기준 안"))
    res["D1"] = r; return "\n".join(s)


def d2():
    rows = {r["key"]: r for r in jl(OUT / "distill_runs_21b.jsonl")}; s = ["D2 (대목 나누기, §22; 기준 +0.05, 같은 걸음 수의 한 교사 12회분과 비교)"]; r = {}
    for t in ("gemma", "qwen"):
        k = f"Ca-sft-slm-{t}-split-ep4"
        if k not in rows: s.append(f"- {t}: 아직 없음 ({k})"); continue
        a = rows[k]["agreement"][t]["name_jaccard"]; ref = rows.get(f"Ca-sft-slm-{t}-ep12", {}).get("agreement", {}).get(t, {}).get("name_jaccard")
        d = None if ref is None else round(a - ref, 4); r[t] = dict(split=a, ep12=ref, diff=d, parsed=rows[k].get("parsed"))
        s.append(f"- {t} 기준 이름 J: 나누기 {a} vs 12회분 {ref} (차 {d:+.4f}) -> " + ("사례를 늘리면 나아짐" if d is not None and d > .05 else "기준 안"))
    res["D2"] = r; return "\n".join(s)


def f6():
    p = OUT / "decode.json"
    if not p.exists(): return "F6: 아직 없음 (decode.json)"
    d = json.loads(p.read_text()); s = ["F6 (반복 줄이는 생성, §21)"]; res["F6"] = d
    real = d["real"]["100"]["rep4"]; g0 = d["greedy"]
    for k in ("greedy-rp1.15", "greedy-nr4"):
        g = d[k]; ok = g["rep4"][0] <= real + .05 and g["detect_auc"] <= g0["detect_auc"] + .03
        s.append(f"- {k}: 반복 {g['rep4'][0]} (탐욕 {g0['rep4'][0]}, 실제 {real}), 판별 AUC {g['detect_auc']} (탐욕 {g0['detect_auc']}) -> " + ("채택" if ok else "기준 안"))
    a, b = d["sample"]["detect_auc"], d["sample-rp1.1"]["detect_auc"]
    s.append(f"- sample-rp1.1: 판별 AUC {b} vs 표본 {a} -> " + ("채택(더 실제 글 같음)" if b < a - .03 else "기준 안"))
    return "\n".join(s)


def f3s():
    rows = {r["key"]: r for r in jl(OUT / "select.jsonl") if r.get("status", "done") == "done" and not r.get("smoke")}
    s = ["F3 시드 2 (§21; 50%->100% 감소가 두 시드 모두 0.02 넘으면 판정 유지)"]; r = {}
    for m, full in (("8b", "A2-kanana8b"), ("21b", "A2-kanana-base")):
        s1 = [rows.get(k, {}).get("bpc_mean") for k in (f"F3-{m}-d25", f"F3-{m}-d50", full)]
        s2 = [rows.get(f"F3-{m}-d{d}-s2", {}).get("bpc_mean") for d in (25, 50, 100)]
        r[m] = dict(seed1=s1, seed2=s2)
        if None in s2: s.append(f"- {m}: 시드 2 미완 {s2}"); continue
        drops = [round(x[1] - x[2], 4) for x in (s1, s2)]; r[m]["drop_50_100"] = drops
        s.append(f"- {m}: 시드1 {s1} / 시드2 {s2}; 50->100 감소 {drops} -> " + ("판정 유지" if min(drops) > BAR else "판정 흔들림"))
    res["F3s2"] = r; return "\n".join(s)


def f7():
    rows = {r["key"]: r for r in jl(OUT / "select.jsonl") if r.get("status", "done") == "done" and not r.get("smoke")}
    s = ["F7 학습률 (§25; 같은 시드의 2e-4보다 0.02 넘게 낮으면 '나음', 0.02 넘게 높으면 '나쁨')"]; r = {}
    ref = {("8b", 2): "F3-8b-d100-s2", ("21b", 2): "F3-21b-d100-s2", ("21b", 1): "A2-kanana-base"}
    for (m, seed), base in ref.items():
        for n in ("1e4", "4e4"):
            k = f"F7-{m}-lr{n}-s{seed}"
            if k not in ARMS_F7: continue
            b, v = rows.get(base, {}).get("bpc_mean"), rows.get(k, {}).get("bpc_mean")
            if v is None: s.append(f"- {k}: 아직 없음"); continue
            d = round(v - b, 4); r[k] = dict(bpc=v, ref=base, ref_bpc=b, diff=d, best_step=rows[k].get("best_step"))
            s.append(f"- {k}: {v} vs {base} {b} (차 {d:+.4f}, 최적 걸음 {rows[k].get('best_step')}) -> " + ("나음" if d < -BAR else "나쁨" if d > BAR else "기준 안"))
    res["F7"] = r; return "\n".join(s)


ARMS_F7 = {"F7-8b-lr1e4-s2", "F7-8b-lr4e4-s2", "F7-21b-lr1e4-s2", "F7-21b-lr4e4-s2", "F7-21b-lr1e4-s1"}


def f8():
    rows = {r["key"]: r for r in jl(OUT / "select.jsonl") if r.get("status", "done") == "done" and not r.get("smoke")}
    s = ["F8 1e-4로 6회분 (§27; 같은 시드의 1e-4 4회분보다 0.02 넘게 낮으면 '나음'; 두 시드 모두일 때만)"]; r = {}
    for seed in (1, 2):
        k, base = f"F8-21b-lr1e4-p6-s{seed}", f"F7-21b-lr1e4-s{seed}"
        b, v = rows.get(base, {}).get("bpc_mean"), rows.get(k, {}).get("bpc_mean")
        if v is None or b is None: s.append(f"- {k}: 아직 없음"); continue
        d = round(v - b, 4); r[k] = dict(bpc=v, ref=base, ref_bpc=b, diff=d, best_step=rows[k].get("best_step"), steps=rows[k].get("steps"))
        s.append(f"- {k}: {v} vs {base} {b} (차 {d:+.4f}, 최적 걸음 {rows[k].get('best_step')}/{rows[k].get('steps')}) -> " + ("나음" if d < -BAR else "나쁨" if d > BAR else "기준 안"))
    res["F8"] = r; return "\n".join(s)


def f9():
    rows = {r["key"]: r for r in jl(OUT / "select.jsonl") if r.get("status", "done") == "done" and not r.get("smoke")}
    s = ["F9 바깥 글 섞기 (§28; 같은 시드의 딱지본만 학습보다 0.02 넘게 낮으면 '나음', 0.02 넘게 높으면 '나쁨')"]; r = {}
    for k, base, half in (("F9-21b-ext1-s2", "F3-21b-d100-s2", "F3-21b-d50-s2"), ("F9-21b-ext3-s2", "F3-21b-d100-s2", "F3-21b-d50-s2"), ("F9-8b-ext1-s2", "F3-8b-d100-s2", "F3-8b-d50-s2")):
        b, v, h = (rows.get(x, {}).get("bpc_mean") for x in (base, k, half))
        if v is None or b is None: s.append(f"- {k}: 아직 없음"); continue
        d = round(v - b, 4); share = round((b - v) / (h - b), 2) if h and h > b else None
        r[k] = dict(bpc=v, ref=base, ref_bpc=b, diff=d, share_of_ddakjibon_doubling=share, best_step=rows[k].get("best_step"), steps=rows[k].get("steps"))
        s.append(f"- {k}: {v} vs {base} {b} (차 {d:+.4f}; 딱지본 두 배 효과 {round(h - b, 4) if h else '?'}의 {share}배, 최적 걸음 {rows[k].get('best_step')}/{rows[k].get('steps')}) -> " + ("나음" if d < -BAR else "나쁨" if d > BAR else "기준 안"))
    res["F9"] = r; return "\n".join(s)


def f10():
    rows = {r["key"]: r for r in jl(OUT / "select.jsonl") if r.get("status", "done") == "done" and not r.get("smoke")}
    s = ["F10 8B 1e-4 시드 보강 (§30; 세 시드 모두 같은 시드 2e-4보다 0.02 넘게 낮으면 공개 모델을 1e-4로 바꿈)"]; r = {}; wins = []
    for k, base in (("F7-8b-lr1e4-s2", "F3-8b-d100-s2"), ("F10-8b-lr1e4-s1", "A2-kanana8b"), ("F10-8b-lr1e4-s3", "A4-top2-s3"), ("F10-8b-lr5e5-s2", "F3-8b-d100-s2")):
        b, v = rows.get(base, {}).get("bpc_mean"), rows.get(k, {}).get("bpc_mean")
        if v is None or b is None: s.append(f"- {k}: 아직 없음"); continue
        d = round(v - b, 4); r[k] = dict(bpc=v, ref=base, ref_bpc=b, diff=d, best_step=rows[k].get("best_step"))
        if "lr1e4" in k: wins.append(d < -BAR)
        s.append(f"- {k}: {v} vs {base} {b} (차 {d:+.4f}, 최적 걸음 {rows[k].get('best_step')}) -> " + ("나음" if d < -BAR else "나쁨" if d > BAR else "기준 안"))
    if len(wins) == 3: s.append("- 1e-4 종합: " + ("세 시드 모두 나음 -> 공개 모델을 1e-4 시드 3 판으로 바꿀 것" if all(wins) else f"세 시드 가운데 {sum(wins)}개만 나음 -> 공개 모델 유지"))
    a, b = rows.get("F10-8b-lr5e5-s2", {}).get("bpc_mean"), rows.get("F7-8b-lr1e4-s2", {}).get("bpc_mean")
    if a and b: s.append(f"- 5e-5 vs 1e-4 (시드 2): {a} vs {b} (차 {a - b:+.4f}) -> " + ("더 낮은 학습률이 더 나음" if a - b < -BAR else "1e-4와 같거나 나쁨"))
    res["F10"] = r; return "\n".join(s)


if __name__ == "__main__":
    for f in (f1, d1, d2, f6, f3s, f7, f8, f9, f10): L.append(f())
    (OUT / "auto_verdict.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "auto_verdict.txt").write_text("\n\n".join(L) + "\n", encoding="utf-8"); print("\n\n".join(L))
