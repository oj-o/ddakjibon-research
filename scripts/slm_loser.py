"""Study ⑪ stage A: why did the loser lose? For every duel decided so far (data/slm/decision.json), compares winner and loser on
  1. bits per character class on the test books (the same first 40,000 characters and the same 1,024/768 windows as the BPC):
     PUA old Hangul, modern Hangul syllables, other Hangul (jamo), digits/Latin, punctuation, space/newline, other —
     and how much of the BPC gap each class makes (class bits difference / all characters);
  2. the books: per-book BPC gap against the book's PUA share, length, year and type (Spearman; mean gap by type);
  3. training: steps, best step (early stop or cap), validation curve, tokens per character, trainable parameters, seconds;
  4. T3 / T4 items: correct rate by T4 swap pair and position, T3 by PUA character frequency band; items only the winner gets.
Bits per class need the trained parts saved by slm_select.py (runs/slm/<arm>.pt); arms without them get parts 2-4 only.
Each arm's class bits are cached in data/slm/charbits/<arm>.json. Writes data/slm/loser.json and data/slm/loser.txt. GPU ≤ 20 GB.
Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_loser.py [--dir data/slm]"""
import argparse, collections, json, math, re, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import spearmanr

LN2 = math.log(2); CLASSES = ("PUA 옛 한글", "현대 한글 음절", "기타 한글(낱자모)", "숫자·로마자", "문장부호", "띄어쓰기·줄바꿈", "기타")


def cls(c):
    o = ord(c)
    if 0xE000 <= o <= 0xF8FF: return 0
    if 0xAC00 <= o <= 0xD7A3: return 1
    if 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F or 0xA960 <= o <= 0xA97F or 0xD7B0 <= o <= 0xD7FF: return 2
    if c.isdigit() or ("a" <= c.lower() <= "z"): return 3
    if c.isspace(): return 5
    if not c.isalnum(): return 4
    return 6


def byte_table(tok):
    """Byte-level BPE: token string -> raw bytes (the GPT-2 byte <-> unicode table)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}; table = {}
    for t, i in tok.get_vocab().items():
        try: table[i] = bytes(dec[ch] for ch in t)
        except KeyError: table[i] = None
    return table


def token_bytes(model, ids, table):
    back = getattr(model.rep, "back", {}); return [back[i].encode() if i in back else table.get(i) for i in ids]


def char_bits(model, text, table):
    """Bits of each character of text (token bits spread over the characters a token's bytes cover, by byte share). None if the
    tokens do not spell the text byte for byte (R2)."""
    ids = model.rep.encode(text); tb = token_bytes(model, ids, table)
    if any(b is None for b in tb) or b"".join(tb) != text.encode(): return None
    owner = np.repeat(np.arange(len(text)), [len(c.encode()) for c in text]); x = torch.tensor(ids); loss = np.zeros(len(ids)); size, step = 1024, 768
    model.net.eval()
    for a in range(0, max(1, len(x) - 1), step):
        v = model.losses(x[a:a + size]).cpu().numpy(); s = 0 if a == 0 else size - step - 1; loss[a + 1 + s:a + 1 + s + len(v) - s] = v[s:]
        if a + size >= len(x): break
    bits = np.zeros(len(text)); pos = 0
    for k, b in enumerate(tb):
        if k > 0 and len(b): np.add.at(bits, owner[pos:pos + len(b)], loss[k] / LN2 / len(b))
        pos += len(b)
    return bits


def class_bits(arm, row, folder):
    cache = folder / "charbits" / f"{arm}.json"
    if cache.exists(): return json.loads(cache.read_text())
    saved = Path("runs/slm") / f"{arm}.pt"
    if not saved.exists() or row["config"]["rep"] == "R2": return None
    import slm_select as ss, slm_common as sc
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    m = ss.Slm(row["config"]); m.adapt(); state = torch.load(saved, map_location="cpu"); state.pop("_extra", None); params = dict(m.net.named_parameters())
    with torch.no_grad():
        for n, t in state.items(): params[n].copy_(t.to(params[n].device, params[n].dtype))
    docs, texts, test, train = sc.load_data(); ids = [docs[i]["id"] for i in test]; assert ids == row["books"], "test books differ"
    table = byte_table(m.tok); out = {}
    for i in test:
        t = texts[i][:40000]; b = char_bits(m, t, table)
        if b is None: out = None; break
        c = np.array([cls(ch) for ch in t]); out[docs[i]["id"]] = dict(chars=[int((c == k).sum()) for k in range(len(CLASSES))], bits=[round(float(b[c == k].sum()), 2) for k in range(len(CLASSES))])
    cache.parent.mkdir(exist_ok=True); cache.write_text(json.dumps(out)); del m; torch.cuda.empty_cache(); return out


def compare_classes(w, l):
    books = [b for b in w if b in l]; C = np.array([w[b]["chars"] for b in books]).sum(0); W = np.array([w[b]["bits"] for b in books]).sum(0); L = np.array([l[b]["bits"] for b in books]).sum(0)
    total = C.sum(); rows = []
    for k, name in enumerate(CLASSES):
        if C[k] == 0: continue
        rows.append(dict(cls=name, share=round(C[k] / total, 4), winner_bits_per_char=round(W[k] / C[k], 3), loser_bits_per_char=round(L[k] / C[k], 3), gap_contribution=round((L[k] - W[k]) / total, 4)))
    return dict(total_gap=round(float((L.sum() - W.sum()) / total), 4), by_class=rows)


def books_part(w, l, meta):
    gap = np.array(l["bpc"]) - np.array(w["bpc"]); out = dict(books=len(gap), loser_worse_share=round(float((gap > 0).mean()), 3), gap_mean=round(float(gap.mean()), 4))
    for f in ("pua_share", "length", "year"):
        v = np.array([meta[b][f] if meta[b][f] is not None else np.nan for b in w["books"]], float); ok = ~np.isnan(v)
        if ok.sum() > 5: rho, p = spearmanr(v[ok], gap[ok]); out[f"spearman_gap_{f}"] = [round(float(rho), 3), round(float(p), 4)]
    by = collections.defaultdict(list)
    for b, g in zip(w["books"], gap): by[meta[b]["type"]].append(g)
    out["gap_by_type"] = sorted([[t, len(v), round(float(np.mean(v)), 4)] for t, v in by.items()], key=lambda x: -x[2])
    worst = np.argsort(-gap)[:5]; out["worst_books"] = [[w["books"][i], meta[w["books"][i]]["title"], round(float(gap[i]), 3)] for i in worst]; return out


def training_part(w, l):
    keys = ("steps", "best_step", "tokens_per_char", "trainable", "size", "train_seconds", "peak_gb")
    f = lambda r: {k: r.get(k) for k in keys} | dict(stopped_early=r.get("best_step") is not None and r.get("steps") is not None and r["best_step"] < r["steps"], last_valid=r["curve"][-1] if r.get("curve") else None, best_valid=min(c[1] for c in r["curve"]) if r.get("curve") else None)
    return dict(winner=f(w), loser=f(l))


def items_part(w, l, folder):
    t3 = json.loads((folder / "items_t3.json").read_text()); t4 = json.loads((folder / "items_t4.json").read_text()); out = {}
    for name, items, kw in (("t4_pair", t4, "pair"), ("t4_position", t4, "position")):
        g = collections.defaultdict(lambda: [0, 0, 0])
        for it, a, b in zip(items, w["t4_correct"], l["t4_correct"]): x = g[it[kw]]; x[0] += 1; x[1] += a; x[2] += b
        out[name] = sorted([[k, n, round(a / n, 3), round(b / n, 3)] for k, (n, a, b) in g.items()], key=lambda r: r[3] - r[2])
    freq = collections.Counter(it["char"] for it in t3); band = lambda c: "흔함(문항 10개 이상)" if freq[c] >= 10 else "드묾"
    g = collections.defaultdict(lambda: [0, 0, 0])
    for it, a, b in zip(t3, w["t3_correct"], l["t3_correct"]): x = g[band(it["char"])]; x[0] += 1; x[1] += a; x[2] += b
    out["t3_band"] = [[k, n, round(a / n, 3), round(b / n, 3)] for k, (n, a, b) in g.items()]
    only = [i for i, (a, b) in enumerate(zip(w["t3_correct"], l["t3_correct"])) if a and not b]; out["t3_only_winner_examples"] = [[t3[i]["jamo"], t3[i]["modern"]] for i in only[:8]]
    out["t3"] = [w["t3"], l["t3"]]; out["t4"] = [w["t4"], l["t4"]]; return out


def book_meta():
    import slm_common as sc
    docs, texts, test, train = sc.load_data(); out = {}
    for i in test:
        t = texts[i][:40000]; d = docs[i]; out[d["id"]] = dict(title=d["title"], type=d["type"], year=d.get("year"), length=len(texts[i]), pua_share=sum(0xE000 <= ord(c) <= 0xF8FF for c in t) / max(1, len(t)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="data/slm"); folder = Path(ap.parse_args().dir)
    rows = {r["key"]: r for r in map(json.loads, (folder / "select.jsonl").open())}; dec = json.loads((folder / "decision.json").read_text()); meta = book_meta(); report = []
    for stage in ("A1", "A2", "A3"):
        d = dec.get(stage, {})
        if d.get("status") != "decided": continue
        for duel in d["duels"]:
            wk = duel["winner"]; lk = duel["candidate"] if wk == duel["champion"] else duel["champion"]; w, l = rows[wk], rows[lk]
            rec = dict(stage=stage, winner=wk, loser=lk, decided_by=duel["by"], bpc=[w["bpc_mean"], l["bpc_mean"]], books=books_part(w, l, meta), training=training_part(w, l), items=items_part(w, l, folder))
            cw, cl = class_bits(wk, w, folder), class_bits(lk, l, folder)
            rec["classes"] = compare_classes(cw, cl) if cw and cl else "글자 종류별 비트 없음(저장된 학습 부분이 없거나 R2)"
            report.append(rec); print(stage, wk, ">", lk, flush=True)
        for k, v in d.get("reference", {}).items():
            report.append(dict(stage=stage, reference=k, bpc=v, note="참고값(대결에서 뺌, 설계 §2)", training=training_part(rows[d["winner"]], rows[k]), books=books_part(rows[d["winner"]], rows[k], meta)))
    (folder / "loser.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    lines = []
    for r in report:
        if "reference" in r: lines.append(f"[{r['stage']}] 참고 {r['reference']}: BPC {r['bpc']}, 책 {r['books']['books']}권 중 승자보다 나쁜 책 {r['books']['loser_worse_share']:.0%}"); continue
        lines.append(f"[{r['stage']}] 승자 {r['winner']} 대 패자 {r['loser']} ({r['decided_by']}): BPC {r['bpc'][0]} 대 {r['bpc'][1]}")
        if isinstance(r["classes"], dict):
            for c in r["classes"]["by_class"]: lines.append(f"    {c['cls']:12} 비중 {c['share']:.1%}  글자당 비트 {c['winner_bits_per_char']} 대 {c['loser_bits_per_char']}  격차 기여 {c['gap_contribution']:+.4f}")
        b = r["books"]; lines.append(f"    책: 패자가 나쁜 책 {b['loser_worse_share']:.0%}, PUA 비중과의 순위상관 {b.get('spearman_gap_pua_share')}, 격차가 큰 유형 {b['gap_by_type'][:3]}")
        t = r["training"]; lines.append(f"    학습: 승자 {t['winner']}\n          패자 {t['loser']}")
        it = r["items"]; lines.append(f"    T3 {it['t3']}  T4 {it['t4']}  패자가 가장 약한 T4 짝 {it['t4_pair'][:3]}")
    (folder / "loser.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__": main()
