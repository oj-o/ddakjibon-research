"""Study ⑪, loser analysis of A1: is R3's gain over R1 the longer text that fits in the same window? R3 spends 0.904 tokens per
character, R1 1.211, so the 1,024-token window holds ~34% more text under R3. Scores the saved A1-R1 model with a window that holds as
much TEXT as R3's (1,024 x 1.211 / 0.904 tokens, same share of guaranteed context), and the saved A1-R3 model with a window that holds as
little as R1's — on the same test books (first 40,000 characters). If R1 with the long window closes most of the gap, the gain is context.
Kanana's position limit is far above these windows. Writes data/slm/context.json. GPU ≤ 20 GB.
Run: PYTHONHASHSEED=0 PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_context.py"""
import json, sys, math
from pathlib import Path
import numpy as np, torch
import slm_common as sc, slm_select as ss

LN2 = math.log(2)


def load(arm, row):
    m = ss.Slm(row["config"]); m.adapt(); state = torch.load(Path("runs/slm") / f"{arm}.pt", map_location="cpu"); state.pop("_extra", None); params = dict(m.net.named_parameters())
    with torch.no_grad():
        for n, t in state.items(): params[n].copy_(t.to(params[n].device, params[n].dtype))
    m.net.eval(); return m


def bpc(m, t, size):
    """Study ⑥'s windowed BPC with any window: step = 3/4 of the window, so at least 1/4 of it is context after the first window."""
    x = m.ids(t); step = size * 3 // 4; s = 0.
    for a in range(0, max(1, len(x) - 1), step):
        v = m.losses(x[a:a + size]); s += float(v[(0 if a == 0 else size - step - 1):].sum())
        if a + size >= len(x): break
    return s / LN2 / (len(t) - 1)


def f1():
    """F1 (§19): the F1 runs at the standard window (1024) and at the window that holds the other representation's text, next to A1 (context.json)."""
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    rows = {r["key"]: r for r in map(json.loads, open("data/slm/select.jsonl"))}; docs, texts, test, train = sc.load_data(); T = [texts[i][:40000] for i in test]
    base = json.load(open("data/slm/context.json")); ratio = base["ratio"]; out = dict(a1=base["summary"], ratio=ratio)
    for arm, sizes in (("F1-R1-s686", (1024, round(1024 * ratio))), ("F1-R3-s382", (1024, round(1024 / ratio)))):
        if arm not in rows or rows[arm].get("status", "done") != "done" or not (Path("runs/slm") / f"{arm}.pt").exists(): out[arm] = "missing"; continue
        m = load(arm, rows[arm]); res = {}
        for size in sizes:
            b = [bpc(m, t, size) for t in T]; res[str(size)] = dict(bpc=round(float(np.mean(b)), 4), per_book=[round(x, 4) for x in b]); print(arm, size, res[str(size)]["bpc"], flush=True)
        out[arm] = res; del m; torch.cuda.empty_cache()
    Path("data/slm/context_f1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print({k: v for k, v in out.items() if k != "a1"} if False else "saved data/slm/context_f1.json")


def main():
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    rows = {r["key"]: r for r in map(json.loads, open("data/slm/select.jsonl"))}; docs, texts, test, train = sc.load_data(); T = [texts[i][:40000] for i in test]
    r1, r3 = rows["A1-R1"], rows["A1-R3"]; ratio = r1["tokens_per_char"] / r3["tokens_per_char"]; out = dict(tokens_per_char=[r1["tokens_per_char"], r3["tokens_per_char"]], ratio=round(ratio, 4))
    for arm, sizes in (("A1-R1", (1024, round(1024 * ratio))), ("A1-R3", (1024, round(1024 / ratio)))):
        m = load(arm, rows[arm]); res = {}
        for size in sizes:
            b = [bpc(m, t, size) for t in T]; res[str(size)] = dict(bpc=round(float(np.mean(b)), 4), per_book=[round(x, 4) for x in b]); print(arm, size, res[str(size)]["bpc"], flush=True)
        out[arm] = res; del m; torch.cuda.empty_cache()
    a, b = out["A1-R1"], out["A1-R3"]; s1, s3 = sorted(a, key=int), sorted(b, key=int)
    r1_short, r1_long = a["1024"]["bpc"], a[max(s1, key=int)]["bpc"]; r3_short, r3_std = b[min(s3, key=int)]["bpc"], b["1024"]["bpc"]
    out["summary"] = dict(gap_at_1024=round(r1_short - r3_std, 4), r1_gain_from_long_window=round(r1_short - r1_long, 4), r3_loss_from_short_window=round(r3_short - r3_std, 4),
                          gap_same_text_window=[round(r1_long - r3_std, 4), round(r1_short - r3_short, 4)],
                          share_of_gap_explained_by_context=round((r1_short - r1_long) / max(1e-9, r1_short - r3_std), 3))
    Path("data/slm/context.json").write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__": f1() if sys.argv[1:] == ["f1"] else main()
