"""C6 route 2/3 input: many-pair Gotoh alignment of corresponding windows of the variant families (data/br/stemma.json).
Texts are built as rs_bench.k_align does (br_stemma.Text keys; syllable code = ord - 0xAC00, u16). For every pair of witnesses
in a family, window k (L syllables) of the shorter text is aligned with the window at the same relative place in the longer.
Writes WORK/align/{meta.json, A.u16, B.u16} ([P][L] row-major). CPU only, reads only."""
import itertools, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
import br_stemma as S
from dh_data import documents
from genre_catalog import load

WORK = Path(os.environ.get("C6_WORK", "/tmp/claude-1000/s/790160340990/scratchpad/c6")) / "align"; WORK.mkdir(parents=True, exist_ok=True)
L = int(os.environ.get("C6_L", "1000"))

docs = {x["id"][-5:]: x for x in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; st = json.load(open("data/br/stemma.json"))
code = lambda t: np.array([ord(c) - 0xAC00 for c in t], np.uint16)
A, B, info = [], [], []
for fi, f in enumerate(st["families"]):
    seqs = [code(S.Text(docs[i], raw[i]).key) for i in f["ids"]]
    for a, b in itertools.combinations(range(len(seqs)), 2):
        x, y = (seqs[a], seqs[b]) if len(seqs[a]) <= len(seqs[b]) else (seqs[b], seqs[a])
        for k in range(len(x) // L):
            j = int(round(k * L * (len(y) - L) / max(1, len(x) - L))); A.append(x[k * L:(k + 1) * L]); B.append(y[j:j + L])
        info.append(dict(family=fi, pair=[f["ids"][a], f["ids"][b]], windows=len(x) // L))
np.stack(A).tofile(WORK / "A.u16"); np.stack(B).tofile(WORK / "B.u16")
meta = dict(P=len(A), L=L, families=len(st["families"]), family_sizes=[len(f["ids"]) for f in st["families"]], pairs=info)
json.dump(meta, open(WORK / "meta.json", "w"), ensure_ascii=False); print(meta["P"], meta["family_sizes"])
