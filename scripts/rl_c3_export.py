"""C3 input for the Rust ownership model (EXPERIMENT_RUST_LANG.md, C3). Reads only; writes data/rl/c3_input.json.
Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c3_export.py"""
import hashlib, json, re, sys, unicodedata
sys.path.insert(0, "scripts")
from dh_data import documents


def publishers(p):
    """'大昌書院: 普及書館' -> ['大昌書院', '普及書館']; unknown publisher -> []. Same rule as br_reuse b6 for the first name."""
    if re.search("不明|미상|불명", unicodedata.normalize("NFKC", p)): return []      # NFKC: 發行者不明 is written with a compatibility character
    return [q.strip() for q in p.split(":") if q.strip()]


def main():
    docs = documents(False)
    R = json.load(open("data/br/reuse.json"))
    books = [dict(id=d["id"][-5:], title=d["title"], year=d["year"], publishers=publishers(d["publisher"]), publisher_raw=d["publisher"],
                  series=d["series"], type=d["type"], kin=d["kin"], length=len(d["key"].replace(" ", ""))) for d in docs]
    pairs = [{k: p[k] for k in ("a", "b", "s", "l", "extent", "same", "longest", "syllables", "kin", "kind", "blocks")} for p in R["b3"]["pairs"]]
    style = [dict(a=r["a"], b=r["b"], score=r["score"], source=r["source"]) for r in R["b4"]["pairs"]]
    out = dict(source=dict(reuse=hashlib.sha256(open("data/br/reuse.json", "rb").read()).hexdigest()), books=books, pairs=pairs, style=style)
    json.dump(out, open("data/rl/c3_input.json", "w"), ensure_ascii=False)
    print(len(books), "books", len(pairs), "pairs", len(style), "directions")


if __name__ == "__main__": main()
