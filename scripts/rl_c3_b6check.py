"""C3 side finding: br_reuse b6 ('같은 발행처') treats unknown publishers as a publisher.
br_reuse uses re.search("不明|미상", publisher). The corpus writes 發行者不明 with U+F967 (a compatibility character), and 발행자불명 has neither word.
So the 12 books of unknown publisher fall into two 'publishers'. This script recomputes the b6 share both ways on the same links.
Reads data/br/reuse.json and data/rl/c3_input.json; writes data/rl/c3_b6check.json. Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c3_b6check.py"""
import json, re, unicodedata
import numpy as np


def main():
    I = json.load(open("data/rl/c3_input.json")); R = json.load(open("data/br/reuse.json"))
    books = I["books"]; at = {b["id"]: i for i, b in enumerate(books)}
    kin = np.array([b["kin"] or b["id"] for b in books])
    pairs = [p for p in R["b3"]["pairs"] if not p["kin"] and p["syllables"] >= 200]
    link = {tuple(sorted((kin[at[p["a"]]], kin[at[p["b"]]]))): (at[p["a"]], at[p["b"]]) for p in pairs}
    E = np.array(list(link.values()))
    raw = [b["publisher_raw"] for b in books]
    old = np.array([p.split(":")[0].strip() if not re.search("不明|미상", p) else "" for p in raw])                      # br_reuse b6 as written
    new = np.array([p.split(":")[0].strip() if not re.search("不明|미상|불명", unicodedata.normalize("NFKC", p)) else "" for p in raw])
    rng = np.random.default_rng(0); perms = [rng.permutation(len(books)) for _ in range(2000)]
    out = dict(links=len(E), unknown_books=int((new == "").sum()), unknown_books_seen_by_br_reuse=int((old == "").sum()))
    for name, pub in (("br_reuse 규칙", old), ("고친 규칙", new)):
        q = lambda o: float(((pub[o][E[:, 0]] == pub[o][E[:, 1]]) & (pub[o][E[:, 0]] != "")).mean())
        real = q(np.arange(len(books))); null = np.array([q(o) for o in perms])
        both_unknown = int(sum(new[a] == "" and new[b] == "" and pub[a] == pub[b] and pub[a] != "" for a, b in E))
        out[name] = dict(share=round(real, 3), expected=round(float(null.mean()), 3), p=round(float((1 + (null >= real).sum()) / 2001), 4), links_counted_same_because_both_unknown=both_unknown)
    json.dump(out, open("data/rl/c3_b6check.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__": main()
