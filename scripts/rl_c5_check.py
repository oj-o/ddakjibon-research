"""C5 of study ⑩: compare the native and wasm outputs of rust_lang_study/c5 with the Python references (scripts/rl_c5_export.py).
Run after: node rust_lang_study/c5/js/run.js <wasm> <dir> and the native c5 binary on the same blobs (see rl_c5_build.py).
Usage: rl_c5_check.py DIR -> data/rl/c5_check.json"""
import hashlib, json, math, struct, sys
from fractions import Fraction
import numpy as np
from pathlib import Path

D = Path(sys.argv[1]); OUT = Path("data/rl")
ref = json.load(open(OUT / "c5_ref.json")); gi = json.load(open(OUT / "c5_gboot_input.json")); fi = json.load(open(OUT / "c5_fitch_input.json"))
NAMES = ["diff", "ci_lo", "ci_hi", "p", "le0", "ge0", "p_round4", "p_holm"]


def gboot(b):
    n = len(gi["tests"]); v = np.frombuffer(b[:n * 64], "<f8").reshape(n, 8); return v, struct.unpack("<Q", b[n * 64:n * 64 + 8])[0]


def fitch(b, boot):
    w = np.frombuffer(b, "<u8").astype(np.int64); tops = w[3:3 + boot].tolist(); ns = int(w[3 + boot]); sp = {}
    for k in range(ns):
        q, s = int(w[4 + boot + 2 * k]), int(w[5 + boot + 2 * k]); sp[",".join(str(i) for i in range(32) if q >> i & 1)] = s
    return dict(best=int(w[0]), length=int(w[1]), ties=int(w[2]), tops=tops, splits=sp)


def flat(b):
    n = struct.unpack("<Q", b[:8])[0]; f = b[8:8 + 2 * n]; off = 8 + 2 * n; off += (-off) % 8; p = b[off:off + 4 * n]
    return dict(syllables=n, flat_u16_sha256=hashlib.sha256(f).hexdigest(), places_u32_sha256=hashlib.sha256(p).hexdigest())


def ulps(a, b):
    if a == b or (math.isnan(a) and math.isnan(b)): return 0
    ia, ib = [struct.unpack("<q", struct.pack("<d", x))[0] for x in (a, b)]
    ia, ib = [x if x >= 0 else -(1 << 63) - x for x in (ia, ib)]; return abs(ia - ib)


def main():
    out = {}
    for tgt in ("nat", "wasm"):
        v, h = gboot((D / f"{tgt}_gboot.out").read_bytes()); bit = dict(diff=0, ci=0, p=0, tails=0); rounded = dict(diff=0, ci=0, p=0, p_holm=0); holm_n = 0
        for t, r in zip(gi["tests"], v):
            py, o = t["py"], t["orig"]
            bit["diff"] += r[0] == py["diff"]; bit["ci"] += (r[1] == py["ci"][0]) and (r[2] == py["ci"][1]); bit["p"] += r[3] == py["p"]; bit["tails"] += (r[4] == py["le0"]) and (r[5] == py["ge0"])
            rounded["diff"] += round(r[0], 3) == o["diff"]; rounded["ci"] += [round(r[1], 3), round(r[2], 3)] == o["ci"]; rounded["p"] += r[6] == o["p"]
            if "p_holm" in o: holm_n += 1; rounded["p_holm"] += r[7] == o["p_holm"]
        # 'both' decisions (Holm <= .05 in both models, same sign) rebuilt from the kernel output
        by = {t["id"]: r for t, r in zip(gi["tests"], v)}; both_ok = 0; both = ref["gboot"]["both"]; changed = []
        for key, val in both.items():
            tab, k = key.split("|", 1); rs = [by[f"{tab}|{k}|{m}"] for m in ("gemma", "qwen")]
            mine = all(x[7] <= .05 for x in rs) and len({np.sign(x[0]) for x in rs}) == 1
            both_ok += mine == val
            if mine != val: changed.append(key)
        fr = fitch((D / f"{tgt}_fitch.out").read_bytes(), fi["boot"]); rf = ref["fitch"]
        fl = flat((D / f"{tgt}_flat.out").read_bytes()); rl = ref["flat"]
        bit = {k: int(x) for k, x in bit.items()}; rounded = {k: int(x) for k, x in rounded.items()}; both_ok = int(both_ok)
        out[tgt] = dict(gboot=dict(tests=len(gi["tests"]), bit_identical_to_python=bit, equal_to_people_json_rounded=rounded, holm_tests=holm_n,
                                   both_decisions=len(both), both_equal=both_ok, both_changed=changed, replicate_fnv=hex(h)),
                        fitch=dict(best=fr["best"] == rf["best"], length=fr["length"] == rf["length"], ties=fr["ties"] == rf["ties"], tops_equal=fr["tops"] == rf["tops"],
                                   splits=fr["splits"], splits_equal=fr["splits"] == rf["splits"], values=dict(length=fr["length"], ties=fr["ties"])),
                        flat={k: fl[k] == rl[k] for k in fl})
    out["native_vs_wasm_bytes_equal"] = {k: (D / f"nat_{k}.out").read_bytes() == (D / f"wasm_{k}.out").read_bytes() for k in ("gboot", "fitch", "flat", "fpprobe")}
    # fpprobe: per function, how many results differ in bits between native and wasm, and against CPython's math (the platform libm)
    w = np.frombuffer((D / "in_fpprobe.blob").read_bytes(), "<f8"); xs = [float(x) for x in w[1:]]   # the very inputs of both runs
    fn = ["exp", "ln", "sin", "cos", "tan", "atan", "cbrt_powf", "ln_1p", "sqrt", "mul_add", "x*x-1"]
    py = [math.exp, lambda x: math.log(x) if x > 0 else (float("-inf") if x == 0 else float("nan")), math.sin, math.cos, math.tan, math.atan,
          lambda x: math.pow(x, 1 / 3) if x >= 0 else float("nan"), lambda x: math.log1p(x) if x > -1 else (float("-inf") if x == -1 else float("nan")),
          lambda x: math.sqrt(x) if x >= 0 else float("nan"), lambda x: float(Fraction(x) * Fraction(x) - 1), lambda x: x * x - 1]
    n = len(xs); ref_v = []
    for k in range(len(fn)):
        pv = []
        for x in xs:
            try: pv.append(py[k](x))
            except OverflowError: pv.append(float("inf"))
            except ValueError: pv.append(float("nan"))
        ref_v.append(np.array(pv))
    # variants: default std math (native = glibc libm, wasm = Rust's libm port), and feature portable-math (libm crate on both)
    var = {v: np.frombuffer((D / f"{v}_fpprobe.out").read_bytes(), "<f8") for v in ("nat", "wasm", "pm_nat", "pm_wasm") if (D / f"{v}_fpprobe.out").exists()}
    bits = lambda x: x.view("<u8")
    def cmp(x, y):     # value differences (NaN = NaN) and pure NaN-bit differences
        vd = int(sum(ulps(float(p), float(q)) > 0 for p, q in zip(x, y))); bd = int((bits(x) != bits(y)).sum())
        return dict(value_differ=vd, bits_differ=bd, max_ulp=int(max(ulps(float(p), float(q)) for p, q in zip(x, y))))
    fp = {}
    for k, name in enumerate(fn):
        sl = lambda v: var[v][k * n:(k + 1) * n]; row = dict(n=n)
        for p_, q_ in (("nat", "wasm"), ("pm_nat", "pm_wasm"), ("nat", "pm_nat"), ("wasm", "pm_wasm")):
            if p_ in var and q_ in var: row[f"{p_}_vs_{q_}"] = cmp(sl(p_), sl(q_))
        for v in var: row[f"{v}_vs_cpython"] = cmp(sl(v), ref_v[k])
        fp[name] = row
    cases = ["0/0", "-(0/0)", "NaN+1", "NaN*-1", "inf-inf", "abs(-NaN)", "sqrt(0)*-1", "NaN.min(1)", "(0/0).max(1)"]
    fp["nan_bits"] = dict(cases=cases, **{v: [hex(int(x)) for x in bits(var[v][len(fn) * n:])] for v in var})
    out["fpprobe"] = fp
    wt = json.load(open(D / "wasm_times.json")); nt = json.load(open(D / "native_times.json")) if (D / "native_times.json").exists() else {}
    out["times"] = dict(wasm=wt["times"], native=nt, node=wt["node"])
    json.dump(out, open(OUT / "c5_check.json", "w"), ensure_ascii=False, indent=1)
    for t in ("nat", "wasm"): print(t, json.dumps({k: v for k, v in out[t].items()}, ensure_ascii=False)[:900])
    print(out["native_vs_wasm_bytes_equal"]); [print(k, v) for k, v in fp.items()]; print(fp["nan_bits"])


if __name__ == "__main__":
    main()
