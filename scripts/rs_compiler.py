"""Rust study, step 4 (RESULTS_RUST.md): compiler settings. Every variant is built from clean in its own target dir (rust_study/target/cc/<name>, rayon included),
then rebuilt once after touching lib.rs (incremental); binary size; run time of each kernel (1 thread, median) on the inputs of rs_bench.py, outputs checked against
the Python references. Also: SIMD instructions in the kernel functions (objdump), bounds checks (feature unchecked), PGO (llvm-profdata from the official
llvm-tools 1.97.1 tarball, unpacked under rust_study/target/dl), threads 1/2/4/8.   rs_compiler.py -> data/rs/compiler.json"""
import json, os, re, shutil, statistics, subprocess, sys, time
sys.path.insert(0, "scripts")
from pathlib import Path
import rs_bench as B

ROOT = Path("rust_study").resolve(); CC = ROOT / "target/cc"; CARGO = os.path.expanduser("~/.cargo/bin/cargo"); OUT = Path("data/rs/compiler.json")
PROFDATA = next(Path("rust_study/target/dl/x").rglob("llvm-profdata"), None) if Path("rust_study/target/dl/x").exists() else None
K = [("flat", "flat", ()), ("ngram64", "ngram", B.NG), ("seeds", "seeds", ()), ("detect", "detect", ()), ("fitch_direct", "fitch", ()), ("fitch_weighted", "fitch", ()), ("gboot", "gboot", ()), ("gotoh", "align", ()), ("logreg", "logreg_dense_1208", (1.0, 1e-6))]
CHECK = {"flat": "flat", "ngram64": "ngram", "seeds": "seeds", "detect": "detect", "fitch_direct": "fitch", "fitch_weighted": "fitch", "gboot": "gboot", "logreg": "logreg"}
BASE = dict(opt="3", lto="false", cgu="16", panic="unwind", native=False, unchecked=False)
VARIANTS = {"O0": dict(opt="0"), "O1": dict(opt="1"), "O2": dict(opt="2"), "O3 (cargo release 기본)": {}, "Os": dict(opt="s"), "Oz": dict(opt="z"),
            "O3 lto=thin": dict(lto="thin"), "O3 lto=fat": dict(lto="fat"), "O3 cgu=1": dict(cgu="1"), "O3 fat cgu=1": dict(lto="fat", cgu="1"),
            "O3 fat cgu=1 native": dict(lto="fat", cgu="1", native=True), "O3 fat cgu=1 native abort": dict(lto="fat", cgu="1", native=True, panic="abort"),
            "O3 native": dict(native=True), "O3 unchecked": dict(unchecked=True), "O3 fat cgu=1 native unchecked": dict(lto="fat", cgu="1", native=True, unchecked=True)}


def env_of(v, extra_flags=""):
    e = dict(os.environ, CARGO_PROFILE_RELEASE_OPT_LEVEL=v["opt"], CARGO_PROFILE_RELEASE_LTO=v["lto"], CARGO_PROFILE_RELEASE_CODEGEN_UNITS=v["cgu"], CARGO_PROFILE_RELEASE_PANIC=v["panic"])
    e["RUSTFLAGS"] = (" -C target-cpu=native" if v["native"] else "") + extra_flags; return e


def build(name, v, extra_flags="", clean=True):
    td = CC / re.sub(r"\W+", "_", name); 
    if clean and td.exists(): shutil.rmtree(td)
    cmd = [CARGO, "build", "--release", "-p", "kernels", "-j", "8", "--target-dir", str(td)] + (["--features", "unchecked"] if v["unchecked"] else [])
    a = time.perf_counter(); subprocess.run(cmd, cwd=ROOT, env=env_of(v, extra_flags), check=True, capture_output=True); t_clean = time.perf_counter() - a
    (ROOT / "kernels/src/lib.rs").touch(); a = time.perf_counter(); subprocess.run(cmd, cwd=ROOT, env=env_of(v, extra_flags), check=True, capture_output=True); t_inc = time.perf_counter() - a
    b = td / "release/rsbench"; return b, round(t_clean, 2), round(t_inc, 2), b.stat().st_size


def runall(binary, reps=5, threads=1, kernels=K):
    out = {}
    for k, d, args in kernels:
        r = B.rust(k, B.WORK / d, threads, reps, args, binary)
        if k == "gotoh": ok = bool((B.np.fromfile(B.WORK / d / "out_gotoh.bin", B.np.int64) == B.np.fromfile(B.WORK / d / "ref_gotoh.bin", B.np.int64)).all())
        else: ok = B.check(CHECK[k], B.WORK / d)
        out[k] = dict(median=r["median"], equal=ok)
    return out


def simd(binary):
    txt = subprocess.run(["objdump", "-d", "--no-show-raw-insn", "-C", str(binary)], capture_output=True, text=True).stdout; res = {}; cur = None
    for line in txt.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if m:
            name = m[1]; cur = next((f for f in ("flat", "doc_ngrams64", "seeds", "edits", "chain", "fitch", "boot_weighted", "gotoh", "loss_grad", "logreg") if re.search(rf"kernels::{f}\b", name) and "closure" not in name), None)
            if cur: res.setdefault(cur, dict(instructions=0, ymm_zmm=0, xmm_packed=0))
            continue
        if cur and "\t" in line:
            ins = line.split("\t", 1)[1].strip(); mn = ins.split()[0] if ins else ""; r = res[cur]; r["instructions"] += 1
            if "%ymm" in ins or "%zmm" in ins: r["ymm_zmm"] += 1
            elif "%xmm" in ins and (mn.startswith(("p", "vp")) or mn.endswith(("ps", "pd"))) and not mn.startswith(("vmovs", "movs")): r["xmm_packed"] += 1
    return res


def main():
    res = dict(rustc=subprocess.run([os.path.expanduser("~/.cargo/bin/rustc"), "-V"], capture_output=True, text=True).stdout.strip(), cpu=re.search(r"model name\s*:\s*(.*)", open("/proc/cpuinfo").read())[1], variants={})
    for name, ch in VARIANTS.items():
        v = {**BASE, **ch}; b, tc, ti, size = build(name, v); reps = 3 if v["opt"] in ("0", "1") else 5
        r = dict(settings=v, clean_build_s=tc, incremental_build_s=ti, binary_bytes=size, kernels=runall(b, reps)); res["variants"][name] = r; print(name, json.dumps(r, ensure_ascii=False), flush=True)
        if name in ("O3 (cargo release 기본)", "O3 fat cgu=1 native"): res.setdefault("simd", {})[name] = simd(b)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    if PROFDATA:
        v = {**BASE, "lto": "fat", "cgu": "1", "native": True}; prof = (CC / "pgo_data").resolve(); shutil.rmtree(prof, ignore_errors=True)
        b, tc, ti, size = build("pgo_gen", v, f" -Cprofile-generate={prof}"); runall(b, 1)
        subprocess.run([str(PROFDATA), "merge", "-o", str(prof / "merged.profdata"), str(prof)], check=True)
        b, tc2, ti2, size = build("pgo_use", v, f" -Cprofile-use={prof / 'merged.profdata'}")
        r = dict(settings={**v, "pgo": "trained on the same inputs it is timed on (optimistic)"}, clean_build_s=round(tc + tc2, 2), incremental_build_s=ti2, binary_bytes=size, kernels=runall(b, 5)); res["variants"]["O3 fat cgu=1 native + PGO"] = r; print("PGO", json.dumps(r, ensure_ascii=False), flush=True)
    best = CC / "O3_fat_cgu_1_native" / "release/rsbench"; th = {}
    for t in (1, 2, 4, 8): th[t] = {k: v["median"] for k, v in runall(best, 5, t, [x for x in K if x[0] in ("flat", "ngram64", "seeds", "detect", "fitch_direct", "fitch_weighted", "gboot", "logreg")]).items()}
    res["threads"] = th; OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1)); print("threads", th)


if __name__ == "__main__": main()
