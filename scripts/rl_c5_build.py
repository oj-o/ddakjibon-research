"""C5 of study ⑩: reproducible builds of rust_lang_study/c5 (native x86_64 and wasm32), then the kernel runs and checks.

Each configuration is built twice from clean: copy A in a short path, copy B in a longer, different path, built some time
later, with a different job count (-j8 vs -j1), SOURCE_DATE_EPOCH, TZ and LANG. The SHA-256 of the artifacts are compared;
when they differ, the copy paths and the cargo home are searched in the bytes. Build times and sizes are recorded.
Writes data/rl/c5_builds.json. Then (step "run") the kernels run natively and under Node, and scripts/rl_c5_check.py compares.
Usage: rl_c5_build.py [builds] [run]"""
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path.cwd(); SRC = ROOT / "rust_lang_study/c5"; SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "c5"
RB = SCR / "rb"; CARGO = Path.home() / ".cargo/bin/cargo"; OUT = ROOT / "data/rl"
TARGETS = {"native": ("x86_64-unknown-linux-gnu", "release/c5"), "wasm": ("wasm32-unknown-unknown", "release/c5k.wasm")}
A = RB / "a" / "c5"; B = RB / "build_somewhere_else_with_a_longer_name" / "user" / "work" / "c5"

# name: (cargo env, extra cargo args, rustflags template ({P} = the copy's path, {H} = cargo home), toolchain A, toolchain B, own cargo home)
CONFIGS = {
    "default":            ({}, [], "", None, None, False),
    "portable_math":      ({}, ["--features", "portable-math"], "", None, None, False),
    "portable_math_own_cargo_home": ({}, ["--features", "portable-math"], "", None, None, True),
    "debuginfo":          ({"CARGO_PROFILE_RELEASE_DEBUG": "true"}, [], "", None, None, False),
    "debuginfo_remap":    ({"CARGO_PROFILE_RELEASE_DEBUG": "true"}, [], "--remap-path-prefix={P}=/build/c5 --remap-path-prefix={H}=/cargo", None, None, False),
    "own_cargo_home_remap": ({}, ["--features", "portable-math"], "--remap-path-prefix={P}=/build/c5 --remap-path-prefix={H}=/cargo", None, None, True),
    "cgu1":               ({"CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1"}, [], "", None, None, False),
    "lto_strip_abort":    ({"CARGO_PROFILE_RELEASE_LTO": "fat", "CARGO_PROFILE_RELEASE_CODEGEN_UNITS": "1", "CARGO_PROFILE_RELEASE_STRIP": "symbols", "CARGO_PROFILE_RELEASE_PANIC": "abort"}, [], "", None, None, False),
    "toolchain_stable_vs_pinned": ({}, [], "", "1.97.1-x86_64-unknown-linux-gnu", "stable-x86_64-unknown-linux-gnu", False),
    "target_cpu_native":  ({}, [], "-C target-cpu=native", None, None, False),
}


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fresh_copy(dst):
    if dst.exists(): shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml"): shutil.copy2(SRC / f, dst / f)
    shutil.copytree(SRC / "src", dst / "src")


def build(name, which):
    env_x, args, rf, tca, tcb, own_home = CONFIGS[name]; P = A if which == "A" else B; fresh_copy(P)
    env = dict(os.environ, **env_x, SOURCE_DATE_EPOCH="1700000000" if which == "A" else "1800000000", TZ="UTC" if which == "A" else "Asia/Seoul", LANG="C" if which == "A" else "ko_KR.UTF-8")
    home = (P.parent / "cargo_home") if own_home else Path(env.get("CARGO_HOME", Path.home() / ".cargo"))
    if own_home:
        if home.exists(): shutil.rmtree(home)
        home.mkdir(parents=True); env["CARGO_HOME"] = str(home)     # libm is fetched again from crates.io into this home
    tc = tca if which == "A" else tcb
    if tc: env["RUSTUP_TOOLCHAIN"] = tc
    env["RUSTUP_HOME"] = str(Path.home() / ".rustup")
    flags = rf.format(P=P, H=home).split()
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(flags); env.pop("RUSTFLAGS", None)
    out = {"path": str(P), "time": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": 8 if which == "A" else 1, "toolchain": tc or "rust-toolchain.toml (1.97.1)"}
    for k, (triple, art) in TARGETS.items():
        tdir = P / "target"; t0 = time.perf_counter()
        r = subprocess.run([str(CARGO), "build", "--release", "--locked", "-j", str(out["jobs"]), "--target", triple, *args] + (["--lib"] if k == "wasm" else []),
                           cwd=P, env=env, capture_output=True, text=True)
        secs = time.perf_counter() - t0
        if r.returncode: out[k] = dict(error=r.stderr[-2000:]); continue
        f = tdir / triple / art; data = f.read_bytes()
        out[k] = dict(sha256=sha(f), bytes=len(data), build_seconds=round(secs, 2), path_hits=data.count(str(P).encode()), cargo_home_hits=data.count(str(home).encode()),
                      home_dir_hits=data.count(str(Path.home()).encode()))
        keep = SCR / "artifacts" / name / which; keep.mkdir(parents=True, exist_ok=True); shutil.copy2(f, keep / f.name)
    return out


def builds():
    res = {"rustc": subprocess.run([str(CARGO.parent / "rustc"), "-vV"], capture_output=True, text=True, cwd=SRC).stdout, "configs": {}}
    for name in CONFIGS: res["configs"][name] = {"A": build(name, "A")}; print(name, "A", {k: res["configs"][name]["A"].get(k, {}).get("sha256", "ERR")[:12] for k in TARGETS}, flush=True)
    time.sleep(90)       # B later: a different time of day for every configuration
    for name in CONFIGS:
        res["configs"][name]["B"] = b = build(name, "B"); a = res["configs"][name]["A"]
        res["configs"][name]["same"] = {k: a.get(k, {}).get("sha256") == b.get(k, {}).get("sha256") for k in TARGETS}
        print(name, "B", res["configs"][name]["same"], flush=True)
    # cross-configuration: which settings change the bytes (A copies)
    d = res["configs"]; res["cross"] = {f"default_vs_{n}": {k: d["default"]["A"][k].get("sha256") == d[n]["A"][k].get("sha256") for k in TARGETS} for n in CONFIGS if n != "default"}
    json.dump(res, open(OUT / "c5_builds.json", "w"), indent=1)


def run():
    """Kernels: the default artifacts (A) natively and under Node; portable-math artifacts for the float probe."""
    art = SCR / "artifacts"; nat = art / "default/A/c5"; wasm = art / "default/A/c5k.wasm"
    r = subprocess.run(["node", str(SRC / "js/run.js"), str(wasm), str(SCR)], capture_output=True, text=True, check=True); print(r.stdout)
    nt = {}
    for k in ("gboot", "fitch", "flat", "fpprobe"):
        e = subprocess.run([str(nat), k, str(SCR / f"in_{k}.blob"), str(SCR / f"nat_{k}.out"), "1" if k == "fpprobe" else "5"], capture_output=True, text=True, check=True).stderr
        nt[k] = dict(median=float(e.split("seconds=")[1].split()[0]), runs=int(e.split("runs=")[1]))
    json.dump(nt, open(SCR / "native_times.json", "w"))
    pn = art / "portable_math/A/c5"; pw = art / "portable_math/A/c5k.wasm"
    subprocess.run([str(pn), "fpprobe", str(SCR / "in_fpprobe.blob"), str(SCR / "pm_nat_fpprobe.out")], check=True, capture_output=True)
    js = ("const fs=require('fs'),C5=require(process.argv[1]);const i=new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(process.argv[2])),{});"
          "fs.writeFileSync(process.argv[4],C5.runWasm(i,4,new Uint8Array(fs.readFileSync(process.argv[3]))).out)")
    subprocess.run(["node", "-e", js, str(SRC / "js/c5.js"), str(pw), str(SCR / "in_fpprobe.blob"), str(SCR / "pm_wasm_fpprobe.out")], check=True)
    subprocess.run([sys.executable, "scripts/rl_c5_check.py", str(SCR)], check=True)


if __name__ == "__main__":
    steps = sys.argv[1:] or ["builds", "run"]
    if "builds" in steps: builds()
    if "run" in steps: run()
