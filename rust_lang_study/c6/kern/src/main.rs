//! C6 route 2: hand-written CUDA kernels (kernels/c6.cu, nvcc -> cubin/PTX) launched from Rust with cudarc,
//! each checked against the CPU Rust function it follows (rust_study_methods, rust_study/kernels; 8 threads).
//! Usage: c6-kern gboot IN.json OUT.json        group bootstrap; IN as rust_study_methods gboot (ia/ib: given indices)
//!        c6-kern signflip IN.json OUT.json     run-level sign-flip simulation; IN as signflip.rs "scenarios" (mode run)
//!        c6-kern exact OUT.json n1 n2 ..       exact sign-flip p of random vectors of length n (2^n patterns)
//!        c6-kern gotoh DIR OUT.json            many-pair Gotoh scores; DIR/meta.json {P, L}, DIR/A.u16, DIR/B.u16 ([P][L])
//!        c6-kern load OUT.json                 module load: cubin, PTX as written by nvcc 13.5, PTX with ISA 9.2
//! Env C6_MODULE=cubin|ptx92|nofma (default cubin; nofma: compiled with -fmad=false).
use cudarc::driver::{CudaContext, CudaModule, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use methods::{gdiff_rep, holm, percentile, Rng, Side};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;

const CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/c6.cubin"));
const CUBIN_NOFMA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/c6_nofma.cubin"));
const PTX95: &str = include_str!(concat!(env!("OUT_DIR"), "/c6.ptx"));
const PTX92: &str = include_str!(concat!(env!("OUT_DIR"), "/c6_92.ptx"));
const NVCC_TIMES: &str = include_str!(concat!(env!("OUT_DIR"), "/nvcc_times.txt"));

type R<T> = Result<T, Box<dyn std::error::Error>>;

fn module(ctx: &Arc<CudaContext>) -> R<(Arc<CudaModule>, f64)> {
    let t = Instant::now();
    let m = match std::env::var("C6_MODULE").as_deref() { Ok("ptx92") => ctx.load_module(Ptx::from_src(PTX92))?, Ok("nofma") => ctx.load_module(Ptx::from_binary(CUBIN_NOFMA.to_vec()))?, _ => ctx.load_module(Ptx::from_binary(CUBIN.to_vec()))? };
    Ok((m, t.elapsed().as_secs_f64()))
}
fn cfg(n: u64, block: u32) -> LaunchConfig { LaunchConfig { grid_dim: (n.div_ceil(block as u64) as u32, 1, 1), block_dim: (block, 1, 1), shared_mem_bytes: 0 } }
fn f64s(v: &Value) -> Vec<f64> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect() }
fn sync(s: &Arc<CudaStream>) -> R<()> { s.synchronize()?; Ok(()) }

// ---------------------------------------------------------------- group bootstrap
fn gboot(inp: &str, out: &str) -> R<()> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(inp)?)?; let tests = v["tests"].as_array().unwrap();
    let ctx = CudaContext::new(0)?; let st = ctx.default_stream(); let (m, load_s) = module(&ctx)?;
    let (mut s, mut n, mut ao, mut la, mut bo, mut lb): (Vec<f64>, Vec<f64>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let sides: Vec<(Side, Side)> = tests.iter().map(|t| (Side { s: f64s(&t["sa"]), n: f64s(&t["na"]) }, Side { s: f64s(&t["sb"]), n: f64s(&t["nb"]) })).collect();
    for (a, b) in &sides {
        ao.push(s.len() as i32); la.push(a.s.len() as i32); s.extend(&a.s); n.extend(&a.n);
        bo.push(s.len() as i32); lb.push(b.s.len() as i32); s.extend(&b.s); n.extend(&b.n);
    }
    let nt = tests.len(); let t_all = Instant::now();
    let (ds, dn, dao, dla, dbo, dlb) = (st.clone_htod(&s)?, st.clone_htod(&n)?, st.clone_htod(&ao)?, st.clone_htod(&la)?, st.clone_htod(&bo)?, st.clone_htod(&lb)?);
    let mut res = json!({"tests": nt, "module_load_seconds": load_s});
    if tests[0]["ia"].is_array() {
        // given indices: GPU and CPU per replicate, compared bit for bit
        let b = tests[0]["ia"].as_array().unwrap().len();
        let (mut ia, mut iao, mut ib, mut ibo): (Vec<i32>, Vec<i64>, Vec<i32>, Vec<i64>) = (vec![], vec![], vec![], vec![]);
        for t in tests { iao.push(ia.len() as i64); for r in t["ia"].as_array().unwrap() { ia.extend(r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32)) }
                         ibo.push(ib.len() as i64); for r in t["ib"].as_array().unwrap() { ib.extend(r.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32)) } }
        let (dia, diao, dib, dibo) = (st.clone_htod(&ia)?, st.clone_htod(&iao)?, st.clone_htod(&ib)?, st.clone_htod(&ibo)?);
        let mut d_out = st.alloc_zeros::<f64>(nt * b)?; let f = m.load_function("gboot_given")?;
        let (nt32, b32) = (nt as i32, b as i32); sync(&st)?; let t = Instant::now();
        let mut l = st.launch_builder(&f); l.arg(&ds).arg(&dn).arg(&dao).arg(&dla).arg(&dbo).arg(&dlb).arg(&dia).arg(&diao).arg(&dib).arg(&dibo).arg(&nt32).arg(&b32).arg(&mut d_out);
        unsafe { l.launch(cfg((nt * b) as u64, 256))? }; sync(&st)?; let k_s = t.elapsed().as_secs_f64();
        let g = st.clone_dtoh(&d_out)?;
        let t = Instant::now();
        let c: Vec<f64> = (0..nt * b).into_par_iter().map(|id| { let (ti, k) = (id / b, id % b); let (a, bb) = &sides[ti];
            let pa = &ia[(iao[ti] as usize + k * a.s.len())..][..a.s.len()]; let pb = &ib[(ibo[ti] as usize + k * bb.s.len())..][..bb.s.len()];
            bb.ratio(pb.iter().map(|&x| x as usize)) - a.ratio(pa.iter().map(|&x| x as usize)) }).collect();
        let c_s = t.elapsed().as_secs_f64();
        let same = g.iter().zip(&c).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
        let maxd = g.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        res["given"] = json!({"B": b, "replicates": nt * b, "bit_equal": same, "max_abs_diff": maxd, "gpu_kernel_seconds": k_s, "cpu_seconds": c_s});
    } else {
        let b_all = v["B"].as_u64().unwrap(); let seed = v["seed"].as_u64().unwrap_or(1); let chunk = v["chunk"].as_u64().unwrap_or(10_000);
        let keep = v["keep"].as_bool().unwrap_or(true); let nch = b_all.div_ceil(chunk);
        let f = m.load_function("gboot_chunks")?; let mut le = st.alloc_zeros::<u64>(nt)?; let mut ge = st.alloc_zeros::<u64>(nt)?;
        let mut kd = if keep { Some(st.alloc_zeros::<f64>(nt * b_all as usize)?) } else { None };
        let nt32 = nt as i32; sync(&st)?; let t = Instant::now();
        {
            let mut l = st.launch_builder(&f); l.arg(&ds).arg(&dn).arg(&dao).arg(&dla).arg(&dbo).arg(&dlb).arg(&nt32).arg(&b_all).arg(&chunk).arg(&nch).arg(&seed).arg(&mut le).arg(&mut ge);
            let null: u64 = 0; match kd.as_mut() { Some(x) => { l.arg(x); unsafe { l.launch(cfg(nt as u64 * nch, 64))?; } } None => { l.arg(&null); unsafe { l.launch(cfg(nt as u64 * nch, 64))?; } } }
        }
        sync(&st)?; let k_s = t.elapsed().as_secs_f64();
        let (gle, gge) = (st.clone_dtoh(&le)?, st.clone_dtoh(&ge)?); let gd = match &kd { Some(x) => st.clone_dtoh(x)?, None => vec![] };
        let gpu_total = t_all.elapsed().as_secs_f64();
        // CPU: the same streams (methods::Rng::stream(seed, test, chunk)), 8 threads, all replicates kept for comparison
        let t = Instant::now();
        let cpu: Vec<(Vec<f64>, u64, u64)> = (0..nt).into_par_iter().map(|ti| { let (a, bb) = &sides[ti];
            let parts: Vec<(Vec<f64>, u64, u64)> = (0..nch).into_par_iter().map(|c| { let mut r = Rng::stream(seed, ti as u64, c); let reps = chunk.min(b_all - c * chunk);
                let (mut v, mut le, mut ge) = (Vec::new(), 0, 0); for _ in 0..reps { let x = gdiff_rep(a, bb, &mut r); if x <= 0.0 { le += 1 } if x >= 0.0 { ge += 1 } if keep { v.push(x) } } (v, le, ge) }).collect();
            (parts.iter().flat_map(|p| p.0.clone()).collect(), parts.iter().map(|p| p.1).sum(), parts.iter().map(|p| p.2).sum()) }).collect();
        let c_s = t.elapsed().as_secs_f64();
        let counts_equal = (0..nt).all(|i| gle[i] == cpu[i].1 && gge[i] == cpu[i].2);
        let bit_equal = if keep { (0..nt).map(|i| gd[i * b_all as usize..(i + 1) * b_all as usize].iter().zip(&cpu[i].0).filter(|(x, y)| x.to_bits() == y.to_bits()).count()).sum::<usize>() } else { 0 };
        let mut rows: Vec<Value> = (0..nt).map(|i| { let q = gle[i].min(gge[i]) as f64 / b_all as f64; let p = (2.0 * q + 1.0 / b_all as f64).min(1.0);
            let ci = if keep { let mut d = gd[i * b_all as usize..(i + 1) * b_all as usize].to_vec(); json!(percentile(&mut d, &[2.5, 97.5])) } else { Value::Null };
            json!({"id": tests[i]["id"], "family": tests[i]["family"], "le0": gle[i], "ge0": gge[i], "p": p, "ci": ci}) }).collect();
        let mut fams: Vec<String> = vec![]; for r in &rows { let f = r["family"].as_str().unwrap_or("").to_string(); if !fams.contains(&f) { fams.push(f) } }
        for f in &fams { let ix: Vec<usize> = (0..nt).filter(|&i| rows[i]["family"].as_str().unwrap_or("") == f).collect(); let ph = holm(&ix.iter().map(|&i| rows[i]["p"].as_f64().unwrap()).collect::<Vec<_>>()); for (k, &i) in ix.iter().enumerate() { rows[i]["p_holm"] = json!(ph[k]) } }
        res["chunks"] = json!({"B": b_all, "chunk": chunk, "seed": seed, "keep": keep, "threads_gpu": nt as u64 * nch, "counts_equal": counts_equal, "replicates_bit_equal": bit_equal,
                               "replicates": if keep { nt as u64 * b_all } else { 0 }, "gpu_kernel_seconds": k_s, "gpu_total_seconds": gpu_total, "cpu_seconds": c_s, "cpu_threads": rayon::current_num_threads(), "results": rows});
    }
    std::fs::write(out, serde_json::to_string(&res)?)?; eprintln!("{}", serde_json::to_string(&res.as_object().unwrap().iter().filter(|(k, _)| *k != "chunks").collect::<Vec<_>>())?);
    if let Some(c) = res.get("chunks") { eprintln!("chunks: counts_equal {} bit_equal {} gpu {:.3}s cpu {:.3}s", c["counts_equal"], c["replicates_bit_equal"], c["gpu_kernel_seconds"], c["cpu_seconds"]); }
    Ok(())
}

// ---------------------------------------------------------------- sign flip, CPU reference copied from rust_study_methods/src/bin/signflip.rs
fn normal(r: &mut Rng) -> f64 { let (u, v) = (r.unit().max(1e-300), r.unit()); (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() }
fn draw(shape: &str, r: &mut Rng) -> f64 {
    match shape {
        "normal" => normal(r),
        "t3" => { let z = normal(r); let c = (0..3).map(|_| { let x = normal(r); x * x }).sum::<f64>(); z / (c / 3.0).sqrt() / 3f64.sqrt() }
        "exp" => -(r.unit().max(1e-300)).ln() - 1.0,
        "lognormal" => { let m = 0.5f64.exp(); let sd = ((1f64.exp() - 1.0) * 1f64.exp()).sqrt(); ((normal(r)).exp() - m) / sd }
        _ => panic!("shape"),
    }
}
fn exact_p(x: &[f64]) -> (f64, u64) {
    let n = x.len(); let obs: f64 = x.iter().sum::<f64>().abs(); let tol = 1e-12 * (1.0 + obs);
    let mut s: f64 = x.iter().sum(); let mut sign = vec![1.0f64; n]; let mut hit = 0u64; let total = 1u64 << n;
    for k in 0..total { if k > 0 { let b = k.trailing_zeros() as usize; s -= 2.0 * sign[b] * x[b]; sign[b] = -sign[b]; } if s.abs() >= obs - tol { hit += 1 } }
    (hit as f64 / total as f64, hit)
}
/// Ground truth for the exact test: the same Gray-code walk in exact fixed-point integers (x * 2^100 as i128; every x
/// with |x| >= 2^-40 is exact), so there is no rounding drift. The threshold obs - tol is the f64 value of exact_p.
fn exact_i128(x: &[f64]) -> u64 {
    let q = |v: f64| -> i128 { let (m, e) = { let b = v.to_bits(); let e = ((b >> 52) & 0x7ff) as i32; let m = (b & ((1u64 << 52) - 1)) | (1u64 << 52); (m as i128, e - 1075) };
        let sh = e + 100; let a = if sh >= 0 { m << sh } else { m >> (-sh) }; if v < 0.0 { -a } else { a } };
    let xi: Vec<i128> = x.iter().map(|&v| q(v)).collect(); let obs: f64 = x.iter().sum::<f64>().abs(); let thr = q(obs - 1e-12 * (1.0 + obs));
    let n = x.len(); let mut s: i128 = xi.iter().sum(); let mut sign = vec![1i128; n]; let mut hit = 0u64;
    for k in 0..1u64 << n { if k > 0 { let b = k.trailing_zeros() as usize; s -= 2 * sign[b] * xi[b]; sign[b] = -sign[b]; } if s.abs() >= thr { hit += 1 } }
    hit
}
fn mc_p(gs: &[f64], n: f64, b: usize, r: &mut Rng) -> f64 {
    let m = gs.iter().sum::<f64>() / n; let mut hit = 0usize;
    for _ in 0..b { let mut s = 0.0; let mut bits = 0u64; let mut left = 0;
        for &g in gs { if left == 0 { bits = r.next_u64(); left = 64 } s += if bits & 1 == 1 { g } else { -g }; bits >>= 1; left -= 1; }
        if (s / n).abs() >= m.abs() { hit += 1 } }
    hit as f64 / b as f64 + 1.0 / b as f64
}

fn signflip(inp: &str, out: &str) -> R<()> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(inp)?)?; let b = v["B"].as_u64().unwrap_or(4000) as i32; let seed = v["seed"].as_u64().unwrap_or(1);
    let ctx = CudaContext::new(0)?; let st = ctx.default_stream(); let (m, load_s) = module(&ctx)?; let f = m.load_function("signflip_run")?;
    let shapes = ["normal", "t3", "exp", "lognormal"]; let mut rows = vec![]; let (mut tg, mut tc) = (0.0, 0.0);
    for (si, s) in v["scenarios"].as_array().unwrap().iter().enumerate() {
        let shape = s["shape"].as_str().unwrap(); let sh = shapes.iter().position(|x| *x == shape).unwrap() as i32; let n = s["n"].as_u64().unwrap() as i32;
        let delta = s["delta"].as_f64().unwrap_or(0.0); let reps = s["reps"].as_u64().unwrap() as i32; let si32 = si as i32;
        let mut pe = st.alloc_zeros::<f64>(reps as usize)?; let mut pm = st.alloc_zeros::<f64>(reps as usize)?; sync(&st)?; let t = Instant::now();
        let mut l = st.launch_builder(&f); l.arg(&si32).arg(&seed).arg(&sh).arg(&n).arg(&delta).arg(&reps).arg(&b).arg(&mut pe).arg(&mut pm);
        unsafe { l.launch(cfg(reps as u64, 64))? }; sync(&st)?; tg += t.elapsed().as_secs_f64();
        let (ge, gm) = (st.clone_dtoh(&pe)?, st.clone_dtoh(&pm)?);
        let t = Instant::now();
        let cpu: Vec<(f64, f64)> = (0..reps as u64).into_par_iter().map(|k| { let mut r = Rng::stream(seed, si as u64, k); let x: Vec<f64> = (0..n).map(|_| draw(shape, &mut r) + delta).collect();
            let pe = exact_p(&x).0; let pm = mc_p(&x, n as f64, b as usize, &mut r); (pe, pm) }).collect();
        tc += t.elapsed().as_secs_f64();
        let eq_e = ge.iter().zip(&cpu).filter(|(g, c)| g.to_bits() == c.0.to_bits()).count(); let eq_m = gm.iter().zip(&cpu).filter(|(g, c)| g.to_bits() == c.1.to_bits()).count();
        let rej = |p: &[f64], l: f64| p.iter().filter(|&&x| x <= l).count() as f64 / reps as f64;
        let ce: Vec<f64> = cpu.iter().map(|c| c.0).collect(); let cm: Vec<f64> = cpu.iter().map(|c| c.1).collect();
        rows.push(json!({"name": s["name"], "reps": reps, "exact_bit_equal": eq_e, "mc_bit_equal": eq_m,
            "gpu": {"reject_05_exact": rej(&ge, 0.05), "reject_05_mc": rej(&gm, 0.05), "reject_01_exact": rej(&ge, 0.01), "reject_01_mc": rej(&gm, 0.01)},
            "cpu": {"reject_05_exact": rej(&ce, 0.05), "reject_05_mc": rej(&cm, 0.05), "reject_01_exact": rej(&ce, 0.01), "reject_01_mc": rej(&cm, 0.01)}}));
    }
    let res = json!({"B": b, "seed": seed, "module_load_seconds": load_s, "gpu_kernel_seconds": tg, "cpu_seconds": tc, "cpu_threads": rayon::current_num_threads(), "scenarios": rows});
    eprintln!("signflip: gpu {tg:.2}s cpu {tc:.2}s"); std::fs::write(out, serde_json::to_string(&res)?)?; Ok(())
}

fn exact(out: &str, ns: &[usize]) -> R<()> {
    let ctx = CudaContext::new(0)?; let st = ctx.default_stream(); let (m, _) = module(&ctx)?; let f = m.load_function("signflip_exact")?; let mut rows = vec![];
    for &n in ns {
        let mut r = Rng::new(7 + n as u64); let x: Vec<f64> = (0..n).map(|_| normal(&mut r) + 0.3).collect();
        let obs: f64 = x.iter().sum::<f64>().abs(); let tol = 1e-12 * (1.0 + obs); let cb: i32 = (n as i32 - 14).clamp(0, 16); let n32 = n as i32;
        let dx = st.clone_htod(&x)?; let mut hits = st.alloc_zeros::<u64>(1)?; sync(&st)?; let t = Instant::now();
        let mut l = st.launch_builder(&f); l.arg(&dx).arg(&n32).arg(&cb).arg(&obs).arg(&tol).arg(&mut hits);
        unsafe { l.launch(cfg(1u64 << (n as i32 - cb), 128))? }; sync(&st)?; let g_s = t.elapsed().as_secs_f64(); let gh = st.clone_dtoh(&hits)?[0];
        let t = Instant::now(); let (_, ch) = exact_p(&x); let c_s = t.elapsed().as_secs_f64(); let truth = exact_i128(&x);
        eprintln!("exact n={n}: gpu {gh} {g_s:.3}s, cpu(1 thread) {ch} {c_s:.3}s, exact integers {truth}");
        rows.push(json!({"n": n, "patterns": 1u64 << n, "gpu_hits": gh, "cpu_hits": ch, "integer_hits": truth, "equal": gh == ch, "gpu_equals_integer": gh == truth, "cpu_equals_integer": ch == truth, "p": gh as f64 / (1u64 << n) as f64, "gpu_seconds": g_s, "cpu_seconds_1thread": c_s}));
    }
    std::fs::write(out, serde_json::to_string(&json!({"rows": rows}))?)?; Ok(())
}

// ---------------------------------------------------------------- Gotoh
fn gotoh(dir: &str, out: &str) -> R<()> {
    let d = std::path::Path::new(dir); let meta: Value = serde_json::from_str(&std::fs::read_to_string(d.join("meta.json"))?)?;
    let (p, l) = (meta["P"].as_u64().unwrap() as usize, meta["L"].as_u64().unwrap() as usize);
    let rd = |f: &str| -> Vec<u16> { std::fs::read(d.join(f)).unwrap().chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    let (a, b) = (rd("A.u16"), rd("B.u16"));
    let inter = |x: &[u16]| { let mut y = vec![0u16; p * l]; for k in 0..p { for i in 0..l { y[i * p + k] = x[k * l + i] } } y };
    let ctx = CudaContext::new(0)?; let st = ctx.default_stream(); let (m, load_s) = module(&ctx)?; let f = m.load_function("gotoh_pairs")?;
    let t_all = Instant::now();
    let (da, db) = (st.clone_htod(&inter(&a))?, st.clone_htod(&inter(&b))?);
    let mut h = st.alloc_zeros::<i32>((l + 1) * p)?; let mut ff = st.alloc_zeros::<i32>((l + 1) * p)?; let mut o = st.alloc_zeros::<i32>(p)?;
    let (p32, l32) = (p as i32, l as i32); let mut k_all = vec![];
    for _ in 0..3 { sync(&st)?; let t = Instant::now();
        let mut lb = st.launch_builder(&f); lb.arg(&da).arg(&db).arg(&p32).arg(&l32).arg(&mut h).arg(&mut ff).arg(&mut o);
        unsafe { lb.launch(cfg(p as u64, 128))? }; sync(&st)?; k_all.push(t.elapsed().as_secs_f64()); }
    let k_s = k_all.iter().cloned().fold(f64::INFINITY, f64::min); let g = st.clone_dtoh(&o)?; let gpu_total = t_all.elapsed().as_secs_f64();
    // the warp kernel (one warp per pair, wavefront), on the row-major arrays
    let (wa, wb) = (st.clone_htod(&a)?, st.clone_htod(&b)?); let mut wo = st.alloc_zeros::<i32>(p)?; let fw = m.load_function("gotoh_warp")?; assert!(l <= 1024);
    let mut kw_all = vec![];
    for _ in 0..5 { sync(&st)?; let t = Instant::now();
        let mut lw = st.launch_builder(&fw); lw.arg(&wa).arg(&wb).arg(&p32).arg(&l32).arg(&mut wo);
        unsafe { lw.launch(cfg(p as u64 * 32, 128))? }; sync(&st)?; kw_all.push(t.elapsed().as_secs_f64()); }
    let kw_s = kw_all.iter().cloned().fold(f64::INFINITY, f64::min); let gw = st.clone_dtoh(&wo)?;
    let t = Instant::now(); let c: Vec<i32> = (0..p).into_par_iter().map(|k| kernels::gotoh(&a[k * l..(k + 1) * l], &b[k * l..(k + 1) * l])).collect(); let c_s = t.elapsed().as_secs_f64();
    let eq = g.iter().zip(&c).filter(|(x, y)| x == y).count(); let eqw = gw.iter().zip(&c).filter(|(x, y)| x == y).count(); let cells = (p * l * l) as f64;
    let res = json!({"P": p, "L": l, "cells": cells, "equal": eq, "gpu_kernel_seconds": k_s, "gpu_total_seconds": gpu_total, "module_load_seconds": load_s, "cpu_seconds": c_s, "cpu_threads": rayon::current_num_threads(),
                     "gpu_ns_per_cell": k_s * 1e9 / cells, "warp_equal": eqw, "warp_kernel_seconds": kw_s, "warp_runs_seconds": kw_all, "pairs_runs_seconds": k_all, "warp_ns_per_cell": kw_s * 1e9 / cells, "cpu_ns_per_cell": c_s * 1e9 / cells, "scores": g});
    eprintln!("warp kernel: equal {eqw}/{p}, {kw_s:.4}s ({:.4} ns/cell)", kw_s * 1e9 / cells);
    eprintln!("gotoh P={p} L={l}: equal {eq}/{p}, gpu {k_s:.3}s ({:.4} ns/cell), cpu {c_s:.3}s ({:.3} ns/cell)", k_s * 1e9 / cells, c_s * 1e9 / cells);
    std::fs::write(out, serde_json::to_string(&res)?)?; Ok(())
}

fn load(out: &str) -> R<()> {
    let ctx = CudaContext::new(0)?; let mut rows = vec![];
    for (name, ptx) in [("cubin", Ptx::from_binary(CUBIN.to_vec())), ("ptx_9.5_as_written", Ptx::from_src(PTX95)), ("ptx_9.2_lowered", Ptx::from_src(PTX92))] {
        let t = Instant::now(); let r = ctx.load_module(ptx); let s = t.elapsed().as_secs_f64();
        rows.push(json!({"module": name, "ok": r.is_ok(), "error": r.err().map(|e| format!("{e:?}")), "seconds": s}));
    }
    let times: Vec<Value> = NVCC_TIMES.lines().map(|l| { let mut p = l.split(' '); json!({"file": p.next(), "nvcc_seconds": p.next().unwrap().parse::<f64>().unwrap()}) }).collect();
    let res = json!({"load": rows, "nvcc": times, "cubin_bytes": CUBIN.len(), "ptx_bytes": PTX95.len()}); eprintln!("{res}"); std::fs::write(out, serde_json::to_string(&res)?)?; Ok(())
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "gboot" => gboot(&a[2], &a[3]), "signflip" => signflip(&a[2], &a[3]), "gotoh" => gotoh(&a[2], &a[3]), "load" => load(&a[2]),
        "exact" => exact(&a[2], &a[3..].iter().map(|x| x.parse().unwrap()).collect::<Vec<_>>()),
        _ => panic!("gboot | signflip | exact | gotoh | load"),
    }
}
