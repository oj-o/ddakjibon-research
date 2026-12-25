//! R4-d: size and power of the sign-flip tests by simulation.
//! - "run": the run-level test of data/fm/methods.json D.run_level (n run means, two-sided sign flip about 0),
//!   exact (all 2^n patterns) and Monte Carlo with B flips and p = share + 1/B.
//! - "group": nv_analyze.group_stats (book values, flips of leakage-group sums, B flips, p = share(|null| >= |m|) + 1/B).
//! Usage: signflip IN.json OUT.json
//! IN: {"B": 4000, "seed": 1, "scenarios": [{"name", "mode", "shape", "n" | "groups": [sizes], "icc", "delta", "reps"}],
//!      "check": [{"values": [..], "groups": [..], "flips": [[+-1 per group]..]}]}
use methods::Rng;
use rayon::prelude::*;
use serde_json::{json, Value};

fn normal(r: &mut Rng) -> f64 { let (u, v) = (r.unit().max(1e-300), r.unit()); (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos() }

/// Zero mean, unit variance draws of the named shape.
fn draw(shape: &str, r: &mut Rng) -> f64 {
    match shape {
        "normal" => normal(r),
        "t3" => { let z = normal(r); let c = (0..3).map(|_| { let x = normal(r); x * x }).sum::<f64>(); z / (c / 3.0).sqrt() / 3f64.sqrt() }
        "exp" => -(r.unit().max(1e-300)).ln() - 1.0,
        "lognormal" => { let m = 0.5f64.exp(); let sd = ((1f64.exp() - 1.0) * 1f64.exp()).sqrt(); ((normal(r)).exp() - m) / sd }
        _ => panic!("shape"),
    }
}

/// Exact two-sided sign-flip p for the mean of x (all 2^n patterns, Gray code).
fn exact_p(x: &[f64]) -> f64 {
    let n = x.len(); let obs: f64 = x.iter().sum::<f64>().abs(); let tol = 1e-12 * (1.0 + obs);
    let mut s: f64 = x.iter().sum(); let mut sign = vec![1.0f64; n]; let mut hit = 0u64;
    let total = 1u64 << n;
    for k in 0..total {
        if k > 0 { let b = k.trailing_zeros() as usize; s -= 2.0 * sign[b] * x[b]; sign[b] = -sign[b]; }
        if s.abs() >= obs - tol { hit += 1 }
    }
    hit as f64 / total as f64
}

/// Monte Carlo group sign flip as nv_analyze.group_stats: gs = group sums, total books n.
fn mc_p(gs: &[f64], n: f64, b: usize, r: &mut Rng) -> f64 {
    let m = gs.iter().sum::<f64>() / n; let mut hit = 0usize;
    for _ in 0..b {
        let mut s = 0.0; let mut bits = 0u64; let mut left = 0;
        for &g in gs { if left == 0 { bits = r.next_u64(); left = 64 } s += if bits & 1 == 1 { g } else { -g }; bits >>= 1; left -= 1; }
        if (s / n).abs() >= m.abs() { hit += 1 }
    }
    hit as f64 / b as f64 + 1.0 / b as f64
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let inp: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let b = inp["B"].as_u64().unwrap_or(4000) as usize; let seed = inp["seed"].as_u64().unwrap_or(1);
    let mut out = json!({});
    // check mode: given values, groups and flips, the p of nv_analyze.group_stats
    if let Some(ch) = inp["check"].as_array() {
        out["check"] = json!(ch.iter().map(|c| {
            let v: Vec<f64> = c["values"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let g: Vec<u64> = c["groups"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
            let mut u: Vec<u64> = g.clone(); u.sort(); u.dedup();
            let gs: Vec<f64> = u.iter().map(|x| v.iter().zip(&g).filter(|(_, y)| *y == x).map(|(q, _)| q).sum()).collect();
            let fl: Vec<Vec<f64>> = c["flips"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
            let n = v.len() as f64; let m = v.iter().sum::<f64>() / n;
            let hit = fl.iter().filter(|f| (f.iter().zip(&gs).map(|(s, q)| s * q).sum::<f64>() / n).abs() >= m.abs()).count();
            let p = hit as f64 / fl.len() as f64 + 1.0 / fl.len() as f64;
            json!({"p": p, "exact_p": if gs.len() <= 24 { json!(exact_p(&gs)) } else { Value::Null }})
        }).collect::<Vec<_>>());
    }
    let t0 = std::time::Instant::now();
    let sc = inp["scenarios"].as_array().cloned().unwrap_or_default();
    let res: Vec<Value> = sc.iter().enumerate().map(|(si, s)| {
        let mode = s["mode"].as_str().unwrap(); let shape = s["shape"].as_str().unwrap().to_string();
        let delta = s["delta"].as_f64().unwrap_or(0.0); let reps = s["reps"].as_u64().unwrap_or(10000);
        let icc = s["icc"].as_f64().unwrap_or(0.0);
        let ps: Vec<(f64, f64)> = (0..reps).into_par_iter().map(|k| {
            let mut r = Rng::stream(seed, si as u64, k);
            if mode == "run" {
                let n = s["n"].as_u64().unwrap() as usize;
                let x: Vec<f64> = (0..n).map(|_| draw(&shape, &mut r) + delta).collect();
                let pe = exact_p(&x);
                let tot: Vec<f64> = x.clone();
                let pm = mc_p(&tot, n as f64, b, &mut r);
                (pe, pm)
            } else {
                let sizes: Vec<u64> = s["groups"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                let n: u64 = sizes.iter().sum();
                let gs: Vec<f64> = sizes.iter().map(|&z| { let u = icc.sqrt() * draw(&shape, &mut r); (0..z).map(|_| u + (1.0 - icc).sqrt() * draw(&shape, &mut r) + delta).sum() }).collect();
                (f64::NAN, mc_p(&gs, n as f64, b, &mut r))
            }
        }).collect();
        let rej = |v: &dyn Fn(&(f64, f64)) -> f64, lvl: f64| ps.iter().filter(|p| v(p) <= lvl).count() as f64 / reps as f64;
        let mut o = s.clone();
        o["reject_05_mc"] = json!(rej(&|p| p.1, 0.05)); o["reject_01_mc"] = json!(rej(&|p| p.1, 0.01));
        if mode == "run" { o["reject_05_exact"] = json!(rej(&|p| p.0, 0.05)); o["reject_01_exact"] = json!(rej(&|p| p.0, 0.01)); }
        o["mc_se_05"] = json!((0.05f64 * 0.95 / reps as f64).sqrt());
        o
    }).collect();
    out["scenarios"] = json!(res); out["seconds"] = json!(t0.elapsed().as_secs_f64()); out["B"] = json!(b);
    std::fs::write(&a[2], serde_json::to_string(&out).unwrap()).unwrap();
}
