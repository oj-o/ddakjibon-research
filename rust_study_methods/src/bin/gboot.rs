//! R4-b: group bootstrap differences (ch_people.gdiff) with large B, and Holm per family.
//! Usage: gboot IN.json OUT.json
//! IN: {"B": int, "seed": int, "chunk": int, "keep": bool,
//!      "tests": [{"id": str, "family": str, "sa": [..], "na": [..], "sb": [..], "nb": [..],
//!                 "ia": [[..]..], "ib": [[..]..]  (optional: precomputed resample indices, then B = len(ia))}]}
//! OUT: per test diff, ci (2.5, 97.5), tail counts, p as in Python (2 min(tail) / B + 1 / B), its Monte-Carlo se, p_holm.
use methods::*;
use rayon::prelude::*;
use serde_json::{json, Value};

fn side(t: &Value, s: &str, n: &str) -> Side {
    let f = |k: &str| t[k].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect::<Vec<f64>>();
    Side { s: f(s), n: f(n) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let inp: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    if let Some(p) = inp["holm"].as_array() {
        // check mode: Holm of the given p values
        let p: Vec<f64> = p.iter().map(|x| x.as_f64().unwrap()).collect();
        std::fs::write(&a[2], serde_json::to_string(&json!({"p_holm": holm(&p)})).unwrap()).unwrap();
        return;
    }
    let b_all = inp["B"].as_u64().unwrap_or(2000); let seed = inp["seed"].as_u64().unwrap_or(1);
    let chunk = inp["chunk"].as_u64().unwrap_or(10_000).max(1); let keep = inp["keep"].as_bool().unwrap_or(true);
    let tests = inp["tests"].as_array().unwrap();
    let t0 = std::time::Instant::now();
    let res: Vec<Value> = tests.par_iter().enumerate().map(|(ti, t)| {
        let (sa, sb) = (side(t, "sa", "na"), side(t, "sb", "nb"));
        let d: Vec<f64>; let (le, ge): (u64, u64); let bn: u64;
        if let (Some(ia), Some(ib)) = (t["ia"].as_array(), t["ib"].as_array()) {
            // precomputed indices (Python and Rust must then agree to rounding)
            let idx = |v: &Value| v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect::<Vec<usize>>();
            d = ia.iter().zip(ib).map(|(i, j)| { let (i, j) = (idx(i), idx(j)); sb.ratio(j.into_iter()) - sa.ratio(i.into_iter()) }).collect();
            bn = d.len() as u64;
            le = d.iter().filter(|&&x| x <= 0.0).count() as u64; ge = d.iter().filter(|&&x| x >= 0.0).count() as u64;
        } else {
            bn = b_all;
            let nch = b_all.div_ceil(chunk);
            let parts: Vec<(Vec<f64>, u64, u64)> = (0..nch).into_par_iter().map(|c| {
                let mut rng = Rng::stream(seed, ti as u64, c); let reps = chunk.min(b_all - c * chunk);
                let (mut v, mut le, mut ge) = (Vec::new(), 0u64, 0u64);
                for _ in 0..reps { let x = gdiff_rep(&sa, &sb, &mut rng); if x <= 0.0 { le += 1 } if x >= 0.0 { ge += 1 } if keep { v.push(x) } }
                (v, le, ge)
            }).collect();
            le = parts.iter().map(|p| p.1).sum(); ge = parts.iter().map(|p| p.2).sum();
            d = if keep { parts.into_iter().flat_map(|p| p.0).collect() } else { Vec::new() };
        }
        let q = le.min(ge) as f64 / bn as f64;
        let p = (2.0 * q + 1.0 / bn as f64).min(1.0);
        let ci = if d.is_empty() { Value::Null } else { let mut d = d; json!(percentile(&mut d, &[2.5, 97.5])) };
        json!({"id": t["id"], "family": t["family"], "diff": sb.mean() - sa.mean(), "ci": ci, "B": bn, "le0": le, "ge0": ge,
               "p": p, "p_se": 2.0 * (q * (1.0 - q) / bn as f64).sqrt()})
    }).collect();
    // Holm within each family, in input order
    let mut res = res;
    let fams: Vec<String> = { let mut f: Vec<String> = res.iter().map(|r| r["family"].as_str().unwrap_or("").to_string()).collect(); f.dedup(); let mut s = Vec::new(); for x in f { if !s.contains(&x) { s.push(x) } } s };
    for f in &fams {
        let ix: Vec<usize> = (0..res.len()).filter(|&i| res[i]["family"].as_str().unwrap_or("") == f).collect();
        let ph = holm(&ix.iter().map(|&i| res[i]["p"].as_f64().unwrap()).collect::<Vec<_>>());
        for (k, &i) in ix.iter().enumerate() { res[i]["p_holm"] = json!(ph[k]); res[i]["family_size"] = json!(ix.len()); }
    }
    let secs = t0.elapsed().as_secs_f64();
    std::fs::write(&a[2], serde_json::to_string(&json!({"seconds": secs, "threads": rayon::current_num_threads(), "B": b_all, "seed": seed, "results": res})).unwrap()).unwrap();
    eprintln!("{} tests, B={}, {:.2}s, {} threads", res.len(), b_all, secs, rayon::current_num_threads());
}
