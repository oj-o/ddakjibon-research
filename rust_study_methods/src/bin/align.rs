//! R4-a: affine-gap alignment of collation blocks. Usage: align IN.json OUT.json
//! IN: {"mat":2,"mis":-1,"open":3,"ext":1,"w":64,"k":8,"full":false,"jobs":[{"a":[codes],"b":[codes]}]}
//! OUT: {"jobs":[{"i":[..],"j":[..],"score":s,"anchors":n,"full":s_full?}], "seconds": t}; i/j = -1 for a gap.
use methods::*;
use rayon::prelude::*;
use serde_json::{json, Value};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let inp: Value = serde_json::from_str(&std::fs::read_to_string(&a[1]).unwrap()).unwrap();
    let g = |k: &str, d: i64| inp[k].as_i64().unwrap_or(d);
    let sc = Scores { mat: g("mat", 2) as i32, mis: g("mis", -1) as i32, open: g("open", 3) as i32, ext: g("ext", 1) as i32 };
    let (w, k, full) = (g("w", 64) as usize, g("k", 8) as usize, inp["full"].as_bool().unwrap_or(false));
    let t0 = std::time::Instant::now();
    let jobs: Vec<Value> = inp["jobs"].as_array().unwrap().par_iter().map(|j| {
        let v = |x: &Value| x.as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as u32).collect::<Vec<u32>>();
        let (x, y) = (v(&j["a"]), v(&j["b"]));
        let anc = anchors(&x, &y, k);
        let (cols, score) = gotoh_band(&x, &y, sc, w, &anc);
        let ii: Vec<i64> = cols.iter().map(|c| c.0.map_or(-1, |q| q as i64)).collect();
        let jj: Vec<i64> = cols.iter().map(|c| c.1.map_or(-1, |q| q as i64)).collect();
        let mut o = json!({"i": ii, "j": jj, "score": score, "anchors": anc.len()});
        if full { o["full"] = json!(gotoh_full(&x, &y, sc)); }
        o
    }).collect();
    std::fs::write(&a[2], serde_json::to_string(&json!({"jobs": jobs, "seconds": t0.elapsed().as_secs_f64()})).unwrap()).unwrap();
}
