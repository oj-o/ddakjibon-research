//! C3 실행: c3 <data/rl/c3_input.json> <out.json> <generated.rs> [rustc]
//! 1) 짝을 관계로 분류 2) 규칙 검사(직접 짠 검사기) 3) 같은 사건을 Rust 코드로 내어 rustc 빌림 검사기에 맡김 4) 둘을 견줌 5) 문턱 민감도.
use rl_c3c4::ownership::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use std::time::Instant;

fn counts(rels: &[Relation]) -> BTreeMap<String, usize> {
    let mut c = BTreeMap::new();
    for r in rels { *c.entry(r.op.label().to_string()).or_insert(0) += 1; }
    c
}

fn rules(v: &[Violation]) -> BTreeMap<String, usize> {
    let mut c = BTreeMap::new();
    for x in v { *c.entry(format!("{:?} {}", x.rule, x.code)).or_insert(0) += 1; }
    c
}

type Flags = BTreeMap<usize, BTreeSet<String>>;

/// 사건을 Rust 코드로 내어 rustc의 빌림 검사기에 맡기고, 걸린 사건을 직접 짠 검사기와 맞춘다.
fn borrowck(rels: &[Relation], viol: &[Violation], p: &Params, rustc: &str, path: &str) -> (Flags, Flags, Vec<String>, f64, usize) {
    let prog = rust_program(rels, p);
    std::fs::write(path, &prog).expect("write generated");
    let mut at_line: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, l) in prog.lines().enumerate() {
        if let Some(i) = l.find("// @rel ") { at_line.insert(k + 1, l[i + 8..].trim().parse().unwrap()); }
    }
    let tmp = std::env::temp_dir().join("rl_c3_borrowck.rmeta");
    let t1 = Instant::now();
    let o = Command::new(rustc).args(["--edition", "2024", "--crate-type", "lib", "--emit", "metadata", "--error-format", "json", "-o"]).arg(&tmp).arg(path).output().expect("rustc");
    let secs = t1.elapsed().as_secs_f64();
    let mut by_rustc: Flags = BTreeMap::new();
    let mut other = Vec::new();
    for l in String::from_utf8_lossy(&o.stderr).lines() {
        let Ok(d) = serde_json::from_str::<Value>(l) else { continue };
        if d["level"] != "error" { continue; }
        let code = d["code"]["code"].as_str().unwrap_or("").to_string();
        let prim = d["spans"].as_array().and_then(|s| s.iter().find(|x| x["is_primary"] == true)).and_then(|x| x["line_start"].as_u64());
        match prim.and_then(|ln| at_line.get(&(ln as usize))) {
            Some(&rel) => { by_rustc.entry(rel).or_default().insert(code); }
            None => other.push(d["message"].as_str().unwrap_or("").to_string()),
        }
    }
    let mut by_mine: Flags = BTreeMap::new();
    for v in viol { by_mine.entry(v.at).or_default().insert(v.code.to_string()); }
    (by_mine, by_rustc, other, secs, prog.lines().count())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let input: Input = serde_json::from_str(&std::fs::read_to_string(&a[1]).expect("input")).expect("json");
    let rustc = a.get(4).cloned().unwrap_or_else(|| "rustc".into());
    let t0 = Instant::now();
    // 미리 정한 값은 PRESET. 민감도의 한 점을 자세히 보려면 RL_C3_TAU로 tau만 바꾼다(사후 분석).
    let p = match std::env::var("RL_C3_TAU") { Ok(v) => Params { tau: v.parse().expect("tau"), ..PRESET }, Err(_) => PRESET };
    let m = Model::new(&input, &p);
    let rels = classify(&m, &input, &p);
    let viol = check(&rels, &p);
    let anom = anomalies(&m, &rels, &input);
    let t_classify = t0.elapsed().as_secs_f64();

    // rustc에 같은 사건을 넘긴다
    let (by_mine, by_rustc, other, t_rustc, lines) = borrowck(&rels, &viol, &p, &rustc, &a[3]);
    let same_events = by_mine.keys().collect::<Vec<_>>() == by_rustc.keys().collect::<Vec<_>>();
    let same_codes = by_mine == by_rustc;
    let only_mine: Vec<_> = by_mine.keys().filter(|k| !by_rustc.contains_key(k)).collect();
    let only_rustc: Vec<_> = by_rustc.keys().filter(|k| !by_mine.contains_key(k)).collect();

    // 문턱 민감도: 미리 정한 값 둘레
    let mut grid = Vec::new();
    for tau in [0.7, 0.75, 0.8, 0.85, 0.9, 0.95] { for whole in [0.5, 0.6, 0.7] { for window in [1, 2, 3] {
        let q = Params { whole, trace: 0.05, tau, window };
        let mm = Model::new(&input, &q);
        let rr = classify(&mm, &input, &q);
        let vv = check(&rr, &q);
        let gpath = std::env::temp_dir().join("rl_c3_grid.rs");
        let (bm, br, _, _, _) = borrowck(&rr, &vv, &q, &rustc, gpath.to_str().unwrap());
        grid.push(json!({"tau": tau, "whole": whole, "window": window, "ops": counts(&rr), "rules": rules(&vv), "rustc_events": br.len(), "rustc_same_codes": bm == br,
            "differ": bm.keys().chain(br.keys()).collect::<BTreeSet<_>>().into_iter().filter(|k| bm.get(k) != br.get(k)).map(|k| json!({"rel": k, "mine": bm.get(k), "rustc": br.get(k)})).collect::<Vec<_>>()}));
    }}}

    let mut by_same = BTreeMap::new();
    for r in &rels { *by_same.entry(format!("{} / {}", r.op.label(), match r.same_owner { Some(true) => "같은 발행처", Some(false) => "다른 발행처", None => "발행처 미상" })).or_insert(0) += 1; }
    let mut basis = BTreeMap::new();
    for r in rels.iter().filter(|r| r.op != Op::Nothing) { *basis.entry(format!("{:?}", r.basis)).or_insert(0) += 1; }
    let out = json!({
        "params": p,
        "relations": rels,
        "ops": counts(&rels),
        "ops_by_owner": by_same,
        "direction_basis": basis,
        "violations": viol,
        "rules": rules(&viol),
        "anomalies": anom,
        "rustc": {"events_flagged_mine": by_mine.len(), "events_flagged_rustc": by_rustc.len(), "same_events": same_events, "same_codes": same_codes,
                   "only_mine": only_mine, "only_rustc": only_rustc, "unmapped_errors": other, "seconds": t_rustc, "lines": lines,
                   "rustc_by_event": by_rustc.iter().map(|(k, v)| (k.to_string(), v.iter().cloned().collect::<Vec<_>>())).collect::<BTreeMap<_, _>>()},
        "sensitivity": grid,
        "seconds_classify": t_classify,
    });
    std::fs::write(&a[2], serde_json::to_string_pretty(&out).unwrap()).expect("write out");
    println!("ops {:?}\nrules {:?}\nrustc same events {same_events}, same codes {same_codes}, mine {} rustc {} unmapped {}", counts(&rels), rules(&viol), by_mine.len(), by_rustc.len(), other.len());
}
