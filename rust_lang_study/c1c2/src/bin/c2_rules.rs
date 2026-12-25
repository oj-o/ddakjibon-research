//! C2: compile rules/ch_people.rules, check it against the Python answers on every real description, and report static
//! findings (dead, redundant, order-dependent alternatives) with their counts in the real data.
//!   c2_rules check FILE      only compile and print diagnostics (exit 1 on errors)
//!   c2_rules [FILE]          full run from the repository root; writes data/rl/c2_*.json

use rl_c1c2::rules::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs;

const DEFAULT: &str = "rust_lang_study/c1c2/rules/ch_people.rules";

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

fn hits(e: &(Eval, Eval), s: usize, r: usize, k: usize) -> &Vec<(usize, usize)> {
    if s == 0 { &e.0.hits[r][k] } else { &e.1.hits[r][k] }
}

fn compile(path: &str) -> (String, Program, Vec<Diag>) {
    let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let (p, errs) = parse(&src);
    (src, p, errs)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("check") {
        let path = args.get(1).map(String::as_str).unwrap_or(DEFAULT);
        let t0 = std::time::Instant::now();
        let (src, p, errs) = compile(path);
        for d in &errs {
            print!("{}", d.render(path, &src));
        }
        if !errs.is_empty() {
            println!("error: {}개의 오류로 규칙 파일을 컴파일하지 못했다", errs.len());
            std::process::exit(1);
        }
        let f = analyse(&p);
        for x in f.iter().filter(|x| x.code.starts_with('W')) {
            print!("{}", finding_diag(x).render(path, &src));
        }
        let fusion = f.iter().filter(|x| x.kind == "fusion").count();
        println!("note: 글자를 나눠 가질 수 있는 대안 쌍(N001) {fusion}개는 목록을 줄였다(data/rl/c2_static.json)");
        println!("compiled {} sets, {} rules, {} alternatives in {:.2} ms; {} warnings", p.sets.len(), p.sets.iter().map(|s| s.rules.len()).sum::<usize>(),
            p.sets.iter().flat_map(|s| &s.rules).map(|r| r.alts.len()).sum::<usize>(), t0.elapsed().as_secs_f64() * 1e3, f.iter().filter(|x| x.code.starts_with('W')).count());
        return;
    }
    let path = args.first().map(String::as_str).unwrap_or(DEFAULT);
    let (src, p, errs) = compile(path);
    if !errs.is_empty() {
        for d in &errs {
            eprint!("{}", d.render(path, &src));
        }
        std::process::exit(1);
    }
    let py: Value = serde_json::from_str(&fs::read_to_string("data/rl/c2_python.json").expect("run scripts/rl_c2_python.py first")).unwrap();
    let role = p.sets.iter().find(|s| s.name == "ROLE").unwrap();
    let kin = p.sets.iter().find(|s| s.name == "KIN_HARM").unwrap();
    let own = &p.strips[0];

    // 1. round trip: the emitted regex text equals the Python source text
    let mut rt = vec![];
    for (set, key) in [(role, "role"), (kin, "kin")] {
        for (r, pair) in set.rules.iter().zip(py[key].as_array().unwrap()) {
            let (pn, pp) = (pair[0].as_str().unwrap(), pair[1].as_str().unwrap());
            rt.push(json!({"set": set.name, "name_same": r.name == pn, "pattern_same": emit_rule(r) == pp, "name": r.name}));
        }
        if set.rules.len() != py[key].as_array().unwrap().len() {
            rt.push(json!({"set": set.name, "rule_count_differs": true}));
        }
    }
    rt.push(json!({"set": "strip", "pattern_same": emit_strip(own) == py["own"].as_str().unwrap(), "name": own.name}));
    let rt_ok = rt.iter().all(|x| x["pattern_same"].as_bool().unwrap_or(false) && x.get("name_same").and_then(Value::as_bool).unwrap_or(true));

    // 2. same answers on every description
    let rows = py["rows"].as_array().unwrap();
    let t0 = std::time::Instant::now();
    let mut agree = BTreeMap::from([("own", 0usize), ("place", 0), ("kin", 0)]);
    let mut disagree = vec![];
    let mut evals = vec![];
    for r in rows {
        let who = r["who"].as_str().unwrap();
        let o = apply_strip(who, own.ending);
        let pl = classify(&p, role, who).unwrap();
        let k = classify(&p, kin, who);
        let ok = [o == r["own"].as_str().unwrap(), pl == r["place"].as_str().unwrap(), k.as_deref() == r["kin"].as_str()];
        for (name, b) in ["own", "place", "kin"].iter().zip(ok) {
            if b {
                *agree.get_mut(name).unwrap() += 1;
            }
        }
        if !ok.iter().all(|&b| b) {
            disagree.push(json!({"who": who, "python": [r["own"], r["place"], r["kin"]], "rust": [o, pl, k]}));
        }
        evals.push((eval(&p, role, who), eval(&p, kin, who)));
    }
    let eval_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 3. static findings and what they touch in the data
    let findings = analyse(&p);
    let set_of = |name: &str| if name == "ROLE" { 0 } else { 1 };
    let mut fj = vec![];
    for x in &findings {
        let s = set_of(&x.set);
        let (r, k, r2, k2) = x.idx;
        let n = match x.kind {
            "dead" | "redundant" | "duplicate" | "vacuous_prefix" => evals.iter().filter(|e| !hits(e, s, r, k).is_empty()).count(),
            "exception_by_order" => evals.iter().filter(|e| !hits(e, s, r, k).is_empty()).count(),
            "fusion" | "conditional_overlap" => evals.iter().filter(|e| {
                let (a, b) = (hits(e, s, r, k), hits(e, s, r2, k2));
                a.iter().any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1 < e2 && s2 < e1))
            }).count(),
            "narrowed_by_strip" => {
                let set = if s == 0 { role } else { kin };
                let a = &set.rules[r].alts[k];
                // descriptions where the alternative matches the raw text but not the stripped text
                rows.iter().zip(evals.iter()).filter(|(row, e)| {
                    let who: Vec<char> = row["who"].as_str().unwrap().chars().collect();
                    !alt_spans(a, &who).is_empty() && hits(e, s, r, k).is_empty()
                }).count()
            }
            _ => 0,
        };
        let examples: Vec<&str> = rows.iter().zip(evals.iter()).filter(|(_, e)| match x.kind {
            "fusion" | "conditional_overlap" => {
                let (a, b) = (hits(e, s, r, k), hits(e, s, r2, k2));
                a.iter().any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1 < e2 && s2 < e1))
            }
            "narrowed_by_strip" | "dead_rule" => false,
            _ => !hits(e, s, r, k).is_empty(),
        }).take(3).map(|(row, _)| row["who"].as_str().unwrap()).collect();
        let mut v = serde_json::to_value(x).unwrap();
        v["descriptions_in_data"] = json!(n);
        v["examples"] = json!(examples);
        fj.push(v);
    }
    let rendered: Vec<String> = findings.iter().filter(|x| x.code.starts_with('W')).map(|x| finding_diag(x).render(path, &src)).collect();

    // 4. order dependence on the data
    let mut order = BTreeMap::new();
    for (si, set) in [role, kin].iter().enumerate() {
        for scope in ["all", "harmers"] {
            if si == 0 && scope == "harmers" {
                continue;
            }
            let idx: Vec<usize> = (0..rows.len()).filter(|&i| scope == "all" || rows[i]["side"] == "해치는 편").collect();
            let ev = |i: usize| if si == 0 { &evals[i].0 } else { &evals[i].1 };
            let nr = set.rules.len();
            let base: Vec<usize> = (0..nr).collect();
            let mut multi = 0;
            let mut pairs: BTreeMap<String, usize> = BTreeMap::new();
            let mut by_n: BTreeMap<usize, usize> = BTreeMap::new();
            for &i in &idx {
                let m = ev(i).matched();
                *by_n.entry(m.len()).or_default() += 1;
                if m.len() >= 2 {
                    multi += 1;
                    for a in 0..m.len() {
                        for b in a + 1..m.len() {
                            *pairs.entry(format!("{} > {}", set.rules[m[a]].name, set.rules[m[b]].name)).or_default() += 1;
                        }
                    }
                }
            }
            let changed = |ord: &[usize]| idx.iter().filter(|&&i| ev(i).first(ord) != ev(i).first(&base)).count();
            let rev: Vec<usize> = (0..nr).rev().collect();
            let mut adj = BTreeMap::new();
            for k in 0..nr - 1 {
                let mut o = base.clone();
                o.swap(k, k + 1);
                adj.insert(format!("{} <-> {}", set.rules[k].name, set.rules[k + 1].name), changed(&o));
            }
            let mut rng = SplitMix(10);
            let mut perm_changes = vec![];
            for _ in 0..1000 {
                let mut o = base.clone();
                for a in (1..nr).rev() {
                    let b = (rng.next() % (a as u64 + 1)) as usize;
                    o.swap(a, b);
                }
                perm_changes.push(changed(&o));
            }
            perm_changes.sort();
            let mean = perm_changes.iter().sum::<usize>() as f64 / 1000.0;
            let mut top: Vec<(String, usize)> = pairs.into_iter().collect();
            top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            order.insert(format!("{}:{}", set.name, scope), json!({
                "descriptions": idx.len(), "matched_rule_count": by_n, "order_dependent": multi, "order_dependent_share": (multi as f64 / idx.len() as f64 * 1e4).round() / 1e4,
                "changed_if_reversed": changed(&rev), "changed_by_adjacent_swap": adj,
                "random_orders_1000": {"mean_changed": mean, "min": perm_changes[0], "median": perm_changes[500], "max": perm_changes[999]},
                "pairs_matched_together": top}));
        }
    }

    // 5. preprocessing effects: own() and trailing spaces
    let no_strip = RuleSet { input: Input::Raw, ..role.clone() };
    let strip_changes = rows.iter().filter(|r| {
        let w = r["who"].as_str().unwrap();
        classify(&p, role, w) != classify(&p, &no_strip, w)
    }).count();
    let trim_changes: Vec<&str> = rows.iter().map(|r| r["who"].as_str().unwrap()).filter(|w| w.trim() != *w && (classify(&p, role, w) != classify(&p, role, w.trim()) || classify(&p, kin, w) != classify(&p, kin, w.trim()))).collect();
    let untrimmed = rows.iter().filter(|r| { let w = r["who"].as_str().unwrap(); w.trim() != w }).count();

    // 6. the earlier manual check (data/ch/rule_check.tsv): which of its 200 rows are order dependent
    let tsv = fs::read_to_string("data/ch/rule_check.tsv").unwrap();
    let mut rc = vec![];
    let mut rc_multi = 0;
    for line in tsv.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        let (who, place, kh) = (c[2], c[3], c.get(4).copied().unwrap_or(""));
        let e = eval(&p, role, who);
        let m = e.matched();
        let ours = classify(&p, role, who).unwrap();
        let ek = eval(&p, kin, who);
        let mk = ek.matched();
        if m.len() >= 2 || mk.len() >= 2 {
            rc_multi += 1;
            rc.push(json!({"model": c[0], "title": c[1], "who": who, "place": place, "kin": kh, "same_as_tsv": ours == place,
                "role_matched": m.iter().map(|&r| role.rules[r].name.clone()).collect::<Vec<_>>(), "kin_matched": mk.iter().map(|&r| kin.rules[r].name.clone()).collect::<Vec<_>>()}));
        }
    }

    let mut counts: HashMap<&str, usize> = HashMap::new();
    for x in &findings {
        *counts.entry(x.kind).or_default() += 1;
    }
    let out = json!({
        "rules_file": path, "round_trip_regex_identical": rt_ok, "round_trip": rt,
        "descriptions": rows.len(), "agreement": agree, "disagreements": disagree, "eval_ms_all_descriptions": eval_ms,
        "own_strip_changes_place": strip_changes, "untrimmed_descriptions": untrimmed, "trailing_space_changes_result": trim_changes,
        "order": order, "rule_check_tsv": {"rows": tsv.lines().count(), "order_dependent_rows": rc_multi, "rows_detail": rc},
        "finding_counts": counts,
    });
    fs::create_dir_all("data/rl").unwrap();
    fs::write("data/rl/c2_compare.json", serde_json::to_string_pretty(&out).unwrap()).unwrap();
    fs::write("data/rl/c2_static.json", serde_json::to_string_pretty(&json!({"findings": fj, "summary": summary(&findings), "diagnostics": rendered})).unwrap()).unwrap();
    println!("round trip identical: {rt_ok}; agreement {:?} of {}; disagreements {}; eval {:.1} ms", agree, rows.len(), disagree.len(), eval_ms);
    println!("findings: {:?}", summary(&findings));
    for (k, v) in &order {
        println!("{k}: order-dependent {} of {}, reversed changes {}, random mean {}", v["order_dependent"], v["descriptions"], v["changed_if_reversed"], v["random_orders_1000"]["mean_changed"]);
    }
    println!("own() changes place: {strip_changes}; untrimmed {untrimmed}, trailing space changes {}; rule_check order-dependent rows {rc_multi}", trim_changes.len());
}
