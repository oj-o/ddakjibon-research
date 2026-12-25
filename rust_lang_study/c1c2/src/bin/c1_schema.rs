//! C1: read every record of data/dh/people.jsonl through the strict types of schema.rs, count passes and failures by model and
//! kind, and draw 50 failures (fixed seed) for reading. Writes data/rl/c1_parse.json and data/rl/c1_sample.json.
//! Run from the repository root: rust_lang_study/c1c2/target/release/c1_schema

use rl_c1c2::schema::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs;

struct SplitMix(u64);
impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A person whose record failed level 1: keep name, sex and side where they parse (trimmed text where only spacing failed).
fn salvage_person(v: &Value) -> Option<Person> {
    let txt = |k: &str| v[k].as_str().map(|s| s.trim().to_string());
    Some(Person {
        name: Name::try_from(txt("name")?).ok()?,
        who: Who::try_from(txt("who").unwrap_or_default()).unwrap_or(Who("(형식 실패)".into())),
        sex: serde_json::from_value(v["sex"].clone()).unwrap_or(Sex::Unknown),
        side: serde_json::from_value(v["side"].clone()).unwrap_or(Side::Neither),
    })
}

fn salvage_tie(v: &Value) -> Option<Tie> {
    let txt = |k: &str| v[k].as_str().map(|s| s.trim().to_string());
    Some(Tie {
        a: Name::try_from(txt("a")?).ok()?,
        b: Name::try_from(txt("b")?).ok()?,
        quote: Quote::try_from(txt("quote").unwrap_or_default()).unwrap_or(Quote("(형식 실패)".into())),
        what: What::try_from(txt("what").unwrap_or_default()).unwrap_or(What("(형식 실패)".into())),
        tie: serde_json::from_value(v["tie"].clone()).ok()?,
    })
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Parse => "parse",
        Kind::DuplicateName => "duplicate_name",
        Kind::TargetMissing => "target_missing",
        Kind::SelfTie => "self_tie",
        Kind::NoCentre => "no_centre",
        Kind::TooManyCentres => "too_many_centres",
        Kind::SexConflict => "sex_conflict",
        Kind::DuplicateTie => "duplicate_tie",
        Kind::QuoteNotFound => "quote_not_found",
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("diag") {
        // print the strict parse result of every line of a file (for the diagnostics table)
        for line in fs::read_to_string(&args[1]).unwrap().lines() {
            match serde_json::from_str::<Record>(line) {
                Ok(r) => {
                    let l = link(&r.output, &[]);
                    if l.violations.is_empty() {
                        println!("ok");
                    } else {
                        println!("link: {}", l.violations.iter().map(|v| format!("{}: {}", kind_name(v.kind), v.detail)).collect::<Vec<_>>().join("; "));
                    }
                }
                Err(e) => println!("parse error: {e}"),
            }
        }
        return;
    }
    if args.first().map(String::as_str) == Some("diag-output") {
        // study ⑪ C-a: the same strict check on bare {people, ties} objects (one per line), e.g. a small model's readings
        for line in fs::read_to_string(&args[1]).unwrap().lines() {
            match serde_json::from_str::<Output>(line) {
                Ok(o) => {
                    let l = link(&o, &[]);
                    if l.violations.is_empty() {
                        println!("ok");
                    } else {
                        println!("link: {}", l.violations.iter().map(|v| format!("{}: {}", kind_name(v.kind), v.detail)).collect::<Vec<_>>().join("; "));
                    }
                }
                Err(e) => println!("parse error: {e}"),
            }
        }
        return;
    }
    let src = fs::read_to_string("data/dh/people.jsonl").expect("run from the repository root");
    let quotes: HashMap<String, Vec<bool>> = serde_json::from_str(&fs::read_to_string("data/rl/c1_quotes.json").expect("run scripts/rl_c1_quotes.py first")).unwrap();
    let mut per_model: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut books_with: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut instances: Vec<Value> = vec![];
    let mut first_errors: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut soft: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut python_blind: BTreeMap<String, usize> = BTreeMap::new();
    for line in src.lines() {
        let raw: Value = serde_json::from_str(line).unwrap();
        let model = raw["model"].as_str().unwrap_or("?").to_string();
        let doc = raw["doc"].as_str().unwrap_or("?").to_string();
        let qf = quotes.get(&format!("{model}|{doc}")).cloned().unwrap_or_default();
        let c = per_model.entry(model.clone()).or_default();
        *c.entry("records".into()).or_default() += 1;
        // level 1: the whole record, strictly
        let mut viol: Vec<Violation> = vec![];
        // positions in the original lists (items that fail to parse are left out of `output`)
        let (mut pidx, mut tidx): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        let output: Output = match serde_json::from_str::<Record>(line) {
            Ok(r) => {
                *c.entry("parse_pass".into()).or_default() += 1;
                pidx = (0..r.output.people.0.len()).collect();
                tidx = (0..r.output.ties.0.len()).collect();
                r.output
            }
            Err(e) => {
                let msg = e.to_string();
                first_errors.entry(parse_kind(&msg)).or_default().push(format!("{model} {doc}: {msg}"));
                // item by item, so that one bad field does not hide the rest
                let mut people = vec![];
                for (i, p) in raw["output"]["people"].as_array().cloned().unwrap_or_default().into_iter().enumerate() {
                    match serde_json::from_value::<Person>(p.clone()) {
                        Ok(p) => {
                            people.push(p);
                            pidx.push(i)
                        }
                        Err(e) => {
                            viol.push(Violation { kind: Kind::Parse, item: Item::Person(i), detail: e.to_string() });
                            // keep the fields that do parse, so that later levels are not blamed for this one
                            if let Some(f) = salvage_person(&p) {
                                people.push(f);
                                pidx.push(i)
                            }
                        }
                    }
                }
                let mut ties = vec![];
                for (i, t) in raw["output"]["ties"].as_array().cloned().unwrap_or_default().into_iter().enumerate() {
                    match serde_json::from_value::<Tie>(t.clone()) {
                        Ok(t) => {
                            ties.push(t);
                            tidx.push(i)
                        }
                        Err(e) => {
                            viol.push(Violation { kind: Kind::Parse, item: Item::Tie(i), detail: e.to_string() });
                            if let Some(f) = salvage_tie(&t) {
                                ties.push(f);
                                tidx.push(i)
                            }
                        }
                    }
                }
                if viol.is_empty() {
                    viol.push(Violation { kind: Kind::Parse, item: Item::Book, detail: msg });
                }
                Output { people: People(people), ties: Ties(ties) }
            }
        };
        let qf: Vec<bool> = tidx.iter().map(|&i| qf.get(i).copied().unwrap_or(true)).collect();
        let l = link(&output, &qf);
        viol.extend(l.violations.into_iter().map(|mut v| {
            v.item = match v.item {
                Item::Person(i) => Item::Person(pidx[i]),
                Item::Tie(i) => Item::Tie(tidx[i]),
                Item::Book => Item::Book,
            };
            v
        }));
        if viol.iter().all(|v| v.kind.level() > 2) {
            *c.entry("link_pass".into()).or_default() += 1;
        }
        if viol.is_empty() {
            *c.entry("full_pass".into()).or_default() += 1;
        }
        if viol.iter().all(|v| v.kind == Kind::Parse && v.detail.contains("_untrimmed")) {
            *c.entry("full_pass_if_spacing_normalised".into()).or_default() += 1;
        }
        if viol.iter().all(|v| matches!(v.kind, Kind::Parse | Kind::QuoteNotFound | Kind::TooManyCentres | Kind::NoCentre)) {
            *c.entry("pass_on_structure_only(no link/tie errors)".into()).or_default() += 1;
        }
        *c.entry("people".into()).or_default() += output.people.0.len();
        *c.entry("ties".into()).or_default() += output.ties.0.len();
        *c.entry("ties_linked".into()).or_default() += l.ties.len();
        let mut kinds_here: Vec<&str> = viol.iter().map(|v| kind_name(v.kind)).collect();
        kinds_here.sort();
        kinds_here.dedup();
        for k in kinds_here {
            *books_with.entry(model.clone()).or_default().entry(k.into()).or_default() += 1;
        }
        // soft instructions of the prompt (not part of pass/fail)
        let s = soft.entry(model.clone()).or_default();
        for t in &output.ties.0 {
            let n = t.quote.0.chars().count();
            if !(15..=40).contains(&n) {
                *s.entry("quote_not_15_40_chars".into()).or_default() += 1;
            }
            if !t.what.0.contains(&t.a.0) && !t.what.0.contains(&t.b.0) {
                *s.entry("what_names_neither".into()).or_default() += 1;
            }
            if t.tie == TieKind::Other {
                *s.entry("tie_other".into()).or_default() += 1;
            }
        }
        for p in &output.people.0 {
            if p.sex == Sex::Unknown {
                *s.entry("sex_unknown".into()).or_default() += 1;
            }
        }
        // what the existing Python code does with these
        let names: Vec<&str> = output.people.0.iter().map(|p| p.name.0.as_str()).collect();
        for v in &viol {
            let k = match v.kind {
                Kind::TargetMissing | Kind::SelfTie => "ties_dropped_silently_by_dh_people_analyze_but_counted_by_ch_people",
                Kind::QuoteNotFound => "quote_ties_dropped_silently_by_dh_people_analyze_but_counted_by_ch_people",
                Kind::DuplicateName => "people_merged_silently_by_dh_people_analyze_dict",
                _ => "never_checked_by_python",
            };
            *python_blind.entry(k.into()).or_default() += 1;
        }
        for (vi, v) in viol.iter().enumerate() {
            let ctx = match v.item {
                Item::Tie(i) => raw["output"]["ties"][i].clone(),
                Item::Person(i) => raw["output"]["people"][i].clone(),
                Item::Book => json!(null),
            };
            instances.push(json!({"model": model, "doc": doc, "kind": kind_name(v.kind), "item": v.item, "detail": v.detail, "context": ctx, "names": names, "n_in_record": vi,
                "people": output.people.0.iter().map(|p| json!([p.name.0, p.sex, p.side, p.who.0])).collect::<Vec<_>>()}));
            *c.entry(format!("kind:{}", kind_name(v.kind))).or_default() += 1;
        }
    }
    // fixed-seed sample of 50 failure instances
    let mut rng = SplitMix(10);
    let mut idx: Vec<usize> = (0..instances.len()).collect();
    for i in (1..idx.len()).rev() {
        let j = rng.below(i + 1);
        idx.swap(i, j);
    }
    let mut pick: Vec<usize> = idx.into_iter().take(50).collect();
    pick.sort();
    let sample: Vec<Value> = pick.iter().enumerate().map(|(n, &i)| {
        let mut v = instances[i].clone();
        v["sample_no"] = json!(n + 1);
        v
    }).collect();
    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    for v in &sample {
        *by_kind.entry(v["kind"].as_str().unwrap().into()).or_default() += 1;
    }
    for v in first_errors.values_mut() {
        v.truncate(5);
    }
    let out = json!({
        "levels": {"1": "parse: serde, deny_unknown_fields, enums, required fields, lengths (name 1-16, who 1-40, quote 1-90, what 1-40, people 1-12, ties <=18), no empty or untrimmed strings",
                   "2": "link: names unique in the book; a and b of every tie are people of the same book; a != b",
                   "3": "invariants: 1-2 central characters; 부부/첩과 남편/정혼·연인 of opposite sex when both known; no duplicate tie; quote found in the text (dh_people_analyze.found)"},
        "per_model": per_model, "books_with_kind": books_with, "soft_instructions": soft, "python_handling": python_blind,
        "first_parse_errors": first_errors, "failure_instances": instances.len(), "sample_seed": 10, "sample_by_kind": by_kind,
    });
    fs::create_dir_all("data/rl").unwrap();
    fs::write("data/rl/c1_parse.json", serde_json::to_string_pretty(&out).unwrap()).unwrap();
    fs::write("data/rl/c1_sample.json", serde_json::to_string_pretty(&sample).unwrap()).unwrap();
    println!("{}", serde_json::to_string_pretty(&json!({"per_model": out["per_model"], "books_with_kind": out["books_with_kind"], "soft": out["soft_instructions"], "python": out["python_handling"], "sample_by_kind": out["sample_by_kind"]})).unwrap());
}
