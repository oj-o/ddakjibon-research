//! 실행. 두 엔진을 둔다.
//! walk: 형이 붙은 나무를 책마다, 자리마다 그대로 따라 걷는다(나무 걷기 인터프리터).
//! compiled: 실행 전에 한 번 '컴파일'한다. 조건은 클로저로, 낱말·자모 패턴은 정규식 자동기계(regex 상자)로, near는 정렬된 자리의 이분 탐색으로.
use super::check::{keep, str_of, CmpOp, Field, Filter, JSet, Key, Pat, Query};
use super::corpus::{layer, Book};
use crate::hangul::decompose;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit { pub start: usize, pub end: usize }

// ---------- 나무 걷기 ----------

fn walk_pat(p: &Pat, text: &[char], jamo: &mut Option<(Vec<char>, Vec<u32>)>, src: &str) -> Vec<Hit> {
    match p {
        Pat::Lits(v) => {
            let lits: Vec<Vec<char>> = v.iter().map(|s| s.chars().collect()).collect();
            let mut out = Vec::new(); let mut i = 0;
            while i < text.len() {
                match lits.iter().find(|l| text[i..].starts_with(l)) {
                    Some(l) => { out.push(Hit { start: i, end: i + l.len() }); i += l.len(); }
                    None => i += 1,
                }
            }
            out
        }
        Pat::Jamo(sets) => {
            let (j, from) = jamo.get_or_insert_with(|| { let (s, f) = decompose(src); (s.chars().collect(), f) });
            let ok = |c: char, s: &JSet| match s { JSet::Any => c != '\n', JSet::Set(v) => v.contains(&c) };
            let mut out = Vec::new(); let mut i = 0;
            while i + sets.len() <= j.len() {
                if sets.iter().enumerate().all(|(k, s)| ok(j[i + k], s)) { out.push(Hit { start: from[i] as usize, end: from[i + sets.len() - 1] as usize + 1 }); i += sets.len(); } else { i += 1; }
            }
            out
        }
        Pat::Near(a, b, n) => {
            let (aa, bb) = (walk_pat(a, text, jamo, src), walk_pat(b, text, jamo, src));
            let n = *n as i64;
            aa.into_iter().filter(|x| bb.iter().any(|y| (y.start as i64) < x.end as i64 + n && y.end as i64 + n > x.start as i64)).collect()
        }
    }
}

pub fn walk_book(q: &Query, b: &Book) -> Option<(Vec<Hit>, usize)> {
    if !keep(&q.filter, b) { return None; }
    let src = layer(b, &q.layer);
    let text: Vec<char> = src.chars().collect();
    let mut jamo = None;
    Some((walk_pat(&q.pat, &text, &mut jamo, src), text.len()))
}

// ---------- 컴파일 ----------

pub enum CPat { Re(Regex), Jamo(Regex), Near(Box<CPat>, Box<CPat>, usize) }
pub type CFilter = Box<dyn Fn(&Book) -> bool + Sync>;

pub struct Compiled { pub filter: CFilter, pub pat: CPat, pub jamo: bool }

fn getter(f: Field) -> fn(&Book) -> &str {
    match f { Field::Id => |b| &b.id, Field::Title => |b| &b.title, Field::Publisher => |b| &b.publisher, Field::Series => |b| &b.series, Field::Type => |b| &b.typ, Field::Kin => |b| &b.kin, Field::Year => unreachable!() }
}

fn cfilter(f: &Filter) -> CFilter {
    match f.clone() {
        Filter::True => Box::new(|_| true),
        Filter::Int(_, c, n) => match c { CmpOp::Eq => Box::new(move |b| b.year == n), CmpOp::Ne => Box::new(move |b| b.year != n), CmpOp::Lt => Box::new(move |b| b.year < n), CmpOp::Le => Box::new(move |b| b.year <= n), CmpOp::Gt => Box::new(move |b| b.year > n), CmpOp::Ge => Box::new(move |b| b.year >= n) },
        Filter::IntIn(_, v) => Box::new(move |b| v.contains(&b.year)),
        Filter::Str(fl, eq, s) => { let g = getter(fl); Box::new(move |b| (g(b) == s) == eq) }
        Filter::Has(fl, s) => { let g = getter(fl); Box::new(move |b| g(b).contains(s.as_str())) }
        Filter::StrIn(fl, v) => { let g = getter(fl); Box::new(move |b| v.iter().any(|s| s == g(b))) }
        Filter::And(x, y) => { let (x, y) = (cfilter(&x), cfilter(&y)); Box::new(move |b| x(b) && y(b)) }
        Filter::Or(x, y) => { let (x, y) = (cfilter(&x), cfilter(&y)); Box::new(move |b| x(b) || y(b)) }
        Filter::Not(x) => { let x = cfilter(&x); Box::new(move |b| !x(b)) }
    }
}

fn cpat(p: &Pat) -> CPat {
    match p {
        Pat::Lits(v) => CPat::Re(Regex::new(&v.iter().map(|s| regex::escape(s)).collect::<Vec<_>>().join("|")).unwrap()),
        Pat::Jamo(sets) => CPat::Jamo(Regex::new(&sets.iter().map(|s| match s { JSet::Any => ".".to_string(), JSet::Set(v) => format!("[{}]", v.iter().map(|c| regex::escape(&c.to_string())).collect::<String>()) }).collect::<String>()).unwrap()),
        Pat::Near(a, b, n) => CPat::Near(Box::new(cpat(a)), Box::new(cpat(b)), *n),
    }
}

fn has_jamo(p: &CPat) -> bool { match p { CPat::Jamo(_) => true, CPat::Re(_) => false, CPat::Near(a, b, _) => has_jamo(a) || has_jamo(b) } }

pub fn compile(q: &Query) -> Compiled { let pat = cpat(&q.pat); Compiled { filter: cfilter(&q.filter), jamo: has_jamo(&pat), pat } }

/// 바이트 자리 -> 글자 자리(늘어나는 순서로 물을 때 앞에서부터 센다)
struct Pos<'a> { s: &'a str, byte: usize, ch: usize }
impl Pos<'_> { fn at(&mut self, b: usize) -> usize { self.ch += self.s[self.byte..b].chars().count(); self.byte = b; self.ch } }

fn run_cpat(p: &CPat, src: &str, jamo: &Option<(String, Vec<u32>)>) -> Vec<Hit> {
    match p {
        CPat::Re(re) => { let mut pos = Pos { s: src, byte: 0, ch: 0 }; re.find_iter(src).map(|m| { let s = pos.at(m.start()); Hit { start: s, end: pos.at(m.end()) } }).collect() }
        CPat::Jamo(re) => {
            let (j, from) = jamo.as_ref().unwrap();
            let mut pos = Pos { s: j, byte: 0, ch: 0 };
            re.find_iter(j).map(|m| { let s = pos.at(m.start()); let e = pos.at(m.end()); Hit { start: from[s] as usize, end: from[e - 1] as usize + 1 } }).collect()
        }
        CPat::Near(a, b, n) => {
            let (aa, bb) = (run_cpat(a, src, jamo), run_cpat(b, src, jamo));
            aa.into_iter().filter(|x| { let k = bb.partition_point(|y| y.end + n <= x.start); k < bb.len() && bb[k].start < x.end + n }).collect()
        }
    }
}

pub fn compiled_book(c: &Compiled, q: &Query, b: &Book) -> Option<(Vec<Hit>, usize)> {
    if !(c.filter)(b) { return None; }
    let src = layer(b, &q.layer);
    let jamo = c.jamo.then(|| decompose(src));
    Some((run_cpat(&c.pat, src, &jamo), src.chars().count()))
}

// ---------- 묶어 세기(두 엔진 공통) ----------

pub fn key_of(b: &Book, k: Key) -> String {
    match k {
        Key::All => "전체".into(),
        Key::Decade => if b.year == 0 { "미상".into() } else { (b.year / 10 * 10).to_string() },
        Key::Year => if b.year == 0 { "미상".into() } else { b.year.to_string() },
        Key::Publisher => if b.publisher.is_empty() { "미상".into() } else { b.publisher.clone() },
        Key::Kin => if b.kin.is_empty() { "(없음)".into() } else { b.kin.clone() },
        Key::Series => str_of(b, Field::Series).into(),
        Key::Type => str_of(b, Field::Type).into(),
        Key::Title => b.title.clone(),
    }
}

#[derive(Default)]
struct Agg { count: usize, books: usize, total: usize, chars: usize }

pub fn result(q: &Query, books: &[Book], per: &[Option<(Vec<Hit>, usize)>], query_sha: &str) -> Value {
    let mut g: BTreeMap<Vec<String>, Agg> = BTreeMap::new();
    let mut ex = Vec::new();
    let (mut sel, mut all) = (0, 0);
    for (b, r) in books.iter().zip(per) {
        let Some((hits, n)) = r else { continue };
        sel += 1; all += hits.len();
        let a = g.entry(q.group.iter().map(|k| key_of(b, *k)).collect()).or_default();
        a.count += hits.len(); a.books += (!hits.is_empty()) as usize; a.total += 1; a.chars += n;
        if ex.len() < q.examples {
            let t: Vec<char> = layer(b, &q.layer).chars().collect();
            for h in hits.iter().take(q.examples - ex.len()) {
                let ctx = format!("{}【{}】{}", t[h.start.saturating_sub(10)..h.start].iter().collect::<String>(), t[h.start..h.end].iter().collect::<String>(), t[h.end..(h.end + 10).min(t.len())].iter().collect::<String>());
                ex.push(json!({"id": b.id, "title": b.title, "at": h.start, "context": ctx}));
            }
        }
    }
    let mut rows: Vec<(Vec<String>, Agg)> = g.into_iter().collect();
    if let Some(n) = q.top { rows.sort_by(|a, b| b.1.count.cmp(&a.1.count)); rows.truncate(n); }
    let groups: Vec<Value> = rows.iter().map(|(k, a)| {
        let rate = if a.chars == 0 { Value::Null } else { let m = (a.count as u128 * 10_000_000) / a.chars as u128; Value::String(format!("{}.{:03}", m / 1000, m % 1000)) };
        json!({"key": k, "count": a.count, "books": a.books, "total": a.total, "chars": a.chars, "rate": rate})
    }).collect();
    json!({"name": q.name, "layer": q.layer, "corpus_sha256": q.sha, "query_sha256": query_sha, "books_selected": sel, "matches": all, "groups": groups, "examples": ex})
}

/// 사람이 읽는 표
pub fn table(q: &Query, v: &Value) -> String {
    let mut s = format!("# {}  (layer {}, 책 {}권, 걸림 {})\n", q.name, q.layer, v["books_selected"], v["matches"]);
    s += &format!("{} | {}\n", q.group.iter().map(|k| format!("{k:?}").to_lowercase()).collect::<Vec<_>>().join(" · "), q.show.join(" | "));
    for g in v["groups"].as_array().unwrap() {
        let key = g["key"].as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect::<Vec<_>>().join(" · ");
        s += &format!("{key} | {}\n", q.show.iter().map(|m| match &g[m.as_str()] { Value::String(x) => x.clone(), x => x.to_string() }).collect::<Vec<_>>().join(" | "));
    }
    for e in v["examples"].as_array().unwrap() { s += &format!("  - {} ({}): {}\n", e["title"].as_str().unwrap(), e["id"].as_str().unwrap(), e["context"].as_str().unwrap().replace('\n', "⏎")); }
    s
}
