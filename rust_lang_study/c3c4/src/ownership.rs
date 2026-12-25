//! C3. 발행처의 본문을 '소유된 값'으로, 재사용을 이동·복제·빌림으로 읽는 분류기.
//!
//! 자료(data/br/reuse.json의 짝, 책의 발행처·발행년)에서 기계적으로 정한다. 범주 이름은 해석의 가설이다.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

// ---------- 입력 ----------

#[derive(Deserialize, Clone, Debug)]
pub struct Book {
    pub id: String,
    pub title: String,
    pub year: Option<i32>,
    pub publishers: Vec<String>,
    pub publisher_raw: String,
    pub series: String,
    #[serde(rename = "type")]
    pub typ: String,
    pub kin: String,
    pub length: usize,
}

/// 한 덩이: (짧은 책 a의 시작, 끝, 긴 책 b의 시작, 끝, 닮음)
pub type Block = (i64, i64, i64, i64, f64);

#[derive(Deserialize, Clone, Debug)]
pub struct Pair {
    pub a: String,
    pub b: String,
    /// 짧은 책 a가 덮인 몫
    pub s: f64,
    /// 긴 책 b가 덮인 몫
    pub l: f64,
    pub same: f64,
    pub syllables: i64,
    pub kin: bool,
    pub kind: String,
    pub blocks: Vec<Block>,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Style {
    pub a: String,
    pub b: String,
    pub score: f64,
    pub source: String,
}

#[derive(Deserialize)]
pub struct Input {
    pub books: Vec<Book>,
    pub pairs: Vec<Pair>,
    pub style: Vec<Style>,
}

// ---------- 형 ----------

/// 소유자 = 발행처. 공동 발행은 소유자가 여럿이다(Rust라면 Rc).
#[derive(Serialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Owner(pub String);

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope { Whole, Part, Trace }

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fidelity { Verbatim, Altered }

#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis { Year, Style, Unknown }

/// 재사용 관계를 Rust의 연산으로 읽은 것.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Op {
    /// 이동: 본문 전체가 다른 발행처로 가고, 원래 발행처는 그 작품을 다시 찍지 않는다.
    Move,
    /// 복제: 본문 전체를 다른 발행처가 찍고, 원래 발행처도 계속 찍는다.
    Clone,
    /// 같은 발행처가 제 본문을 다시 찍는다.
    SelfClone,
    /// 공유 빌림 &: 대목을 거의 그대로 가져온다.
    Borrow,
    /// 가변 빌림 &mut: 가져온 본문을 고쳐 쓰거나 늘린다.
    BorrowMut,
    /// 방향이나 발행처를 몰라 정하지 못함.
    Unresolved,
    /// 스침: 소유 관계로 보지 않는다.
    Nothing,
    /// 공동 소유(Rc). 기능 extra_op에서만 생긴다: 컴파일러가 손봐야 할 곳을 알려 주는지 보는 시험.
    #[cfg(feature = "extra_op")]
    CoOwn,
}

impl Op {
    pub fn label(self) -> &'static str {
        match self {
            Op::Move => "이동(move)",
            Op::Clone => "복제(clone)",
            Op::SelfClone => "자기 복제",
            Op::Borrow => "공유 빌림(&)",
            Op::BorrowMut => "가변 빌림(&mut)",
            Op::Unresolved => "미정",
            Op::Nothing => "관계 없음(스침)",
        }
    }
    /// 빌림 검사에서의 성질: 0 = 빌림·복제(시간 순서 앞), 1 = 이동, None = 검사 밖
    pub fn class(self) -> Option<u8> {
        match self {
            Op::Borrow | Op::BorrowMut | Op::Clone | Op::SelfClone => Some(0),
            Op::Move => Some(1),
            Op::Unresolved | Op::Nothing => None,
        }
    }
    /// 빌림이 시간 창 W 동안 살아 있는가(인용·개작 본이 유통되는 동안)
    pub fn held(self) -> bool {
        match self {
            Op::Borrow | Op::BorrowMut => true,
            Op::Move | Op::Clone | Op::SelfClone | Op::Unresolved | Op::Nothing => false,
        }
    }
    pub fn mutable(self) -> bool {
        match self {
            Op::BorrowMut => true,
            Op::Borrow | Op::Move | Op::Clone | Op::SelfClone | Op::Unresolved | Op::Nothing => false,
        }
    }
}

#[derive(Serialize, Clone, Copy, Debug)]
pub struct Params {
    /// 전체 재사용: 양쪽이 이만큼 덮임(br_reuse kind()의 0.6)
    pub whole: f64,
    /// 이보다 적게 덮이면 스침(br_reuse kind()의 0.05)
    pub trace: f64,
    /// 덩이 닮음이 이 아래면 고쳐 쓴 것(미리 정함 0.9)
    pub tau: f64,
    /// 빌림이 살아 있는 햇수(br_reuse b6의 '2년 안')
    pub window: i32,
}

pub const PRESET: Params = Params { whole: 0.6, trace: 0.05, tau: 0.9, window: 2 };

#[derive(Serialize, Clone, Debug)]
pub struct Relation {
    pub n: usize,
    pub src: String,
    pub dst: String,
    pub src_title: String,
    pub dst_title: String,
    pub src_owner: Vec<String>,
    pub dst_owner: Vec<String>,
    pub src_year: Option<i32>,
    pub dst_year: Option<i32>,
    pub cov_src: f64,
    pub cov_dst: f64,
    pub same: f64,
    pub syllables: i64,
    pub kin: bool,
    pub kind: String,
    pub scope: Scope,
    pub fidelity: Fidelity,
    pub basis: Basis,
    pub same_owner: Option<bool>,
    pub op: Op,
    /// 이동일 때: 원래 발행처가 그 뒤에도 (다른 책을) 찍는가
    pub src_firm_after: Option<bool>,
    /// 원래 발행처가 같은 작품을 대상 해 이후에도 찍는가
    pub src_continues: Option<bool>,
    /// 원본 쪽 구간
    #[serde(skip)]
    pub spans: Vec<(i64, i64)>,
}

#[derive(Serialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rule {
    /// E0382: 이동된 값을 다시 씀
    UseAfterMove,
    /// E0505: 빌려 준 채로 넘김
    MoveWhileBorrowed,
    /// E0499: 같은 대목을 둘이 동시에 고쳐 씀
    TwoMut,
    /// E0502: 고쳐 쓰는 대목을 다른 쪽이 그대로 읽음(또는 반대)
    MutAndShared,
}

impl Rule {
    pub fn code(&self) -> &'static str {
        match self {
            Rule::UseAfterMove => "E0382",
            Rule::MoveWhileBorrowed => "E0505",
            Rule::TwoMut => "E0499",
            Rule::MutAndShared => "E0502",
        }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct Violation {
    pub rule: Rule,
    pub code: &'static str,
    /// 걸린 사건(나중 사건)의 관계 번호
    pub at: usize,
    /// 함께 걸린 앞 사건들
    pub with: Vec<usize>,
    pub source: String,
    pub overlap: i64,
    /// 걸린 두 쪽(대상)의 발행처가 다른가
    pub other_publisher: bool,
}

#[derive(Serialize, Clone, Debug)]
pub struct Anomaly {
    pub kind: &'static str,
    pub relation: Option<usize>,
    pub book: Option<String>,
    pub note: String,
}

// ---------- 도움 ----------

struct Dsu(Vec<usize>);
impl Dsu {
    fn find(&mut self, x: usize) -> usize {
        let p = self.0[x];
        if p == x { x } else { let r = self.find(p); self.0[x] = r; r }
    }
    fn join(&mut self, a: usize, b: usize) { let (a, b) = (self.find(a), self.find(b)); if a != b { self.0[a.max(b)] = a.min(b); } }
}

fn meet(a: &[String], b: &[String]) -> bool { a.iter().any(|x| b.contains(x)) }

fn overlap(a: &[(i64, i64)], b: &[(i64, i64)]) -> i64 {
    let mut n = 0;
    for &(x0, x1) in a { for &(y0, y1) in b { n += (x1.min(y1) - x0.max(y0)).max(0); } }
    n
}

pub struct Model<'a> {
    pub books: &'a [Book],
    pub index: HashMap<&'a str, usize>,
    pub family: Vec<usize>,
}

impl<'a> Model<'a> {
    pub fn new(input: &'a Input, p: &Params) -> Model<'a> {
        let books = &input.books[..];
        let index: HashMap<&str, usize> = books.iter().enumerate().map(|(i, b)| (b.id.as_str(), i)).collect();
        let mut d = Dsu((0..books.len()).collect());
        let mut first: HashMap<&str, usize> = HashMap::new();
        for (i, b) in books.iter().enumerate() {
            if !b.kin.is_empty() { let f = *first.entry(b.kin.as_str()).or_insert(i); d.join(f, i); }
        }
        for q in &input.pairs {
            if q.s >= p.whole && q.l >= p.whole { d.join(index[q.a.as_str()], index[q.b.as_str()]); }
        }
        let family = (0..books.len()).map(|i| d.find(i)).collect();
        Model { books, index, family }
    }

    /// 발행처 가운데 하나라도 y년 또는 그 뒤에 이 작품(가족)을 찍는가. 대상 책 자신은 뺀다.
    fn continues(&self, src: usize, dst: usize, y: i32) -> bool {
        let f = self.family[src];
        self.books.iter().enumerate().any(|(i, b)| i != dst && self.family[i] == f && b.year.is_some_and(|z| z >= y) && meet(&b.publishers, &self.books[src].publishers))
    }

    /// 발행처가 y년 뒤에도 무엇이든 찍는가.
    fn active_after(&self, owners: &[String], y: i32) -> bool {
        self.books.iter().any(|b| b.year.is_some_and(|z| z > y) && meet(&b.publishers, owners))
    }

    pub fn last_year(&self, owners: &[String]) -> Option<i32> {
        self.books.iter().filter(|b| meet(&b.publishers, owners)).filter_map(|b| b.year).max()
    }
}

/// 짝 하나를 관계 하나로 읽는다.
pub fn classify(m: &Model, input: &Input, p: &Params) -> Vec<Relation> {
    let style: HashMap<(&str, &str), &Style> = input.style.iter().map(|s| ((s.a.as_str(), s.b.as_str()), s)).collect();
    let mut out = Vec::new();
    for (n, q) in input.pairs.iter().enumerate() {
        let (ia, ib) = (m.index[q.a.as_str()], m.index[q.b.as_str()]);
        let (ba, bb) = (&m.books[ia], &m.books[ib]);
        // 방향: 발행년이 앞선 쪽이 원본. 같거나 모르면 문체 판정(br_reuse b4).
        let (a_is_src, basis) = match (ba.year, bb.year) {
            (Some(x), Some(y)) if x != y => (x < y, Basis::Year),
            _ => match style.get(&(q.a.as_str(), q.b.as_str())) {
                Some(s) => (s.source == "a", Basis::Style),
                None => (true, Basis::Unknown),
            },
        };
        let (si, di) = if a_is_src { (ia, ib) } else { (ib, ia) };
        let (cov_src, cov_dst) = if a_is_src { (q.s, q.l) } else { (q.l, q.s) };
        let spans: Vec<(i64, i64)> = q.blocks.iter().map(|c| if a_is_src { (c.0, c.1) } else { (c.2, c.3) }).collect();
        let scope = if q.s < p.trace { Scope::Trace } else if q.s >= p.whole && q.l >= p.whole { Scope::Whole } else { Scope::Part };
        // 고쳐 씀: 닮음이 tau 아래, 또는 원본을 거의 다 담고 새 글을 많이 더함(늘림)
        let fidelity = if q.same < p.tau || (cov_src >= p.whole && cov_dst < p.whole) { Fidelity::Altered } else { Fidelity::Verbatim };
        let (src, dst) = (&m.books[si], &m.books[di]);
        let known = !src.publishers.is_empty() && !dst.publishers.is_empty();
        let same_owner = if known { Some(meet(&src.publishers, &dst.publishers)) } else { None };
        let mut src_continues = None;
        let mut src_firm_after = None;
        let op = if scope == Scope::Trace { Op::Nothing }
            else if basis == Basis::Unknown { Op::Unresolved }
            else if fidelity == Fidelity::Altered { Op::BorrowMut }
            else if scope == Scope::Part { Op::Borrow }
            else {
                match (same_owner, dst.year) {
                    (None, _) | (_, None) => Op::Unresolved,
                    (Some(true), _) => Op::SelfClone,
                    (Some(false), Some(y)) => {
                        let c = m.continues(si, di, y);
                        src_continues = Some(c);
                        if c { Op::Clone } else { src_firm_after = Some(m.active_after(&src.publishers, y)); Op::Move }
                    }
                }
            };
        out.push(Relation {
            n, src: src.id.clone(), dst: dst.id.clone(), src_title: src.title.clone(), dst_title: dst.title.clone(),
            src_owner: src.publishers.clone(), dst_owner: dst.publishers.clone(), src_year: src.year, dst_year: dst.year,
            cov_src, cov_dst, same: q.same, syllables: q.syllables, kin: q.kin, kind: q.kind.clone(), scope, fidelity, basis, same_owner, op,
            src_firm_after, src_continues, spans,
        });
    }
    out
}

/// 빌림 검사에 들어가는 사건: 원본 책 하나에 대해 시간 순서로 줄 세운다.
#[derive(Clone, Debug)]
pub struct Event { pub rel: usize, pub year: i32, pub class: u8, pub dst: String }

pub fn events(rels: &[Relation]) -> BTreeMap<String, Vec<Event>> {
    let mut by: BTreeMap<String, Vec<Event>> = BTreeMap::new();
    for r in rels {
        let (Some(c), Some(y)) = (r.op.class(), r.dst_year) else { continue };
        by.entry(r.src.clone()).or_default().push(Event { rel: r.n, year: y, class: c, dst: r.dst.clone() });
    }
    for v in by.values_mut() { v.sort_by(|a, b| (a.year, a.class, &a.dst).cmp(&(b.year, b.class, &b.dst))); }
    by
}

/// 소유·빌림 규칙으로 사건을 차례로 검사한다. rustc에 넘길 코드의 뜻과 똑같이 짠다.
pub fn check(rels: &[Relation], p: &Params) -> Vec<Violation> {
    let mut out = Vec::new();
    for (src, ev) in events(rels) {
        let mut moved: Option<usize> = None;
        for (k, e) in ev.iter().enumerate() {
            let r = &rels[e.rel];
            let owners = |rel: usize| rels[rel].dst_owner.clone();
            let differ = |with: &[usize]| with.iter().any(|&w| !meet(&owners(w), &r.dst_owner) || owners(w).is_empty() || r.dst_owner.is_empty());
            // 이동 뒤의 사용은 E0382. rustc처럼 그 뒤에도 살아 있는 빌림과의 충돌은 따로 센다.
            if let Some(mv) = moved {
                out.push(Violation { rule: Rule::UseAfterMove, code: Rule::UseAfterMove.code(), at: e.rel, with: vec![mv], source: src.clone(), overlap: 0, other_publisher: differ(&[mv]) });
            }
            let alive: Vec<&Event> = ev[..k].iter().filter(|b| rels[b.rel].op.held() && b.year + p.window >= e.year).collect();
            // 넘길 때 살아 있는 빌림이 있으면 E0505. 이미 넘긴 값을 또 넘겨도(E0382) rustc는 이것을 따로 알린다(개발 중 rustc와 맞춰 보다 찾음).
            if r.op == Op::Move {
                if !alive.is_empty() {
                    let with: Vec<usize> = alive.iter().map(|b| b.rel).collect();
                    out.push(Violation { rule: Rule::MoveWhileBorrowed, code: Rule::MoveWhileBorrowed.code(), at: e.rel, other_publisher: differ(&with), with, source: src.clone(), overlap: 0 });
                }
                if moved.is_none() { moved = Some(e.rel); }
                continue;
            }
            let mut two = (Vec::new(), 0); let mut mixed = (Vec::new(), 0);
            for b in alive {
                let o = &rels[b.rel];
                let ov = overlap(&o.spans, &r.spans);
                if ov == 0 { continue; }
                if r.op.mutable() && o.op.mutable() { two.0.push(b.rel); two.1 += ov; }
                else if r.op.mutable() || o.op.mutable() { mixed.0.push(b.rel); mixed.1 += ov; }
            }
            if !two.0.is_empty() { out.push(Violation { rule: Rule::TwoMut, code: Rule::TwoMut.code(), at: e.rel, other_publisher: differ(&two.0), with: two.0, source: src.clone(), overlap: two.1 }); }
            if !mixed.0.is_empty() { out.push(Violation { rule: Rule::MutAndShared, code: Rule::MutAndShared.code(), at: e.rel, other_publisher: differ(&mixed.0), with: mixed.0, source: src.clone(), overlap: mixed.1 }); }
        }
    }
    out
}

/// 빌림 검사기가 아니라 자료 대조로 찾는 이상.
pub fn anomalies(m: &Model, rels: &[Relation], input: &Input) -> Vec<Anomaly> {
    let mut out = Vec::new();
    let style: HashMap<(&str, &str), &Style> = input.style.iter().map(|s| ((s.a.as_str(), s.b.as_str()), s)).collect();
    for (r, q) in rels.iter().zip(&input.pairs) {
        if r.op == Op::Nothing { continue; }
        // 초기화 전 사용(E0381에 견줌): 발행년으로는 원본인 책이 문체로는 빌린 쪽
        if r.basis == Basis::Year {
            if let Some(s) = style.get(&(q.a.as_str(), q.b.as_str())) {
                let style_src = if s.source == "a" { &q.a } else { &q.b };
                if *style_src != r.src {
                    out.push(Anomaly { kind: "초기화 전 사용(연대와 문체 방향이 어긋남)", relation: Some(r.n), book: None, note: format!("score {:.3}", s.score) });
                }
            }
        }
        // 매달린 참조(E0597에 견줌): 빌린 해에 원래 발행처가 말뭉치에서 이미 사라짐
        if r.op.held() {
            if let (Some(y), Some(last)) = (r.dst_year, m.last_year(&r.src_owner)) {
                if last < y { out.push(Anomaly { kind: "매달린 빌림(빌려 준 발행처가 이미 사라짐)", relation: Some(r.n), book: None, note: format!("원래 발행처 마지막 책 {last}, 빌린 해 {y}") }); }
            }
        }
    }
    // 공동 소유(Rc): 발행처가 둘 이상인 책
    let mut shared: BTreeSet<&str> = BTreeSet::new();
    for b in m.books { if b.publishers.len() >= 2 { shared.insert(b.id.as_str()); } }
    for id in shared {
        let b = &m.books[m.index[id]];
        let used = rels.iter().filter(|r| r.op != Op::Nothing && (r.src == id || r.dst == id)).count();
        out.push(Anomaly { kind: "공동 소유(Rc: 발행처가 둘 이상)", relation: None, book: Some(id.to_string()), note: format!("{} / {} / 관계 {}개", b.title, b.publisher_raw, used) });
    }
    out
}

/// 빌림 검사를 rustc에 맡기는 코드. 원본 책마다 함수 하나, 원본 본문의 구간마다 필드 하나.
/// 사건 줄 끝에 `// @rel N`을 붙여 rustc의 오류 줄을 관계로 되돌린다.
pub fn rust_program(rels: &[Relation], p: &Params) -> String {
    let mut s = String::from("// 자동 생성: rust_lang_study/c3c4 `c3`. 손대지 말 것.\n// 원본 책마다 함수 하나. 필드 g_k는 원본 본문의 한 구간. 빌림은 W년 동안 산다(keep).\n#![allow(unused, non_snake_case)]\n#[derive(Clone)]\npub struct Seg;\nfn keep<T>(_: &T) {}\n\n");
    let push = |s: &mut String, text: String| { s.push_str(&text); s.push('\n'); };
    for (src, ev) in events(rels) {
        let mut cuts: BTreeSet<i64> = BTreeSet::new();
        for e in &ev { for &(a, b) in &rels[e.rel].spans { cuts.insert(a); cuts.insert(b); } }
        let cuts: Vec<i64> = cuts.into_iter().collect();
        let inside = |r: &Relation, a: i64, b: i64| r.spans.iter().any(|&(x, y)| x <= a && b <= y);
        let segs: Vec<(i64, i64)> = cuts.windows(2).map(|w| (w[0], w[1])).filter(|&(a, b)| ev.iter().any(|e| inside(&rels[e.rel], a, b))).collect();
        let fields = |r: &Relation| -> Vec<usize> { segs.iter().enumerate().filter(|(_, (a, b))| inside(r, *a, *b)).map(|(k, _)| k).collect() };
        let first = &rels[ev[0].rel];
        let all = (0..segs.len()).map(|k| format!("g{k}: Seg")).collect::<Vec<_>>().join(", ");
        push(&mut s, format!("// 원본 {src} {} ({}, {:?})", first.src_title, first.src_owner.join("·"), first.src_year));
        push(&mut s, format!("pub struct S{src} {{ {all} }}"));
        push(&mut s, format!("pub fn src_{src}() {{"));
        push(&mut s, format!("    let mut s = S{src} {{ {} }};", all.replace(": Seg", ": Seg")));
        let mut open: Vec<(usize, i32)> = Vec::new();
        for e in &ev {
            // 수명이 끝난 빌림은 여기서 마지막으로 쓴다
            open.retain(|&(id, y)| if y + p.window < e.year { push(&mut s, format!("    keep(&r{id});")); false } else { true });
            let r = &rels[e.rel];
            let f = fields(r);
            push(&mut s, format!("    // {} {} → {} ({}, {})", e.year, r.op.label(), r.dst_title, r.dst_owner.join("·"), r.dst));
            let list = |pre: &str, post: &str| f.iter().map(|k| format!("{pre}s.g{k}{post}")).collect::<Vec<_>>().join(", ");
            let code = match r.op {
                Op::Move => "let moved = s;".to_string(),
                Op::Clone | Op::SelfClone => format!("let c{} = ({},);", e.rel, list("", ".clone()")),
                Op::Borrow => format!("let r{} = ({},);", e.rel, list("&", "")),
                Op::BorrowMut => format!("let r{} = ({},);", e.rel, list("&mut ", "")),
                Op::Unresolved | Op::Nothing => unreachable!(),
            };
            push(&mut s, format!("    {code} // @rel {}", e.rel));
            if r.op.held() { open.push((e.rel, e.year)); }
        }
        for (id, _) in open { push(&mut s, format!("    keep(&r{id});")); }
        push(&mut s, "}\n".to_string());
    }
    s
}
