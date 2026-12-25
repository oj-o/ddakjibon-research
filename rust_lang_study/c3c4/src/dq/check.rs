//! 형 검사: 형이 없는 나무(syntax::Stmt) -> 형이 붙은 질의(Query) + 진단.
//! 본문을 읽지 않는다. 말뭉치의 스키마(필드 값, 층위별 글자 목록)만 본다.
use super::corpus::{Book, Schema};
use super::syntax::{Diag, Expr, Ident, Item, PatX, Span, Stmt, Val};
use crate::hangul::flat;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field { Id, Title, Year, Publisher, Series, Type, Kin }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty { Int, Str, Closed }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpOp { Eq, Ne, Lt, Le, Gt, Ge }

#[derive(Clone, Debug)]
pub enum Filter {
    True,
    Int(Field, CmpOp, i64),
    IntIn(Field, Vec<i64>),
    Str(Field, bool, String),
    Has(Field, String),
    StrIn(Field, Vec<String>),
    And(Box<Filter>, Box<Filter>),
    Or(Box<Filter>, Box<Filter>),
    Not(Box<Filter>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum JSet { Any, Set(Vec<char>) }

#[derive(Clone, Debug)]
pub enum Pat { Lits(Vec<String>), Jamo(Vec<JSet>), Near(Box<Pat>, Box<Pat>, usize) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key { Series, Type, Publisher, Decade, Year, Kin, Title, All }

#[derive(Clone, Debug)]
pub struct Query {
    pub name: String,
    pub corpus: String,
    pub sha: String,
    pub layer: String,
    pub filter: Filter,
    pub pat: Pat,
    pub group: Vec<Key>,
    pub show: Vec<String>,
    pub top: Option<usize>,
    pub examples: usize,
}

pub const FIELDS: [(&str, Field, Ty); 7] = [("id", Field::Id, Ty::Str), ("title", Field::Title, Ty::Str), ("year", Field::Year, Ty::Int), ("publisher", Field::Publisher, Ty::Str),
    ("series", Field::Series, Ty::Closed), ("type", Field::Type, Ty::Closed), ("kin", Field::Kin, Ty::Str)];
pub const KEYS: [(&str, Key); 8] = [("series", Key::Series), ("type", Key::Type), ("publisher", Key::Publisher), ("decade", Key::Decade), ("year", Key::Year), ("kin", Key::Kin), ("title", Key::Title), ("all", Key::All)];
pub const METRICS: [&str; 5] = ["count", "books", "total", "chars", "rate"];
pub const LAYERS: [&str; 3] = ["kept", "plain", "key"];

pub fn str_of<'a>(b: &'a Book, f: Field) -> &'a str {
    match f { Field::Id => &b.id, Field::Title => &b.title, Field::Publisher => &b.publisher, Field::Series => &b.series, Field::Type => &b.typ, Field::Kin => &b.kin, Field::Year => unreachable!("int field") }
}

fn lev(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut p: Vec<usize> = (0..=b.len()).collect();
    for i in 0..a.len() {
        let mut q = vec![i + 1; b.len() + 1];
        for j in 0..b.len() { q[j + 1] = (p[j] + (a[i] != b[j]) as usize).min(p[j + 1] + 1).min(q[j] + 1); }
        p = q;
    }
    p[b.len()]
}

/// 가까운 이름을 권한다: 편집 거리가 가깝거나 한쪽이 다른 쪽을 품는 것.
pub fn suggest<'a>(w: &str, cands: impl IntoIterator<Item = &'a str>) -> Option<String> {
    let mut best: Option<(usize, &str)> = None;
    for c in cands {
        let d = if c.contains(w) || w.contains(c) { 1 } else { lev(w, c) };
        if d <= (w.chars().count().max(c.chars().count()) / 2).max(1) && best.is_none_or(|(bd, _)| d < bd) { best = Some((d, c)); }
    }
    best.map(|(_, c)| format!("'{c}'을(를) 뜻했는가?"))
}

pub struct Checker<'s> { pub schema: &'s Schema, pub diags: Vec<Diag>, lets: BTreeMap<String, (Vec<(String, Span)>, Span)>, used: BTreeSet<String>, layer: String }

impl<'s> Checker<'s> {
    fn values(&self, f: Field) -> BTreeSet<&'s str> { self.schema.books.iter().map(|b| str_of(b, f)).collect() }

    fn field(&mut self, id: &Ident) -> Option<(Field, Ty)> {
        match FIELDS.iter().find(|(n, _, _)| *n == id.s) {
            Some(&(_, f, t)) => Some((f, t)),
            None => { let h = suggest(&id.s, FIELDS.iter().map(|x| x.0)); let mut d = Diag::err("D003", id.sp, format!("알 수 없는 필드 '{}'", id.s)); if let Some(h) = h { d = d.help(h); } else { d = d.help("필드: id, title, year, publisher, series, type, kin"); } self.diags.push(d); None }
        }
    }

    /// 문자열 값이 실제로 있는가: 닫힌 필드(series, type)는 오류, 열린 필드는 경고.
    fn known(&mut self, f: Field, t: Ty, v: &str, sp: Span) {
        let vals = self.values(f);
        if vals.contains(v) { return; }
        let h = suggest(v, vals.iter().copied());
        let mut d = if t == Ty::Closed { Diag::err("D005", sp, format!("'{v}'은(는) 이 필드에 없는 값이다")) } else { Diag::warn("W106", sp, format!("'{v}'인 책이 말뭉치에 없다")) };
        d = d.help(h.unwrap_or_else(|| format!("값: {}", vals.iter().take(14).cloned().collect::<Vec<_>>().join(", "))));
        self.diags.push(d);
    }

    fn expr(&mut self, e: &Expr) -> Option<Filter> {
        match e {
            Expr::And(a, b) => { let (a, b) = (self.expr(a), self.expr(b)); Some(Filter::And(Box::new(a?), Box::new(b?))) }
            Expr::Or(a, b) => { let (a, b) = (self.expr(a), self.expr(b)); Some(Filter::Or(Box::new(a?), Box::new(b?))) }
            Expr::Not(a) => Some(Filter::Not(Box::new(self.expr(a)?))),
            Expr::Cmp { f, op, opsp, v, vsp } => {
                let (fld, ty) = self.field(f)?;
                let cop = match *op { "=" => Some(CmpOp::Eq), "!=" => Some(CmpOp::Ne), "<" => Some(CmpOp::Lt), "<=" => Some(CmpOp::Le), ">" => Some(CmpOp::Gt), ">=" => Some(CmpOp::Ge), _ => None };
                match (ty, v, cop) {
                    (Ty::Int, Val::I(n), Some(c)) => Some(Filter::Int(fld, c, *n)),
                    (Ty::Int, Val::S(s), _) => { self.diags.push(Diag::err("D004", *vsp, format!("형이 맞지 않다: '{}'은(는) 정수인데 문자열 \"{s}\"와 견준다", f.s)).help(format!("따옴표를 빼라: {} {} {}", f.s, op, s))); None }
                    (Ty::Int, Val::I(_), None) => { self.diags.push(Diag::err("D004", *opsp, format!("'~'(포함)은 문자열에만 쓴다. '{}'은(는) 정수다", f.s))); None }
                    (_, Val::I(n), _) => { self.diags.push(Diag::err("D004", *vsp, format!("형이 맞지 않다: '{}'은(는) 문자열인데 정수 {n}과 견준다", f.s)).help(format!("{} {} \"{n}\"", f.s, op))); None }
                    (_, Val::S(s), Some(CmpOp::Eq)) => { self.known(fld, ty, s, *vsp); Some(Filter::Str(fld, true, s.clone())) }
                    (_, Val::S(s), Some(CmpOp::Ne)) => { self.known(fld, ty, s, *vsp); Some(Filter::Str(fld, false, s.clone())) }
                    (_, Val::S(s), None) => Some(Filter::Has(fld, s.clone())),
                    (_, Val::S(_), Some(_)) => { self.diags.push(Diag::err("D004", *opsp, format!("문자열 필드 '{}'에는 크기 비교를 쓰지 않는다", f.s)).help("=, !=, ~, in")); None }
                }
            }
            Expr::In { f, vs } => {
                let (fld, ty) = self.field(f)?;
                if ty == Ty::Int {
                    let mut out = Vec::new(); let mut ok = true;
                    for (v, sp) in vs { match v { Val::I(n) => out.push(*n), Val::S(s) => { ok = false; self.diags.push(Diag::err("D004", *sp, format!("형이 맞지 않다: '{}'은(는) 정수인데 \"{s}\"", f.s))); } } }
                    ok.then_some(Filter::IntIn(fld, out))
                } else {
                    let mut out = Vec::new(); let mut ok = true;
                    for (v, sp) in vs { match v { Val::S(s) => { self.known(fld, ty, s, *sp); out.push(s.clone()) } Val::I(n) => { ok = false; self.diags.push(Diag::err("D004", *sp, format!("형이 맞지 않다: '{}'은(는) 문자열인데 정수 {n}", f.s))); } } }
                    ok.then_some(Filter::StrIn(fld, out))
                }
            }
        }
    }

    fn items(&mut self, v: &[Item]) -> Vec<(String, Span)> {
        let mut out = Vec::new();
        for it in v {
            match it {
                Item::Lit(s, sp) => out.push((s.clone(), *sp)),
                Item::Var(id) => match self.lets.get(&id.s) {
                    Some((l, _)) => { self.used.insert(id.s.clone()); out.extend(l.iter().map(|(s, _)| (s.clone(), id.sp))); }
                    None => { let h = suggest(&id.s, self.lets.keys().map(|k| k.as_str())); let mut d = Diag::err("D007", id.sp, format!("정의되지 않은 목록 '{}'", id.s)); if let Some(h) = h { d = d.help(h); } self.diags.push(d); }
                },
            }
        }
        out
    }

    fn lits(&mut self, v: Vec<(String, Span)>) -> Pat {
        let alpha: BTreeSet<char> = self.schema.alphabet[&self.layer].chars().collect();
        let mut out: Vec<(String, String, Span)> = Vec::new();
        for (s, sp) in v {
            let w = if self.layer == "key" { flat(&s) } else { s.clone() };
            if w.is_empty() { self.diags.push(Diag::err("D009", sp, format!("\"{s}\"에는 key 층위에 남는 음절이 없다"))); continue; }
            if w != s { self.diags.push(Diag::note("N201", sp, format!("key 층위에서는 \"{s}\" → \"{w}\"로 찾는다"))); }
            if let Some(c) = w.chars().find(|c| !alpha.contains(c)) {
                self.diags.push(Diag::warn("W103", sp, format!("\"{w}\"는 {} 층위에서 찾을 수 없다: '{c}'가 이 층위에 한 번도 나오지 않는다", self.layer)).help(if self.layer == "kept" { "현대 표기로 썼다면 layer key를 쓰거나 옛 표기로 적어라" } else { "kept 층위에서 찾아라" }));
            }
            if let Some((o, _, _)) = out.iter().find(|(_, x, _)| *x == w) {
                self.diags.push(Diag::warn("W102", sp, format!("\"{s}\"는 {} 층위에서 앞의 \"{o}\"와 같은 말이 되어 셈에 더해지지 않는다", self.layer)));
                continue;
            }
            if let Some((o, x, _)) = out.iter().find(|(_, x, _)| w.starts_with(x.as_str())) {
                self.diags.push(Diag::warn("W101", sp, format!("\"{s}\"는 결코 걸리지 않는다: 앞의 \"{o}\"(\"{x}\")가 늘 먼저 걸린다")).help(format!("긴 말을 앞에 두라: any(\"{s}\", \"{o}\", …)")));
            }
            out.push((s, w, sp));
        }
        Pat::Lits(out.into_iter().map(|(_, w, _)| w).collect())
    }

    fn jamo(&mut self, s: &str, sp: Span) -> Option<Pat> {
        let alpha: BTreeSet<char> = self.schema.jamo_alphabet[&self.layer].chars().collect();
        let is_jamo = |c: char| ('\u{1100}'..='\u{11FF}').contains(&c) || c == '\u{318D}';
        let cs: Vec<char> = s.chars().collect();
        let mut out = Vec::new(); let mut i = 0;
        while i < cs.len() {
            let set = match cs[i] {
                '.' => { i += 1; JSet::Any }
                '[' => {
                    let Some(j) = cs[i..].iter().position(|&c| c == ']') else { self.diags.push(Diag::err("D009", sp, "자모 묶음 '['가 닫히지 않았다")); return None };
                    let v: Vec<char> = cs[i + 1..i + j].to_vec(); i += j + 1;
                    if v.is_empty() { self.diags.push(Diag::err("D009", sp, "빈 자모 묶음 []")); return None; }
                    JSet::Set(v)
                }
                c => { i += 1; JSet::Set(vec![c]) }
            };
            if let JSet::Set(v) = &set {
                if let Some(c) = v.iter().find(|&&c| !is_jamo(c)) {
                    self.diags.push(Diag::err("D009", sp, format!("'{c}'(U+{:04X})는 조합형 자모가 아니다", *c as u32)).help("초성 U+1100…, 중성 U+1161…, 종성 U+11A8…을 쓴다. 예: jamo(\"[ᄃᄐ][ᅣᅧᅭᅲ]\")")); return None;
                }
                if !v.iter().any(|c| alpha.contains(c)) { self.diags.push(Diag::warn("W103", sp, format!("자모 {:?}는 {} 층위에 한 번도 나오지 않아 이 패턴은 결코 걸리지 않는다", v.iter().collect::<String>(), self.layer))); }
            }
            out.push(set);
        }
        if out.is_empty() { self.diags.push(Diag::err("D009", sp, "빈 자모 패턴")); return None; }
        Some(Pat::Jamo(out))
    }

    fn pat(&mut self, p: &PatX) -> Option<Pat> {
        match p {
            PatX::One(it) => { let v = self.items(std::slice::from_ref(it)); (!v.is_empty()).then(|| self.lits(v)) }
            PatX::Any(v, _) => { let v = self.items(v); (!v.is_empty()).then(|| self.lits(v)) }
            PatX::Jamo(s, sp) => self.jamo(s, *sp),
            PatX::Near(a, b, n, sp) => {
                let (a, b) = (self.pat(a), self.pat(b));
                if *n < 0 { self.diags.push(Diag::err("D004", *sp, "near의 창은 0 이상이어야 한다")); return None; }
                if *n > 1000 { self.diags.push(Diag::warn("W105", *sp, format!("창 {n}음절은 너무 넓어 '가까이'의 뜻이 흐려진다"))); }
                Some(Pat::Near(Box::new(a?), Box::new(b?), *n as usize))
            }
        }
    }
}

/// 발행년 조건만 모아 구간을 낸다(그리고 쪽만). 비면 모순.
fn years(f: &Filter, lo: &mut i64, hi: &mut i64) {
    match f {
        Filter::And(a, b) => { years(a, lo, hi); years(b, lo, hi); }
        Filter::Int(Field::Year, c, n) => match c { CmpOp::Eq => { *lo = (*lo).max(*n); *hi = (*hi).min(*n); } CmpOp::Lt => *hi = (*hi).min(n - 1), CmpOp::Le => *hi = (*hi).min(*n), CmpOp::Gt => *lo = (*lo).max(n + 1), CmpOp::Ge => *lo = (*lo).max(*n), CmpOp::Ne => {} },
        _ => {}
    }
}

pub fn keep(f: &Filter, b: &Book) -> bool {
    match f {
        Filter::True => true,
        Filter::Int(_, c, n) => match c { CmpOp::Eq => b.year == *n, CmpOp::Ne => b.year != *n, CmpOp::Lt => b.year < *n, CmpOp::Le => b.year <= *n, CmpOp::Gt => b.year > *n, CmpOp::Ge => b.year >= *n },
        Filter::IntIn(_, v) => v.contains(&b.year),
        Filter::Str(fl, eq, s) => (str_of(b, *fl) == s) == *eq,
        Filter::Has(fl, s) => str_of(b, *fl).contains(s.as_str()),
        Filter::StrIn(fl, v) => v.iter().any(|s| s == str_of(b, *fl)),
        Filter::And(x, y) => keep(x, b) && keep(y, b),
        Filter::Or(x, y) => keep(x, b) || keep(y, b),
        Filter::Not(x) => !keep(x, b),
    }
}

/// 질의 전체를 검사한다. 오류가 하나라도 있으면 Query를 내지 않는다.
pub fn check(stmts: &[Stmt], schema: &Schema, _src: &str) -> (Option<Query>, Vec<Diag>) {
    let mut c = Checker { schema, diags: Vec::new(), lets: BTreeMap::new(), used: BTreeSet::new(), layer: String::new() };
    let mut seen: BTreeMap<&str, Span> = BTreeMap::new();
    let (mut corpus, mut name, mut layer, mut filter, mut pat, mut group, mut show, mut top, mut examples) = (None, String::new(), None, Some(Filter::True), None, vec![Key::All], METRICS.iter().map(|s| s.to_string()).collect::<Vec<_>>(), None, 0usize);
    let kw = |s: &Stmt| match s { Stmt::Corpus { .. } => "corpus", Stmt::Name(..) => "name", Stmt::Layer(..) => "layer", Stmt::Let(..) => "let", Stmt::From(..) => "from", Stmt::Find(..) => "find", Stmt::Group(..) => "group", Stmt::Show(..) => "show", Stmt::Top(..) => "top", Stmt::Examples(..) => "examples" };
    let sp_of = |s: &Stmt| match s { Stmt::Corpus { sp, .. } | Stmt::Name(_, sp) | Stmt::From(_, sp) | Stmt::Find(_, sp) | Stmt::Top(_, sp) | Stmt::Examples(_, sp) => *sp, Stmt::Layer(i) | Stmt::Let(i, _) => i.sp, Stmt::Group(v) | Stmt::Show(v) => v[0].sp };
    // 먼저 층위와 목록(let)을 모은다: 순서에 기대지 않게
    for s in stmts {
        let k = kw(s);
        if k != "let" { if let Some(p) = seen.insert(k, sp_of(s)) { c.diags.push(Diag::err("D002", sp_of(s), format!("'{k}'가 두 번 나온다(앞은 {}줄)", p.line))); } }
        match s {
            Stmt::Layer(i) => if LAYERS.contains(&i.s.as_str()) { layer = Some(i.s.clone()) } else { let h = suggest(&i.s, LAYERS); let mut d = Diag::err("D006", i.sp, format!("알 수 없는 층위 '{}'", i.s)); d = d.help(h.unwrap_or("층위: kept(인쇄 표기), plain(아래아를 ㅏ로), key(납작 표기)".into())); c.diags.push(d); },
            Stmt::Let(n, v) => { if c.lets.insert(n.s.clone(), (v.clone(), n.sp)).is_some() { c.diags.push(Diag::err("D002", n.sp, format!("목록 '{}'를 두 번 정의했다", n.s))); } }
            _ => {}
        }
    }
    let Some(layer) = layer else {
        c.diags.push(Diag::err("D002", Span { line: 1, col: 1, len: 1 }, "layer 문이 없다: 표기 층위는 해석 절차의 일부이므로 꼭 적는다").help("layer kept | plain | key"));
        return (None, c.diags);
    };
    c.layer = layer.clone();
    for s in stmts {
        match s {
            Stmt::Corpus { path, sha, sp } => {
                if *sha != schema.sha256 { c.diags.push(Diag::err("D011", *sp, format!("이 질의는 다른 말뭉치에 대해 쓰였다: 질의 {}…, 지금 {}…", &sha[..sha.len().min(12)], &schema.sha256[..12])).help("질의를 다시 검토하거나 그 말뭉치를 다시 만든다(scripts/rl_c4_export.py)")); }
                corpus = Some((path.clone(), sha.clone()));
            }
            Stmt::Name(n, _) => name = n.clone(),
            Stmt::From(e, _) => filter = c.expr(e),
            Stmt::Find(p, _) => pat = c.pat(p),
            Stmt::Group(v) => { let mut g = Vec::new(); for i in v { match KEYS.iter().find(|k| k.0 == i.s) { Some(k) => g.push(k.1), None => { let h = suggest(&i.s, KEYS.iter().map(|k| k.0)); c.diags.push(Diag::err("D010", i.sp, format!("알 수 없는 묶음 '{}'", i.s)).help(h.unwrap_or("series, type, publisher, decade, year, kin, title, all".into()))); } } } group = g; }
            Stmt::Show(v) => { show = Vec::new(); for i in v { if METRICS.contains(&i.s.as_str()) { show.push(i.s.clone()) } else { let h = suggest(&i.s, METRICS); c.diags.push(Diag::err("D010", i.sp, format!("알 수 없는 값 '{}'", i.s)).help(h.unwrap_or("count, books, total, chars, rate".into()))); } } }
            Stmt::Top(n, sp) => if *n < 1 { c.diags.push(Diag::err("D004", *sp, "top은 1 이상")) } else { top = Some(*n as usize) },
            Stmt::Examples(n, sp) => if *n < 0 { c.diags.push(Diag::err("D004", *sp, "examples는 0 이상")) } else { examples = *n as usize },
            Stmt::Layer(_) | Stmt::Let(..) => {}
        }
    }
    for (k, (_, sp)) in &c.lets { if !c.used.contains(k) { c.diags.push(Diag::warn("W104", *sp, format!("목록 '{k}'를 정의하고 쓰지 않았다"))); } }
    if corpus.is_none() { c.diags.push(Diag::err("D002", Span { line: 1, col: 1, len: 1 }, "corpus 문이 없다: 어떤 말뭉치에 대한 질의인지 해시로 적는다")); }
    if !seen.contains_key("find") { c.diags.push(Diag::err("D002", Span { line: 1, col: 1, len: 1 }, "find 문이 없다")); }
    if let (Some(f), Some(sp)) = (&filter, seen.get("from")) {
        let (mut lo, mut hi) = (i64::MIN, i64::MAX); years(f, &mut lo, &mut hi);
        if lo > hi { c.diags.push(Diag::warn("W107", *sp, format!("발행년 조건이 모순이다: {lo} 이상 {hi} 이하인 해는 없다"))); }
        else { let n = schema.books.iter().filter(|b| keep(f, b)).count(); if n == 0 { c.diags.push(Diag::warn("W108", *sp, "이 조건에 드는 책이 말뭉치에 한 권도 없다")); } }
    }
    let ok = !c.diags.iter().any(|d| d.level == "error");
    let q = match (ok, corpus, filter, pat) { (true, Some((cp, sha)), Some(filter), Some(pat)) => Some(Query { name, corpus: cp, sha, layer, filter, pat, group, show, top, examples }), _ => None };
    (q, c.diags)
}
