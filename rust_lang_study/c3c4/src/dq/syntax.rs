//! 질의 언어 dq의 낱말 자르기와 구문 분석. 결과는 형이 붙지 않은 나무(AST)다.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Span { pub line: usize, pub col: usize, pub len: usize }

#[derive(Clone, Debug, PartialEq)]
pub enum Tok { Ident(String), Str(String), Int(i64), Sym(&'static str), End }

#[derive(Clone, Debug)]
pub struct Token { pub tok: Tok, pub sp: Span }

#[derive(Clone, Debug)]
pub struct Diag { pub level: &'static str, pub code: &'static str, pub sp: Span, pub msg: String, pub help: Option<String> }

impl Diag {
    pub fn err(code: &'static str, sp: Span, msg: impl Into<String>) -> Diag { Diag { level: "error", code, sp, msg: msg.into(), help: None } }
    pub fn warn(code: &'static str, sp: Span, msg: impl Into<String>) -> Diag { Diag { level: "warning", code, sp, msg: msg.into(), help: None } }
    pub fn note(code: &'static str, sp: Span, msg: impl Into<String>) -> Diag { Diag { level: "note", code, sp, msg: msg.into(), help: None } }
    pub fn help(mut self, h: impl Into<String>) -> Diag { self.help = Some(h.into()); self }
    /// rustc 꼴로 보인다.
    pub fn render(&self, file: &str, src: &str) -> String {
        let text = src.lines().nth(self.sp.line.saturating_sub(1)).unwrap_or("");
        let pad = " ".repeat(self.sp.line.to_string().len());
        let mut s = format!("{}[{}]: {}\n{pad}--> {}:{}:{}\n{pad} |\n{} | {}\n{pad} | {}{}", self.level, self.code, self.msg, file, self.sp.line, self.sp.col, self.sp.line, text,
            " ".repeat(text.chars().take(self.sp.col.saturating_sub(1)).map(width).sum()), "^".repeat(text.chars().skip(self.sp.col.saturating_sub(1)).take(self.sp.len.max(1)).map(width).sum::<usize>().max(1)));
        if let Some(h) = &self.help { s += &format!("\n{pad} = help: {h}"); }
        s
    }
}

/// 터미널에서 한글은 두 칸
fn width(c: char) -> usize { if ('\u{1100}'..='\u{11FF}').contains(&c) && !('\u{1100}'..='\u{115F}').contains(&c) { 0 } else if c > '\u{2E80}' { 2 } else { 1 } }

pub fn lex(src: &str) -> Result<Vec<Token>, Diag> {
    let mut out = Vec::new();
    for (ln, line) in src.lines().enumerate() {
        let cs: Vec<char> = line.chars().collect();
        let mut i = 0;
        while i < cs.len() {
            let c = cs[i];
            let sp = |len| Span { line: ln + 1, col: i + 1, len };
            if c == '#' { break; }
            if c.is_whitespace() { i += 1; continue; }
            if c == '"' {
                let mut s = String::new(); let mut j = i + 1;
                while j < cs.len() && cs[j] != '"' { if cs[j] == '\\' && j + 1 < cs.len() { j += 1; } s.push(cs[j]); j += 1; }
                if j >= cs.len() { return Err(Diag::err("D001", sp(cs.len() - i), "따옴표가 닫히지 않았다")); }
                out.push(Token { tok: Tok::Str(s), sp: sp(j + 1 - i) }); i = j + 1; continue;
            }
            if c.is_ascii_digit() || (c == '-' && cs.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                let mut j = i + 1; while j < cs.len() && cs[j].is_ascii_digit() { j += 1; }
                let s: String = cs[i..j].iter().collect();
                out.push(Token { tok: Tok::Int(s.parse().unwrap()), sp: sp(j - i) }); i = j; continue;
            }
            if c.is_ascii_alphabetic() || c == '_' {
                let mut j = i + 1; while j < cs.len() && (cs[j].is_ascii_alphanumeric() || cs[j] == '_') { j += 1; }
                out.push(Token { tok: Tok::Ident(cs[i..j].iter().collect()), sp: sp(j - i) }); i = j; continue;
            }
            let two: String = cs[i..(i + 2).min(cs.len())].iter().collect();
            let sym = ["!=", "<=", ">="].into_iter().find(|s| *s == two).or_else(|| ["=", "<", ">", "~", "(", ")", "[", "]", ","].into_iter().find(|s| s.starts_with(c)));
            match sym {
                Some(s) => { out.push(Token { tok: Tok::Sym(s), sp: sp(s.len()) }); i += s.len(); }
                None => return Err(Diag::err("D001", sp(1), format!("알 수 없는 글자 '{c}'"))),
            }
        }
    }
    let last = Span { line: src.lines().count().max(1), col: src.lines().last().map_or(1, |l| l.chars().count() + 1), len: 1 };
    out.push(Token { tok: Tok::End, sp: last });
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct Ident { pub s: String, pub sp: Span }

#[derive(Clone, Debug)]
pub enum Val { S(String), I(i64) }

#[derive(Clone, Debug)]
pub enum Expr {
    Cmp { f: Ident, op: &'static str, opsp: Span, v: Val, vsp: Span },
    In { f: Ident, vs: Vec<(Val, Span)> },
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Not(Box<Expr>),
}

#[derive(Clone, Debug)]
pub enum Item { Lit(String, Span), Var(Ident) }

#[derive(Clone, Debug)]
pub enum PatX {
    One(Item),
    Any(Vec<Item>, Span),
    Jamo(String, Span),
    Near(Box<PatX>, Box<PatX>, i64, Span),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Corpus { path: String, sha: String, sp: Span },
    Name(String, Span),
    Layer(Ident),
    Let(Ident, Vec<(String, Span)>),
    From(Expr, Span),
    Find(PatX, Span),
    Group(Vec<Ident>),
    Show(Vec<Ident>),
    Top(i64, Span),
    Examples(i64, Span),
}

pub struct Parser { t: Vec<Token>, i: usize }

impl Parser {
    fn peek(&self) -> &Token { &self.t[self.i] }
    fn next(&mut self) -> Token { let t = self.t[self.i].clone(); if self.i + 1 < self.t.len() { self.i += 1; } t }
    fn sym(&mut self, s: &'static str) -> Result<Span, Diag> {
        let t = self.next();
        if t.tok == Tok::Sym(s) { Ok(t.sp) } else { Err(Diag::err("D001", t.sp, format!("'{s}'가 와야 하는데 {} 이(가) 왔다", show(&t.tok)))) }
    }
    fn is_sym(&self, s: &str) -> bool { matches!(&self.peek().tok, Tok::Sym(x) if *x == s) }
    fn is_word(&self, s: &str) -> bool { matches!(&self.peek().tok, Tok::Ident(x) if x == s) }
    fn ident(&mut self) -> Result<Ident, Diag> {
        let t = self.next();
        match t.tok { Tok::Ident(s) => Ok(Ident { s, sp: t.sp }), o => Err(Diag::err("D001", t.sp, format!("이름이 와야 하는데 {} 이(가) 왔다", show(&o)))) }
    }
    fn string(&mut self) -> Result<(String, Span), Diag> {
        let t = self.next();
        match t.tok { Tok::Str(s) => Ok((s, t.sp)), o => Err(Diag::err("D001", t.sp, format!("문자열이 와야 하는데 {} 이(가) 왔다", show(&o)))) }
    }
    fn int(&mut self) -> Result<(i64, Span), Diag> {
        let t = self.next();
        match t.tok { Tok::Int(n) => Ok((n, t.sp)), o => Err(Diag::err("D001", t.sp, format!("정수가 와야 하는데 {} 이(가) 왔다", show(&o)))) }
    }
    fn names(&mut self) -> Result<Vec<Ident>, Diag> {
        let mut v = vec![self.ident()?];
        while self.is_sym(",") { self.next(); v.push(self.ident()?); }
        Ok(v)
    }
    fn value(&mut self) -> Result<(Val, Span), Diag> {
        let t = self.next();
        match t.tok { Tok::Str(s) => Ok((Val::S(s), t.sp)), Tok::Int(n) => Ok((Val::I(n), t.sp)), o => Err(Diag::err("D001", t.sp, format!("값(문자열이나 정수)이 와야 하는데 {} 이(가) 왔다", show(&o)))) }
    }
    fn expr(&mut self) -> Result<Expr, Diag> {
        let mut e = self.and()?;
        while self.is_word("or") { self.next(); e = Expr::Or(Box::new(e), Box::new(self.and()?)); }
        Ok(e)
    }
    fn and(&mut self) -> Result<Expr, Diag> {
        let mut e = self.not()?;
        while self.is_word("and") { self.next(); e = Expr::And(Box::new(e), Box::new(self.not()?)); }
        Ok(e)
    }
    fn not(&mut self) -> Result<Expr, Diag> {
        if self.is_word("not") { self.next(); return Ok(Expr::Not(Box::new(self.not()?))); }
        if self.is_sym("(") { self.next(); let e = self.expr()?; self.sym(")")?; return Ok(e); }
        let f = self.ident()?;
        if self.is_word("in") {
            self.next(); self.sym("[")?;
            let mut vs = vec![self.value()?];
            while self.is_sym(",") { self.next(); vs.push(self.value()?); }
            self.sym("]")?;
            return Ok(Expr::In { f, vs });
        }
        let t = self.next();
        let op = match t.tok { Tok::Sym(s) if ["=", "!=", "<", "<=", ">", ">=", "~"].contains(&s) => s, o => return Err(Diag::err("D001", t.sp, format!("비교 연산자(= != < <= > >= ~ in)가 와야 하는데 {} 이(가) 왔다", show(&o)))) };
        let (v, vsp) = self.value()?;
        Ok(Expr::Cmp { f, op, opsp: t.sp, v, vsp })
    }
    fn item(&mut self) -> Result<Item, Diag> {
        let t = self.next();
        match t.tok { Tok::Str(s) => Ok(Item::Lit(s, t.sp)), Tok::Ident(s) => Ok(Item::Var(Ident { s, sp: t.sp })), o => Err(Diag::err("D001", t.sp, format!("문자열이나 목록 이름이 와야 하는데 {} 이(가) 왔다", show(&o)))) }
    }
    fn pat(&mut self) -> Result<PatX, Diag> {
        let sp = self.peek().sp;
        if self.is_word("any") {
            self.next(); self.sym("(")?;
            let mut v = vec![self.item()?];
            while self.is_sym(",") { self.next(); v.push(self.item()?); }
            self.sym(")")?;
            return Ok(PatX::Any(v, sp));
        }
        if self.is_word("jamo") { self.next(); self.sym("(")?; let (s, ssp) = self.string()?; self.sym(")")?; return Ok(PatX::Jamo(s, ssp)); }
        if self.is_word("near") {
            self.next(); self.sym("(")?; let a = self.pat()?; self.sym(",")?; let b = self.pat()?; self.sym(",")?; let (n, _) = self.int()?; self.sym(")")?;
            return Ok(PatX::Near(Box::new(a), Box::new(b), n, sp));
        }
        Ok(PatX::One(self.item()?))
    }
    fn stmt(&mut self) -> Result<Stmt, Diag> {
        let kw = self.ident()?;
        Ok(match kw.s.as_str() {
            "corpus" => { let (path, sp) = self.string()?; let w = self.ident()?; if w.s != "sha256" { return Err(Diag::err("D001", w.sp, "corpus \"경로\" sha256 \"해시\" 꼴이어야 한다")); } let (sha, _) = self.string()?; Stmt::Corpus { path, sha, sp } }
            "name" => { let (s, sp) = self.string()?; Stmt::Name(s, sp) }
            "layer" => Stmt::Layer(self.ident()?),
            "let" => {
                let n = self.ident()?; self.sym("=")?; self.sym("[")?;
                let mut v = vec![self.string()?];
                while self.is_sym(",") { self.next(); v.push(self.string()?); }
                self.sym("]")?; Stmt::Let(n, v)
            }
            "from" => { let sp = self.peek().sp; Stmt::From(self.expr()?, sp) }
            "find" => { let sp = self.peek().sp; Stmt::Find(self.pat()?, sp) }
            "group" => Stmt::Group(self.names()?),
            "show" => Stmt::Show(self.names()?),
            "top" => { let (n, sp) = self.int()?; Stmt::Top(n, sp) }
            "examples" => { let (n, sp) = self.int()?; Stmt::Examples(n, sp) }
            _ => return Err(Diag::err("D002", kw.sp, format!("알 수 없는 문 '{}'", kw.s)).help("corpus, name, layer, let, from, find, group, show, top, examples")),
        })
    }
}

fn show(t: &Tok) -> String {
    match t { Tok::Ident(s) => format!("이름 '{s}'"), Tok::Str(s) => format!("문자열 \"{s}\""), Tok::Int(n) => format!("정수 {n}"), Tok::Sym(s) => format!("'{s}'"), Tok::End => "파일 끝".into() }
}

pub fn parse(src: &str) -> Result<Vec<Stmt>, Diag> {
    let mut p = Parser { t: lex(src)?, i: 0 };
    let mut out = Vec::new();
    while p.peek().tok != Tok::End { out.push(p.stmt()?); }
    Ok(out)
}
