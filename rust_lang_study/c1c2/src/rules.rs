//! C2: a small rule language for keyword classification rules (ch_people.py ROLE, KIN_HARM, own()).
//! parse -> check (errors) -> analyse (warnings: dead, redundant, order-dependent alternatives) -> emit Python regex -> evaluate.

use std::collections::BTreeMap;
use std::fmt::Write as _;

// ---------- AST ----------

#[derive(Clone, Debug, PartialEq)]
pub enum Ctx {
    End,
    Lit(Vec<char>),
}

#[derive(Clone, Debug)]
pub struct Alt {
    pub opt_prefix: Option<(char, char)>,
    pub not_after: Option<char>,
    pub lit: Vec<char>,
    pub then: Option<Vec<Ctx>>,
    pub line: usize,
    pub col: usize,
}

#[derive(Clone, Debug)]
pub struct Rule {
    pub name: String,
    pub alts: Vec<Alt>,
    pub line: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Raw,
    Strip(String),
}

#[derive(Clone, Debug)]
pub struct Strip {
    pub name: String,
    pub ending: char,
    pub line: usize,
}

#[derive(Clone, Debug)]
pub struct RuleSet {
    pub name: String,
    pub input: Input,
    pub default: Option<String>,
    pub rules: Vec<Rule>,
    pub line: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub strips: Vec<Strip>,
    pub sets: Vec<RuleSet>,
}

// ---------- diagnostics ----------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Error,
    Warning,
    Note,
}

#[derive(Clone, Debug)]
pub struct Diag {
    pub sev: Severity,
    pub code: &'static str,
    pub msg: String,
    pub line: usize,
    pub col: usize,
    pub width: usize,
    pub help: Option<String>,
}

impl Diag {
    fn err(code: &'static str, msg: String, line: usize, col: usize, width: usize, help: Option<String>) -> Diag {
        Diag { sev: Severity::Error, code, msg, line, col, width, help }
    }
    pub fn render(&self, file: &str, src: &str) -> String {
        let label = match self.sev {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        };
        let mut s = format!("{label}[{}]: {}\n --> {file}:{}:{}\n", self.code, self.msg, self.line, self.col);
        if let Some(text) = src.lines().nth(self.line.saturating_sub(1)) {
            let pad = " ".repeat(self.line.to_string().len());
            let _ = writeln!(s, "{pad} |");
            let _ = writeln!(s, "{} | {}", self.line, text);
            // CJK characters take two columns in a terminal
            let lead: usize = text.chars().take(self.col.saturating_sub(1)).map(cw).sum();
            let under: usize = text.chars().skip(self.col.saturating_sub(1)).take(self.width.max(1)).map(cw).sum();
            let _ = writeln!(s, "{pad} | {}{}", " ".repeat(lead), "^".repeat(under.max(1)));
        }
        if let Some(h) = &self.help {
            let _ = writeln!(s, "  = help: {h}");
        }
        s
    }
}

fn cw(c: char) -> usize {
    if ('\u{1100}'..='\u{11ff}').contains(&c) || ('\u{2e80}'..='\u{a4cf}').contains(&c) || ('\u{ac00}'..='\u{d7a3}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c) || ('\u{ff00}'..='\u{ff60}').contains(&c) || c == '·' {
        if c == '·' { 1 } else { 2 }
    } else {
        1
    }
}

// ---------- parser ----------

type Pos = (char, usize, usize); // char, line, col (1-based)

struct Cur<'a> {
    s: &'a [Pos],
    i: usize,
}

impl Cur<'_> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).map(|p| p.0)
    }
    fn at(&self) -> (usize, usize) {
        self.s.get(self.i).map(|p| (p.1, p.2)).unwrap_or_else(|| self.s.last().map(|p| (p.1, p.2 + 1)).unwrap_or((0, 0)))
    }
    fn ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_whitespace()) {
            self.i += 1
        }
    }
    fn word(&mut self) -> String {
        let mut w = String::new();
        while let Some(c) = self.peek() {
            if c.is_whitespace() || "|{}\"".contains(c) {
                break;
            }
            w.push(c);
            self.i += 1;
        }
        w
    }
    fn quoted(&mut self) -> Result<Vec<char>, Diag> {
        let (l, c) = self.at();
        self.i += 1; // opening quote
        let mut v = vec![];
        loop {
            match self.peek() {
                None => return Err(Diag::err("R004", "닫는 따옴표가 없다".into(), l, c, 1, Some("문자열은 \"...\"로 닫는다".into()))),
                Some('"') => {
                    self.i += 1;
                    return Ok(v);
                }
                Some(ch) => {
                    v.push(ch);
                    self.i += 1
                }
            }
        }
    }
}

fn parse_alt(cur: &mut Cur, errs: &mut Vec<Diag>) -> Option<Alt> {
    cur.ws();
    let (line, col) = cur.at();
    let mut alt = Alt { opt_prefix: None, not_after: None, lit: vec![], then: None, line, col };
    let mut stage = 0; // 0 before lit, 1 lit, 2 after then
    loop {
        match cur.peek() {
            None | Some('|') => break,
            Some(c) if c.is_whitespace() => {
                // a space inside an alternative ends it only if what follows is '|' or the end
                let save = cur.i;
                cur.ws();
                if matches!(cur.peek(), None | Some('|')) {
                    break;
                }
                let (l, c2) = cur.at();
                errs.push(Diag::err("R005", "대안 안에 빈칸이 있다".into(), l, c2, 1, Some("빈칸을 글자로 쓰려면 \" \"처럼 따옴표 안에 쓴다".into())));
                cur.i = save + 1;
                return None;
            }
            Some('{') => {
                let (l, c) = cur.at();
                cur.i += 1;
                let kw = cur.word();
                cur.ws();
                match kw.as_str() {
                    "opt" => {
                        let r = cur.word();
                        let ch: Vec<char> = r.chars().collect();
                        if ch.len() != 3 || ch[1] != '-' || ch[0] > ch[2] {
                            errs.push(Diag::err("R006", format!("`{{opt}}` 뒤의 범위 `{r}`를 읽을 수 없다"), l, c, kw.chars().count() + 2, Some("예: {opt 가-힣}".into())));
                            return None;
                        }
                        if stage != 0 || alt.not_after.is_some() {
                            errs.push(Diag::err("R007", "`{opt}`는 대안의 맨 앞에만 쓸 수 있다".into(), l, c, 5, None));
                            return None;
                        }
                        alt.opt_prefix = Some((ch[0], ch[2]));
                    }
                    "not" => {
                        let r: Vec<char> = cur.word().chars().collect();
                        if r.len() != 1 {
                            errs.push(Diag::err("R006", "`{not X}`의 X는 한 글자여야 한다".into(), l, c, 5, None));
                            return None;
                        }
                        if stage != 0 {
                            errs.push(Diag::err("R007", "`{not}`는 글자열 앞에 쓴다".into(), l, c, 5, None));
                            return None;
                        }
                        alt.not_after = Some(r[0]);
                    }
                    "then" => {
                        if stage != 1 {
                            errs.push(Diag::err("R007", "`{then}`는 글자열 뒤에 쓴다".into(), l, c, 6, None));
                            return None;
                        }
                        let mut items = vec![];
                        loop {
                            cur.ws();
                            match cur.peek() {
                                Some('"') => match cur.quoted() {
                                    Ok(v) => items.push(Ctx::Lit(v)),
                                    Err(e) => {
                                        errs.push(e);
                                        return None;
                                    }
                                },
                                Some('$') => {
                                    cur.i += 1;
                                    items.push(Ctx::End)
                                }
                                Some(_) => {
                                    let w = cur.word();
                                    if w.is_empty() {
                                        let (l2, c2) = cur.at();
                                        errs.push(Diag::err("R008", "`{then}` 안에 빈 항목이 있다".into(), l2, c2, 1, None));
                                        return None;
                                    }
                                    items.push(Ctx::Lit(w.chars().collect()))
                                }
                                None => {
                                    errs.push(Diag::err("R003", "`{`를 닫는 `}`가 없다".into(), l, c, 1, None));
                                    return None;
                                }
                            }
                            cur.ws();
                            match cur.peek() {
                                Some('|') => cur.i += 1,
                                Some('}') => break,
                                _ => {
                                    errs.push(Diag::err("R003", "`{`를 닫는 `}`가 없다".into(), l, c, 1, None));
                                    return None;
                                }
                            }
                        }
                        alt.then = Some(items);
                        stage = 2;
                    }
                    other => {
                        errs.push(Diag::err("R009", format!("모르는 지시어 `{{{other}}}`"), l, c, other.chars().count() + 1, Some("쓸 수 있는 것: {opt a-b}, {not X}, {then a|b|$|\" \"}".into())));
                        return None;
                    }
                }
                cur.ws();
                if cur.peek() != Some('}') {
                    errs.push(Diag::err("R003", "`{`를 닫는 `}`가 없다".into(), l, c, 1, None));
                    return None;
                }
                cur.i += 1;
            }
            Some('}') => {
                let (l, c) = cur.at();
                errs.push(Diag::err("R003", "여는 `{` 없이 `}`가 나왔다".into(), l, c, 1, None));
                return None;
            }
            Some(c) => {
                if stage == 2 {
                    let (l, c2) = cur.at();
                    errs.push(Diag::err("R007", "`{then}` 뒤에 글자가 더 있다".into(), l, c2, 1, None));
                    return None;
                }
                if c == '"' {
                    match cur.quoted() {
                        Ok(v) => alt.lit.extend(v),
                        Err(e) => {
                            errs.push(e);
                            return None;
                        }
                    }
                } else {
                    alt.lit.extend(cur.word().chars());
                }
                stage = 1;
            }
        }
    }
    if alt.lit.is_empty() {
        errs.push(Diag::err("R010", "빈 대안이다(글자열이 없다)".into(), line, col, 1, Some("`| |`나 줄 끝의 `|`를 지운다".into())));
        return None;
    }
    Some(alt)
}

/// Parse and check a rule file. Returns the program and all error diagnostics (empty when it compiles).
pub fn parse(src: &str) -> (Program, Vec<Diag>) {
    let mut prog = Program::default();
    let mut errs = vec![];
    let lines: Vec<&str> = src.lines().collect();
    let mut cur_set: Option<RuleSet> = None;
    // gather logical statements: a rule line plus its continuation lines beginning with '|'
    let mut k = 0;
    while k < lines.len() {
        let ln = k + 1;
        let raw = lines[k];
        let t = raw.trim_start();
        let indent = raw.chars().count() - t.chars().count();
        k += 1;
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let toks: Vec<&str> = t.split_whitespace().collect();
        if toks[0] == "strip" {
            // strip NAME = drop-token-ending "X"
            let ok = toks.len() == 5 && toks[2] == "=" && toks[3] == "drop-token-ending" && toks[4].starts_with('"') && toks[4].ends_with('"') && toks[4].chars().count() == 3;
            if !ok {
                errs.push(Diag::err("R001", "strip 문을 읽을 수 없다".into(), ln, indent + 1, t.chars().count(), Some("형식: strip 이름 = drop-token-ending \"의\"".into())));
                continue;
            }
            if prog.strips.iter().any(|s| s.name == toks[1]) {
                errs.push(Diag::err("R002", format!("strip `{}`가 두 번 정의되었다", toks[1]), ln, indent + 7, toks[1].chars().count(), None));
            }
            prog.strips.push(Strip { name: toks[1].into(), ending: toks[4].chars().nth(1).unwrap(), line: ln });
            continue;
        }
        if toks[0] == "set" {
            if let Some(s) = cur_set.take() {
                errs.push(Diag::err("R011", format!("규칙 묶음 `{}`가 `end` 없이 끝났다", s.name), s.line, 1, 3, Some("다음 `set` 앞에 `end`를 쓴다".into())));
                prog.sets.push(s);
            }
            // set NAME from SRC default "V"|none
            let rest = t;
            let parts: Vec<&str> = rest.splitn(6, char::is_whitespace).filter(|x| !x.is_empty()).collect();
            if parts.len() < 6 || parts[2] != "from" || parts[4] != "default" {
                errs.push(Diag::err("R001", "set 문을 읽을 수 없다".into(), ln, indent + 1, t.chars().count(), Some("형식: set 이름 from raw|strip이름 default \"값\"|none".into())));
                continue;
            }
            let src_name = parts[3];
            let input = if src_name == "raw" {
                Input::Raw
            } else if prog.strips.iter().any(|s| s.name == src_name) {
                Input::Strip(src_name.into())
            } else {
                let col = raw.find(&format!(" {src_name} ")).map(|b| raw[..b].chars().count() + 2).unwrap_or(1);
                let known: Vec<String> = prog.strips.iter().map(|s| s.name.clone()).collect();
                errs.push(Diag::err("R012", format!("입력 `{src_name}`을 모른다"), ln, col, src_name.chars().count(), Some(format!("`raw`나 앞에서 정의한 strip({})을 쓴다", known.join(", ")))));
                Input::Raw
            };
            let d = parts[5].trim();
            let default = if d == "none" {
                None
            } else if d.starts_with('"') && d.ends_with('"') && d.chars().count() >= 2 {
                Some(d[1..d.len() - 1].to_string())
            } else {
                errs.push(Diag::err("R001", format!("default 값 `{d}`를 읽을 수 없다"), ln, indent + 1, t.chars().count(), Some("\"값\"이나 none".into())));
                None
            };
            if prog.sets.iter().any(|s| s.name == parts[1]) {
                errs.push(Diag::err("R002", format!("규칙 묶음 `{}`가 두 번 정의되었다", parts[1]), ln, indent + 5, parts[1].chars().count(), None));
            }
            cur_set = Some(RuleSet { name: parts[1].into(), input, default, rules: vec![], line: ln });
            continue;
        }
        if toks[0] == "end" && toks.len() == 1 {
            match cur_set.take() {
                Some(s) => {
                    if s.rules.is_empty() {
                        errs.push(Diag::err("R013", format!("규칙 묶음 `{}`에 규칙이 없다", s.name), s.line, 1, 3, None));
                    }
                    prog.sets.push(s)
                }
                None => errs.push(Diag::err("R011", "`set` 없이 `end`가 나왔다".into(), ln, indent + 1, 3, None)),
            }
            continue;
        }
        if t.starts_with('"') {
            // "CAT" = alts, continuation lines start with '|'
            let mut body: Vec<Pos> = raw.chars().enumerate().map(|(i, c)| (c, ln, i + 1)).collect();
            while k < lines.len() && lines[k].trim_start().starts_with('|') {
                body.push((' ', k + 1, 0));
                body.extend(lines[k].chars().enumerate().map(|(i, c)| (c, k + 1, i + 1)));
                k += 1;
            }
            let mut cur = Cur { s: &body, i: indent };
            let (nl, nc) = cur.at();
            let name = match cur.quoted() {
                Ok(v) => v.into_iter().collect::<String>(),
                Err(e) => {
                    errs.push(e);
                    continue;
                }
            };
            cur.ws();
            if cur.peek() != Some('=') {
                let (l, c) = cur.at();
                errs.push(Diag::err("R014", format!("범주 \"{name}\" 뒤에 `=`가 없다"), l, c, 1, None));
                continue;
            }
            cur.i += 1;
            let mut alts = vec![];
            loop {
                if let Some(a) = parse_alt(&mut cur, &mut errs) {
                    alts.push(a)
                } else {
                    // skip to next '|'
                    while !matches!(cur.peek(), None | Some('|')) {
                        cur.i += 1
                    }
                }
                cur.ws();
                match cur.peek() {
                    Some('|') => cur.i += 1,
                    None => break,
                    _ => {}
                }
            }
            match cur_set.as_mut() {
                None => errs.push(Diag::err("R015", format!("범주 \"{name}\"가 `set ... end` 밖에 있다"), nl, nc, name.chars().count() + 2, None)),
                Some(s) => {
                    if let Some(prev) = s.rules.iter().find(|r| r.name == name) {
                        errs.push(Diag::err("R002", format!("범주 \"{name}\"가 같은 묶음에 두 번 있다(처음은 {}째 줄)", prev.line), nl, nc, name.chars().count() + 2, Some("처음 걸린 범주가 이기므로 둘째 정의는 영원히 쓰이지 않는다. 하나로 합친다".into())));
                    }
                    if s.default.as_deref() == Some(name.as_str()) {
                        errs.push(Diag::err("R016", format!("범주 \"{name}\"가 default 값과 같다"), nl, nc, name.chars().count() + 2, Some("걸린 것과 아무것도 안 걸린 것을 구별할 수 없다".into())));
                    }
                    s.rules.push(Rule { name, alts, line: nl })
                }
            }
            continue;
        }
        if t.starts_with('|') {
            errs.push(Diag::err("R017", "이어 쓰는 줄(`|`) 앞에 범주가 없다".into(), ln, indent + 1, 1, None));
            continue;
        }
        errs.push(Diag::err("R001", format!("문장을 읽을 수 없다: `{}`", toks[0]), ln, indent + 1, toks[0].chars().count(), Some("strip, set, \"범주\" = ..., end 가운데 하나로 시작한다".into())));
    }
    if let Some(s) = cur_set.take() {
        errs.push(Diag::err("R011", format!("규칙 묶음 `{}`가 `end` 없이 파일이 끝났다", s.name), s.line, 1, 3, None));
        prog.sets.push(s);
    }
    (prog, errs)
}

// ---------- emit Python regex (round-trip check) ----------

fn esc(c: char) -> String {
    if ".^$*+?{}[]\\|()".contains(c) { format!("\\{c}") } else { c.to_string() }
}

pub fn emit_alt(a: &Alt) -> String {
    let mut s = String::new();
    if let Some((x, y)) = a.opt_prefix {
        let _ = write!(s, "[{x}-{y}]?");
    }
    if let Some(c) = a.not_after {
        let _ = write!(s, "(?<!{})", esc(c));
    }
    for &c in &a.lit {
        s.push_str(&esc(c));
    }
    if let Some(t) = &a.then {
        let items: Vec<String> = t.iter().map(|c| match c {
            Ctx::End => "$".to_string(),
            Ctx::Lit(v) => v.iter().map(|&c| esc(c)).collect(),
        }).collect();
        let _ = write!(s, "(?:{})", items.join("|"));
    }
    s
}

pub fn emit_rule(r: &Rule) -> String {
    r.alts.iter().map(emit_alt).collect::<Vec<_>>().join("|")
}

pub fn emit_strip(s: &Strip) -> String {
    format!("\\S+{}(?=\\s|$)", esc(s.ending))
}

// ---------- evaluation (same semantics as Python re.search / re.sub) ----------

/// Python's str \s: Unicode White_Space plus U+001C..U+001F.
pub fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// re.sub(r"\S+X(?=\s|$)", " ", s): every run of non-space characters of length >= 2 that ends with X becomes " ".
pub fn apply_strip(s: &str, ending: char) -> String {
    let ch: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < ch.len() {
        if py_space(ch[i]) {
            out.push(ch[i]);
            i += 1;
            continue;
        }
        let j = (i..ch.len()).find(|&j| py_space(ch[j])).unwrap_or(ch.len());
        if j - i >= 2 && ch[j - 1] == ending {
            out.push(' ');
        } else {
            out.extend(&ch[i..j]);
        }
        i = j;
    }
    out
}

/// All (start, end) char spans where the alternative matches (lit span only).
pub fn alt_spans(a: &Alt, s: &[char]) -> Vec<(usize, usize)> {
    let n = a.lit.len();
    let mut v = vec![];
    if n == 0 || s.len() < n {
        return v;
    }
    for i in 0..=s.len() - n {
        if s[i..i + n] != a.lit[..] {
            continue;
        }
        if let Some(c) = a.not_after
            && i > 0
            && s[i - 1] == c
        {
            continue;
        }
        if let Some(t) = &a.then {
            let e = i + n;
            let ok = t.iter().any(|c| match c {
                Ctx::End => e == s.len() || (e + 1 == s.len() && s[e] == '\n'),
                Ctx::Lit(l) => s.len() >= e + l.len() && s[e..e + l.len()] == l[..],
            });
            if !ok {
                continue;
            }
        }
        v.push((i, i + n));
    }
    v
}

pub struct Eval {
    pub input: Vec<char>,
    /// per rule: per alternative: spans
    pub hits: Vec<Vec<Vec<(usize, usize)>>>,
}

impl Eval {
    pub fn matched(&self) -> Vec<usize> {
        (0..self.hits.len()).filter(|&r| self.hits[r].iter().any(|h| !h.is_empty())).collect()
    }
    pub fn first(&self, order: &[usize]) -> Option<usize> {
        order.iter().copied().find(|&r| self.hits[r].iter().any(|h| !h.is_empty()))
    }
}

pub fn input_for(p: &Program, set: &RuleSet, raw: &str) -> String {
    match &set.input {
        Input::Raw => raw.to_string(),
        Input::Strip(n) => {
            let s = p.strips.iter().find(|s| &s.name == n).unwrap();
            apply_strip(raw, s.ending)
        }
    }
}

pub fn eval(p: &Program, set: &RuleSet, raw: &str) -> Eval {
    let input: Vec<char> = input_for(p, set, raw).chars().collect();
    let hits = set.rules.iter().map(|r| r.alts.iter().map(|a| alt_spans(a, &input)).collect()).collect();
    Eval { input, hits }
}

/// The classification: name of the first matching rule in file order, or the default.
pub fn classify(p: &Program, set: &RuleSet, raw: &str) -> Option<String> {
    let e = eval(p, set, raw);
    let order: Vec<usize> = (0..set.rules.len()).collect();
    match e.first(&order) {
        Some(r) => Some(set.rules[r].name.clone()),
        None => set.default.clone(),
    }
}

// ---------- static analysis ----------

/// Does every string that contains a match of `b` also contain a match of `a`? Sound (never says yes wrongly), not complete.
pub fn implies(b: &Alt, a: &Alt) -> bool {
    let variants: Vec<(Vec<char>, bool)> = match &b.then {
        None => vec![(b.lit.clone(), false)],
        Some(t) => t.iter().map(|c| match c {
            Ctx::End => (b.lit.clone(), true),
            Ctx::Lit(l) => ([b.lit.clone(), l.clone()].concat(), false),
        }).collect(),
    };
    variants.iter().all(|(w, known_end)| {
        let n = a.lit.len();
        if w.len() < n {
            return false;
        }
        (0..=w.len() - n).any(|s| {
            if w[s..s + n] != a.lit[..] {
                return false;
            }
            if let Some(c) = a.not_after {
                let ok = if s > 0 { w[s - 1] != c } else { b.not_after == Some(c) };
                if !ok {
                    return false;
                }
            }
            if let Some(t) = &a.then {
                let e = s + n;
                let ok = t.iter().any(|c| match c {
                    Ctx::End => e == w.len() && *known_end,
                    Ctx::Lit(l) => w.len() >= e + l.len() && w[e..e + l.len()] == l[..],
                });
                if !ok {
                    return false;
                }
            }
            true
        })
    })
}

/// Longest k>0 with suffix(x,k) == prefix(y,k), k < len(x) and k < len(y): x and y can share characters in one short string.
pub fn fuse(x: &[char], y: &[char]) -> Option<usize> {
    (1..x.len().min(y.len())).rev().find(|&k| x[x.len() - k..] == y[..k])
}

fn contains(hay: &[char], needle: &[char]) -> bool {
    needle.len() <= hay.len() && hay.windows(needle.len()).any(|w| w == needle)
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct Finding {
    pub set: String,
    pub kind: &'static str,
    pub code: &'static str,
    pub rule: String,
    pub alt: String,
    pub other_rule: String,
    pub other_alt: String,
    pub witness: String,
    pub line: usize,
    pub col: usize,
    pub message: String,
    #[serde(skip)]
    pub idx: (usize, usize, usize, usize), // rule, alt, other rule, other alt
}

pub fn lit(a: &Alt) -> String {
    a.lit.iter().collect()
}

pub fn analyse(p: &Program) -> Vec<Finding> {
    let mut f = vec![];
    for set in &p.sets {
        let alts: Vec<(usize, usize, &Alt)> = set.rules.iter().enumerate().flat_map(|(r, rule)| rule.alts.iter().enumerate().map(move |(k, a)| (r, k, a))).collect();
        let mk = |kind, code, r: usize, k: usize, a: &Alt, r2: usize, k2: usize, a2: &Alt, witness: String, message: String| Finding {
            set: set.name.clone(), kind, code, rule: set.rules[r].name.clone(), alt: emit_alt(a), other_rule: set.rules[r2].name.clone(), other_alt: emit_alt(a2), witness, line: a.line, col: a.col, message, idx: (r, k, r2, k2),
        };
        for &(r, k, b) in &alts {
            if let Some((x, y)) = b.opt_prefix {
                f.push(mk("vacuous_prefix", "W006", r, k, b, r, k, b, lit(b), format!("`{{opt {x}-{y}}}`는 아무 효과가 없다: 찾기(search)에서는 앞 글자가 있든 없든 `{}`만 있으면 걸린다", lit(b))));
            }
            if let (Some(t), Input::Strip(sn)) = (&b.then, &set.input) {
                let e = p.strips.iter().find(|s| &s.name == sn).map(|s| s.ending);
                for c in t {
                    if let (Ctx::Lit(l), Some(e)) = (c, e)
                        && l.last() == Some(&e)
                    {
                        f.push(mk("narrowed_by_strip", "W007", r, k, b, r, k, b, format!("{}{}", lit(b), l.iter().collect::<String>()), format!("뒤 조건 `{}`는 strip `{sn}`이 '…{e}' 덩어리를 지운 뒤에 보므로, `{}{}` 뒤에 빈칸이나 끝이 오면 걸리지 않는다", l.iter().collect::<String>(), lit(b), l.iter().collect::<String>())));
                    }
                }
            }
            for &(r2, k2, a) in &alts {
                if (r2, k2) == (r, k) {
                    continue;
                }
                let earlier = (r2, k2) < (r, k);
                if r2 == r {
                    if earlier && emit_alt(a) == emit_alt(b) {
                        f.push(mk("duplicate", "W001", r, k, b, r2, k2, a, lit(b), "같은 범주 안에 같은 대안이 두 번 있다".into()));
                    } else if implies(b, a) && !(implies(a, b) && !earlier) {
                        f.push(mk("redundant", "W002", r, k, b, r2, k2, a, lit(b), format!("`{}`에 걸리는 글은 모두 같은 범주의 `{}`에도 걸린다: 지워도 결과가 같다", emit_alt(b), emit_alt(a))));
                    }
                } else if r2 < r {
                    if implies(b, a) {
                        f.push(mk("dead", "W003", r, k, b, r2, k2, a, lit(b), format!("`{}`(\"{}\")는 영원히 판정을 내지 못한다: 이것에 걸리는 글은 모두 앞 범주 \"{}\"의 `{}`에 먼저 걸린다", emit_alt(b), set.rules[r].name, set.rules[r2].name, emit_alt(a))));
                    } else if implies(a, b) {
                        // a (earlier) always comes with b (later): a is an exception carved out of b by order
                        f.push(mk("exception_by_order", "W005", r2, k2, a, r, k, b, lit(a), format!("앞 범주 \"{}\"의 `{}`에 걸리는 글은 모두 뒤 범주 \"{}\"의 `{}`에도 걸린다: 순서가 바뀌면 모두 뒤 범주로 간다", set.rules[r2].name, emit_alt(a), set.rules[r].name, emit_alt(b))));
                    } else if contains(&b.lit, &a.lit) || contains(&a.lit, &b.lit) {
                        // one literal sits inside the other, but a context condition keeps it from always firing
                        let (inner, outer) = if contains(&b.lit, &a.lit) { (a, b) } else { (b, a) };
                        f.push(mk("conditional_overlap", "W008", r2, k2, a, r, k, b, lit(outer), format!("`{}`는 `{}` 안에 들어 있지만 앞뒤 조건 때문에 늘 함께 걸리지는 않는다: 어떤 앞뒤 글자에서는 앞 범주 \"{}\"가 이기고 어떤 데서는 뒤 범주 \"{}\"가 이긴다", emit_alt(inner), emit_alt(outer), set.rules[r2].name, set.rules[r].name)));
                    } else if let Some(kk) = fuse(&a.lit, &b.lit) {
                        let w: String = a.lit.iter().chain(b.lit[kk..].iter()).collect();
                        f.push(mk("fusion", "N001", r2, k2, a, r, k, b, w.clone(), format!("`{}`와 `{}`는 글자를 나눠 가질 수 있다(예: `{w}`)", lit(a), lit(b))));
                    } else if let Some(kk) = fuse(&b.lit, &a.lit) {
                        let w: String = b.lit.iter().chain(a.lit[kk..].iter()).collect();
                        f.push(mk("fusion", "N001", r2, k2, a, r, k, b, w.clone(), format!("`{}`와 `{}`는 글자를 나눠 가질 수 있다(예: `{w}`)", lit(b), lit(a))));
                    }
                }
            }
        }
        for (r, rule) in set.rules.iter().enumerate() {
            let dead: Vec<usize> = f.iter().filter(|x| x.set == set.name && x.kind == "dead" && x.idx.0 == r).map(|x| x.idx.1).collect();
            if !rule.alts.is_empty() && (0..rule.alts.len()).all(|k| dead.contains(&k)) {
                let a = &rule.alts[0];
                f.push(mk("dead_rule", "W004", r, 0, a, r, 0, a, String::new(), format!("범주 \"{}\" 전체가 쓰이지 않는다: 모든 대안이 앞 범주에 가려진다", rule.name)));
            }
        }
    }
    f
}

pub fn finding_diag(x: &Finding) -> Diag {
    let sev = if x.code.starts_with('W') { Severity::Warning } else { Severity::Note };
    let width = x.alt.chars().count().min(12);
    Diag { sev, code: x.code, msg: x.message.clone(), line: x.line, col: x.col, width, help: None }
}

pub fn summary(f: &[Finding]) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for x in f {
        *m.entry(format!("{}:{}", x.set, x.kind)).or_insert(0) += 1;
    }
    m
}
