//! C1: the character-reading output (data/dh/people.jsonl) as strict Rust types.
//! Level 1 (parse time, serde): field names, required fields, closed categories (enums), string bounds.
//! Level 2 (link time): names resolved to PersonId; a tie whose ends are not in the same book's list cannot be built.
//! Level 3 (invariants): cross-field rules the prompt stated (one or two central characters, couples of opposite sex, ...).

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

macro_rules! bounded_text {
    ($name:ident, $field:literal, $min:expr, $max:expr) => {
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(try_from = "String")]
        pub struct $name(pub String);
        impl TryFrom<String> for $name {
            type Error = String;
            fn try_from(s: String) -> Result<Self, String> {
                let n = s.chars().count();
                if s.trim().is_empty() {
                    return Err(format!("{}_empty: `{}`이 비었다", $field, $field));
                }
                if s.trim() != s {
                    return Err(format!("{}_untrimmed: `{}` 앞뒤에 빈칸이 있다: {:?}", $field, $field, s));
                }
                if n < $min || n > $max {
                    return Err(format!("{}_length: `{}`의 길이 {}자가 {}~{}자 밖이다: {:?}", $field, $field, n, $min, $max, s));
                }
                Ok($name(s))
            }
        }
    };
}

bounded_text!(Name, "name", 1, 16);
bounded_text!(Who, "who", 1, 40);
bounded_text!(Quote, "quote", 1, 90);
bounded_text!(What, "what", 1, 40);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Model {
    #[serde(rename = "gemma")]
    Gemma,
    #[serde(rename = "qwen")]
    Qwen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Status {
    #[serde(rename = "ok")]
    Ok,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Sex {
    #[serde(rename = "남")]
    Man,
    #[serde(rename = "여")]
    Woman,
    #[serde(rename = "알 수 없음")]
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    #[serde(rename = "중심인물")]
    Centre,
    #[serde(rename = "돕는 편")]
    Helper,
    #[serde(rename = "해치는 편")]
    Harmer,
    #[serde(rename = "양쪽 다 아님")]
    Neither,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TieKind {
    #[serde(rename = "어버이와 자식")]
    ParentChild,
    #[serde(rename = "부부")]
    Spouses,
    #[serde(rename = "첩과 남편")]
    Concubine,
    #[serde(rename = "동기간")]
    Siblings,
    #[serde(rename = "정혼·연인")]
    Betrothed,
    #[serde(rename = "친척")]
    Kin,
    #[serde(rename = "주인과 하인")]
    MasterServant,
    #[serde(rename = "군신")]
    RulerSubject,
    #[serde(rename = "상관과 부하")]
    SuperiorSubordinate,
    #[serde(rename = "스승과 제자")]
    TeacherPupil,
    #[serde(rename = "벗")]
    Friends,
    #[serde(rename = "도움")]
    Help,
    #[serde(rename = "해침")]
    Harm,
    #[serde(rename = "전쟁 상대")]
    Enemy,
    #[serde(rename = "기타")]
    Other,
}

/// What the tie says about the two people's sexes. Exhaustive on purpose: adding a TieKind does not compile until it is decided here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SexRule {
    Opposite,
    Any,
}

pub fn sex_rule(k: TieKind) -> SexRule {
    use TieKind::*;
    match k {
        Spouses | Concubine | Betrothed => SexRule::Opposite,
        ParentChild | Siblings | Kin | MasterServant | RulerSubject | SuperiorSubordinate | TeacherPupil | Friends | Help | Harm | Enemy | Other => SexRule::Any,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Person {
    pub name: Name,
    pub who: Who,
    pub sex: Sex,
    pub side: Side,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tie {
    pub a: Name,
    pub b: Name,
    pub quote: Quote,
    pub what: What,
    pub tie: TieKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Vec<Person>")]
pub struct People(pub Vec<Person>);
impl TryFrom<Vec<Person>> for People {
    type Error = String;
    fn try_from(v: Vec<Person>) -> Result<Self, String> {
        if v.is_empty() || v.len() > 12 {
            return Err(format!("people_count: 인물 수 {}명이 1~12명 밖이다", v.len()));
        }
        Ok(People(v))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Vec<Tie>")]
pub struct Ties(pub Vec<Tie>);
impl TryFrom<Vec<Tie>> for Ties {
    type Error = String;
    fn try_from(v: Vec<Tie>) -> Result<Self, String> {
        if v.len() > 18 {
            return Err(format!("ties_count: 관계 수 {}개가 18개를 넘는다", v.len()));
        }
        Ok(Ties(v))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub people: People,
    pub ties: Ties,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub model: Model,
    pub doc: String,
    pub attempt: u8,
    pub share_read: f64,
    pub output: Output,
    pub status: Status,
    pub seconds: f64,
}

// ---------- level 2 and 3 ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct PersonId(pub usize);

/// A tie that passed name resolution: its ends are people of the same book. Only `link` can make one.
#[derive(Debug, Clone, Serialize)]
pub struct LinkedTie {
    pub a: PersonId,
    pub b: PersonId,
    pub kind: TieKind,
    pub tie_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum Kind {
    // level 1
    Parse,
    // level 2
    DuplicateName,
    TargetMissing,
    SelfTie,
    // level 3
    NoCentre,
    TooManyCentres,
    SexConflict,
    DuplicateTie,
    QuoteNotFound,
}

impl Kind {
    pub fn level(self) -> u8 {
        match self {
            Kind::Parse => 1,
            Kind::DuplicateName | Kind::TargetMissing | Kind::SelfTie => 2,
            Kind::NoCentre | Kind::TooManyCentres | Kind::SexConflict | Kind::DuplicateTie | Kind::QuoteNotFound => 3,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub enum Item {
    Book,
    Person(usize),
    Tie(usize),
}

#[derive(Debug, Clone, Serialize)]
pub struct Violation {
    pub kind: Kind,
    pub item: Item,
    pub detail: String,
}

pub struct Linked {
    pub ties: Vec<LinkedTie>,
    pub violations: Vec<Violation>,
}

/// Name resolution and invariants. `quote_found[i]` says whether tie i's quote was found in the book (dh_people_analyze.found).
pub fn link(out: &Output, quote_found: &[bool]) -> Linked {
    let people = &out.people.0;
    let mut v = vec![];
    let mut ids: HashMap<&str, PersonId> = HashMap::new();
    for (i, p) in people.iter().enumerate() {
        if let Some(prev) = ids.get(p.name.0.as_str()) {
            v.push(Violation { kind: Kind::DuplicateName, item: Item::Person(i), detail: format!("`{}`이 {}번째와 {}번째에 두 번 나온다", p.name.0, prev.0 + 1, i + 1) });
        } else {
            ids.insert(&p.name.0, PersonId(i));
        }
    }
    let centres = people.iter().filter(|p| p.side == Side::Centre).count();
    if centres == 0 {
        v.push(Violation { kind: Kind::NoCentre, item: Item::Book, detail: "중심인물이 없다".into() });
    } else if centres > 2 {
        v.push(Violation { kind: Kind::TooManyCentres, item: Item::Book, detail: format!("중심인물이 {centres}명이다(한두 명이어야 한다)") });
    }
    let mut linked = vec![];
    let mut seen: HashMap<(usize, usize, TieKind), usize> = HashMap::new();
    for (i, t) in out.ties.0.iter().enumerate() {
        if !quote_found.get(i).copied().unwrap_or(true) {
            v.push(Violation { kind: Kind::QuoteNotFound, item: Item::Tie(i), detail: format!("인용 {:?}을 본문에서 찾지 못했다", t.quote.0) });
        }
        if t.a == t.b {
            v.push(Violation { kind: Kind::SelfTie, item: Item::Tie(i), detail: format!("a와 b가 같다: `{}`", t.a.0) });
            continue;
        }
        let (a, b) = (ids.get(t.a.0.as_str()), ids.get(t.b.0.as_str()));
        let (Some(&a), Some(&b)) = (a, b) else {
            let miss: Vec<&str> = [(&t.a, a), (&t.b, b)].iter().filter(|(_, x)| x.is_none()).map(|(n, _)| n.0.as_str()).collect();
            v.push(Violation { kind: Kind::TargetMissing, item: Item::Tie(i), detail: format!("인물 목록에 없는 이름: {}", miss.join(", ")) });
            continue;
        };
        let key = (a.0.min(b.0), a.0.max(b.0), t.tie);
        if let Some(&j) = seen.get(&key) {
            v.push(Violation { kind: Kind::DuplicateTie, item: Item::Tie(i), detail: format!("{}번째 관계와 같은 두 사람·같은 종류", j + 1) });
        } else {
            seen.insert(key, i);
        }
        if sex_rule(t.tie) == SexRule::Opposite {
            let (sa, sb) = (people[a.0].sex, people[b.0].sex);
            if sa == sb && sa != Sex::Unknown {
                v.push(Violation { kind: Kind::SexConflict, item: Item::Tie(i), detail: format!("{:?}인데 두 사람 모두 {:?}", t.tie, sa) });
            }
        }
        linked.push(LinkedTie { a, b, kind: t.tie, tie_index: i });
    }
    Linked { ties: linked, violations: v }
}

/// Map a serde error message to a short kind name (our TryFrom messages start with `kind:`).
pub fn parse_kind(msg: &str) -> String {
    if let Some((k, _)) = msg.split_once(": ")
        && !k.contains(' ')
        && k.contains('_')
    {
        return k.to_string();
    }
    if msg.starts_with("unknown variant") {
        return "enum".into();
    }
    if msg.starts_with("unknown field") {
        return "unknown_field".into();
    }
    if msg.starts_with("missing field") {
        return "missing_field".into();
    }
    if msg.starts_with("invalid type") {
        return "wrong_type".into();
    }
    "other".into()
}

pub type Counts = BTreeMap<String, usize>;
