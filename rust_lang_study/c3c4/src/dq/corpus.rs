//! 말뭉치(data/rl/c4_corpus.jsonl)와 그 요약(스키마). 스키마만 있으면 본문 없이 질의를 검사할 수 있다.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Book {
    pub id: String,
    pub title: String,
    pub year: i64,
    pub publisher: String,
    pub series: String,
    #[serde(rename = "type")]
    pub typ: String,
    pub kin: String,
    #[serde(default, skip_serializing)]
    pub kept: String,
    #[serde(default, skip_serializing)]
    pub plain: String,
    #[serde(default, skip_serializing)]
    pub key: String,
}

#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Schema {
    pub path: String,
    pub sha256: String,
    pub books: Vec<Book>,
    /// 층위별로 한 번이라도 나오는 글자(음절은 그대로, 자모로 풀면 나오는 자모는 jamo_ 쪽)
    pub alphabet: BTreeMap<String, String>,
    pub jamo_alphabet: BTreeMap<String, String>,
}

pub fn sha256_file(path: &str) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

pub fn sha256_bytes(b: &[u8]) -> String { format!("{:x}", Sha256::digest(b)) }

pub fn load(path: &str) -> std::io::Result<Vec<Book>> {
    let text = std::fs::read_to_string(path)?;
    Ok(text.lines().filter(|l| !l.trim().is_empty()).map(|l| serde_json::from_str(l).expect("corpus line")).collect())
}

pub fn layer<'a>(b: &'a Book, name: &str) -> &'a str {
    match name { "kept" => &b.kept, "plain" => &b.plain, "key" => &b.key, _ => unreachable!("layer checked") }
}

pub fn schema(path: &str, sha: &str, books: &[Book]) -> Schema {
    let mut alphabet = BTreeMap::new();
    let mut jamo_alphabet = BTreeMap::new();
    for l in ["kept", "plain", "key"] {
        let mut a: BTreeSet<char> = BTreeSet::new();
        for b in books { a.extend(layer(b, l).chars()); }
        let mut j: BTreeSet<char> = BTreeSet::new();
        for &c in &a { j.extend(crate::hangul::decompose(&c.to_string()).0.chars()); }
        alphabet.insert(l.to_string(), a.into_iter().collect());
        jamo_alphabet.insert(l.to_string(), j.into_iter().collect());
    }
    let meta = books.iter().map(|b| Book { kept: String::new(), plain: String::new(), key: String::new(), ..b.clone() }).collect();
    Schema { path: path.into(), sha256: sha.into(), books: meta, alphabet, jamo_alphabet }
}
