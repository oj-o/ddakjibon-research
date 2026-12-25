//! C4. 말뭉치 질의 언어 dq: 구문 분석 -> 형 검사 -> (나무 걷기 | 컴파일) 실행.
pub mod syntax;
pub mod corpus;
pub mod check;
pub mod run;

use corpus::Schema;
use syntax::Diag;

/// 파일 하나를 구문 분석하고 검사한다. 진단은 rustc 꼴 글로.
pub fn front(_file: &str, src: &str, schema: &Schema) -> (Option<check::Query>, Vec<Diag>) {
    match syntax::parse(src) {
        Ok(stmts) => check::check(&stmts, schema, src),
        Err(d) => (None, vec![d]),
    }
}

/// 질의 파일에서 corpus 문만 미리 읽는다(말뭉치를 찾으려고).
pub fn corpus_of(src: &str) -> Option<(String, String)> {
    syntax::parse(src).ok()?.into_iter().find_map(|s| match s { syntax::Stmt::Corpus { path, sha, .. } => Some((path, sha)), _ => None })
}
