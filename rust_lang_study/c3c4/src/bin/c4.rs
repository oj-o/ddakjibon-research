//! C4 실행.
//!   c4 schema <corpus.jsonl> <schema.json>         말뭉치 요약(검사용)
//!   c4 check <q.dq> [schema.json]                  구문·형 검사만(본문을 읽지 않음)
//!   c4 run <q.dq> [walk|compiled]                   질의 파일 하나로 결과(JSON)를 낸다
//!   c4 bench <out.json> <q.dq>...                   두 엔진의 결과가 같은지, 시간(부수)
use rl_c3c4::dq::{self, corpus, run};
use serde_json::json;
use std::time::Instant;

fn die(m: &str) -> ! { eprintln!("{m}"); std::process::exit(2) }

fn report(file: &str, src: &str, diags: &[dq::syntax::Diag]) -> bool {
    for d in diags { println!("{}\n", d.render(file, src)); }
    let e = diags.iter().filter(|d| d.level == "error").count();
    let w = diags.iter().filter(|d| d.level == "warning").count();
    println!("{file}: 오류 {e}, 경고 {w}, 알림 {}", diags.len() - e - w);
    e == 0
}

fn load_for(src: &str) -> (Vec<corpus::Book>, corpus::Schema) {
    let (path, _) = dq::corpus_of(src).unwrap_or_else(|| die("corpus 문이 없거나 구문 오류"));
    let sha = corpus::sha256_file(&path).unwrap_or_else(|e| die(&format!("{path}: {e}")));
    let books = corpus::load(&path).unwrap();
    let schema = corpus::schema(&path, &sha, &books);
    (books, schema)
}

fn median(mut v: Vec<f64>) -> f64 { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("schema") => {
            let sha = corpus::sha256_file(&a[2]).unwrap();
            let books = corpus::load(&a[2]).unwrap();
            std::fs::write(&a[3], serde_json::to_string(&corpus::schema(&a[2], &sha, &books)).unwrap()).unwrap();
        }
        Some("check") => {
            let src = std::fs::read_to_string(&a[2]).unwrap();
            let t = Instant::now();
            let schema: corpus::Schema = match a.get(3) { Some(p) => serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap(), None => load_for(&src).1 };
            let t_schema = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (_, d) = dq::front(&a[2], &src, &schema);
            let t_check = t.elapsed().as_secs_f64();
            let ok = report(&a[2], &src, &d);
            eprintln!("schema {t_schema:.4}s, parse+check {:.6}s", t_check);
            std::process::exit(if ok { 0 } else { 1 });
        }
        Some("run") => {
            let src = std::fs::read_to_string(&a[2]).unwrap();
            let (books, schema) = load_for(&src);
            let (q, d) = dq::front(&a[2], &src, &schema);
            if d.iter().any(|x| x.level != "note") { for x in &d { eprintln!("{}\n", x.render(&a[2], &src)); } }
            let Some(q) = q else { die("검사를 통과하지 못해 실행하지 않는다") };
            let qsha = corpus::sha256_bytes(src.as_bytes());
            let per: Vec<_> = match a.get(3).map(String::as_str).unwrap_or("compiled") {
                "walk" => books.iter().map(|b| run::walk_book(&q, b)).collect(),
                _ => { let c = run::compile(&q); books.iter().map(|b| run::compiled_book(&c, &q, b)).collect() }
            };
            let v = run::result(&q, &books, &per, &qsha);
            println!("{}", serde_json::to_string(&v).unwrap());
            eprint!("{}", run::table(&q, &v));
        }
        Some("bench") => {
            let mut rows = Vec::new();
            let first = std::fs::read_to_string(&a[3]).unwrap();
            let t = Instant::now();
            let (books, schema) = load_for(&first);
            let t_load = t.elapsed().as_secs_f64();
            for f in &a[3..] {
                let src = std::fs::read_to_string(f).unwrap();
                let t = Instant::now();
                let (q, d) = dq::front(f, &src, &schema);
                let t_front = t.elapsed().as_secs_f64();
                let q = q.unwrap_or_else(|| die(&format!("{f}: 검사 실패")));
                let qsha = corpus::sha256_bytes(src.as_bytes());
                let (mut tw, mut tc, mut tcomp) = (Vec::new(), Vec::new(), Vec::new());
                let (mut vw, mut vc) = (None, None);
                for _ in 0..5 {
                    let t = Instant::now(); let per: Vec<_> = books.iter().map(|b| run::walk_book(&q, b)).collect(); tw.push(t.elapsed().as_secs_f64()); vw = Some(run::result(&q, &books, &per, &qsha));
                    let t = Instant::now(); let c = run::compile(&q); tcomp.push(t.elapsed().as_secs_f64()); let per: Vec<_> = books.iter().map(|b| run::compiled_book(&c, &q, b)).collect(); tc.push(t.elapsed().as_secs_f64()); vc = Some(run::result(&q, &books, &per, &qsha));
                }
                let (vw, vc) = (vw.unwrap(), vc.unwrap());
                let same = serde_json::to_string(&vw).unwrap() == serde_json::to_string(&vc).unwrap();
                eprintln!("{f}: same {same}, walk {:.3}s, compiled {:.3}s", median(tw.clone()), median(tc.clone()));
                rows.push(json!({"file": f, "name": q.name, "same": same, "walk_s": median(tw), "compiled_s": median(tc), "compile_step_s": median(tcomp), "front_s": t_front,
                                 "diagnostics": d.iter().map(|x| format!("{}[{}] {}", x.level, x.code, x.msg)).collect::<Vec<_>>(), "matches": vc["matches"]}));
            }
            std::fs::write(&a[2], serde_json::to_string_pretty(&json!({"load_s": t_load, "books": books.len(), "queries": rows})).unwrap()).unwrap();
        }
        _ => die("c4 schema|check|run|bench …"),
    }
}
