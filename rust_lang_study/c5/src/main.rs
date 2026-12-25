//! Native driver: c5 KIND IN.blob OUT.blob [REPS]. KIND: gboot | fitch | flat | fpprobe. Prints the median seconds of the
//! kernel call (blob in memory, no file time) to stderr as "seconds=<median> runs=<reps>".
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let kind = match a[1].as_str() { "gboot" => 1, "fitch" => 2, "flat" => 3, "fpprobe" => 4, k => panic!("unknown kernel {k}") };
    let inp = std::fs::read(&a[2]).unwrap(); let reps: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1);
    let mut times = Vec::new(); let mut out = Vec::new();
    for _ in 0..reps { let t = std::time::Instant::now(); out = c5k::run(kind, &inp); times.push(t.elapsed().as_secs_f64()); }
    times.sort_by(|x, y| x.partial_cmp(y).unwrap());
    std::fs::write(&a[3], &out).unwrap();
    eprintln!("seconds={} runs={}", times[times.len() / 2], reps);
}
