// Moves WGSL checking to `cargo build`: naga parses and validates shaders/*.wgsl and writes SPIR-V (only to measure
// its size and the time). Without this step the same errors appear only when the program creates the shader module.
use std::time::Instant;
fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()); let mut log = String::new();
    for e in std::fs::read_dir("shaders").unwrap() {
        let p = e.unwrap().path(); if p.extension().map(|x| x != "wgsl").unwrap_or(true) { continue }
        let src = std::fs::read_to_string(&p).unwrap(); let t = Instant::now();
        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        let spv = naga::back::spv::write_vec(&m, &info, &naga::back::spv::Options::default(), None).unwrap();
        log += &format!("{} {:.4} {}\n", p.file_name().unwrap().to_string_lossy(), t.elapsed().as_secs_f64(), spv.len() * 4);
    }
    std::fs::write(out.join("naga_times.txt"), log).unwrap();
}
