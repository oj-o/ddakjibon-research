// Compiles kernels/c6.cu with nvcc into (1) a cubin for sm_120 (SASS, loaded as is) and (2) PTX (JIT by the driver).
// nvcc 13.5 writes PTX ISA 9.5; this driver (CUDA 13.2) JIT-compiles up to 9.2, so a second copy with the
// declared version lowered is kept as well. Compile times go to OUT_DIR/nvcc_times.txt.
use std::{env, path::PathBuf, process::Command, time::Instant};
fn main() {
    println!("cargo:rerun-if-changed=kernels/c6.cu");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("C6_NVCC").unwrap_or("/usr/local/cuda/bin/nvcc".into());
    let mut log = String::new();
    // c6_nofma.cubin: the same source with -fmad=false (nvcc contracts a*b+c into FMA by default; rustc does not)
    for (flag, file, fmad) in [("-cubin", "c6.cubin", "true"), ("-ptx", "c6.ptx", "true"), ("-cubin", "c6_nofma.cubin", "false")] {
        let t = Instant::now();
        let st = Command::new(&nvcc).args([flag, "-O3", "-arch=sm_120", &format!("-fmad={fmad}"), "-o"]).arg(out.join(file)).arg("kernels/c6.cu").status().expect("nvcc");
        assert!(st.success(), "nvcc failed");
        log += &format!("{file} {:.3}\n", t.elapsed().as_secs_f64());
    }
    let ptx = std::fs::read_to_string(out.join("c6.ptx")).unwrap();
    std::fs::write(out.join("c6_92.ptx"), ptx.lines().map(|l| if l.starts_with(".version 9.") { ".version 9.2" } else { l }).collect::<Vec<_>>().join("\n") + "\n").unwrap();
    std::fs::write(out.join("nvcc_times.txt"), log).unwrap();
}
