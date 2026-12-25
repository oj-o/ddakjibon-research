//! C6 route 3: one kernel (many-pair Gotoh scores) as a WGSL compute shader run through wgpu on Vulkan.
//! WGSL is compiled at run time: naga parses and validates it, then writes SPIR-V for the Vulkan driver.
//! Usage: c6-wg DIR OUT.json   (DIR as c6-kern gotoh: meta.json {P, L}, A.u16, B.u16; the CUDA scores in DIR/../ are not needed)
use serde_json::json;
use std::time::Instant;
use wgpu::util::DeviceExt;

fn main() {
    let a: Vec<String> = std::env::args().collect(); let d = std::path::Path::new(&a[1]);
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(d.join("meta.json")).unwrap()).unwrap();
    let (p, l) = (meta["P"].as_u64().unwrap() as usize, meta["L"].as_u64().unwrap() as usize);
    let rd = |f: &str| -> Vec<u16> { std::fs::read(d.join(f)).unwrap().chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    let (av, bv) = (rd("A.u16"), rd("B.u16"));
    let inter = |x: &[u16]| { let mut y = vec![0u32; p * l]; for k in 0..p { for i in 0..l { y[i * p + k] = x[k * l + i] as u32 } } y };

    let t0 = Instant::now();
    let mut idesc = wgpu::InstanceDescriptor::new_without_display_handle(); idesc.backends = wgpu::Backends::VULKAN;
    let inst = wgpu::Instance::new(idesc);
    let adapters = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN));
    let names: Vec<String> = adapters.iter().map(|x| { let i = x.get_info(); format!("{} | {:?} | {:?} | driver {} {}", i.name, i.device_type, i.backend, i.driver, i.driver_info) }).collect();
    eprintln!("adapters: {names:#?}");
    let ad = adapters.into_iter().find(|x| x.get_info().name.contains("NVIDIA")).expect("no NVIDIA Vulkan adapter");
    let feats = ad.features();
    let mut limits = wgpu::Limits::default(); let al = ad.limits();
    limits.max_storage_buffer_binding_size = al.max_storage_buffer_binding_size; limits.max_buffer_size = al.max_buffer_size;
    let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor { label: None, required_features: wgpu::Features::empty(), required_limits: limits, ..Default::default() })).unwrap();
    let init_s = t0.elapsed().as_secs_f64();

    let t = Instant::now();
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("gotoh"), source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/gotoh.wgsl").into()) });
    let pipe = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let compile_s = t.elapsed().as_secs_f64();

    let prm: [u32; 2] = [p as u32, l as u32];
    let use_ = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let ub = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&prm), usage: wgpu::BufferUsages::UNIFORM });
    let ba = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&inter(&av)), usage: use_ });
    let bb = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&inter(&bv)), usage: use_ });
    let sz = ((l + 1) * p * 4) as u64;
    let bh = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: sz, usage: use_, mapped_at_creation: false });
    let bf = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: sz, usage: use_, mapped_at_creation: false });
    let bo = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (p * 4) as u64, usage: use_, mapped_at_creation: false });
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (p * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: ba.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: bb.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: bh.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 4, resource: bf.as_entire_binding() }, wgpu::BindGroupEntry { binding: 5, resource: bo.as_entire_binding() }] });
    dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    let mut times = vec![]; let mut scores: Vec<i32> = vec![];
    for _ in 0..3 {
        let t = Instant::now();
        let mut enc = dev.create_command_encoder(&Default::default());
        { let mut cp = enc.begin_compute_pass(&Default::default()); cp.set_pipeline(&pipe); cp.set_bind_group(0, &bg, &[]); cp.dispatch_workgroups(p.div_ceil(64) as u32, 1, 1); }
        enc.copy_buffer_to_buffer(&bo, 0, &rb, 0, (p * 4) as u64);
        q.submit([enc.finish()]);
        rb.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap()); dev.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        scores = bytemuck::cast_slice::<u8, i32>(&rb.slice(..).get_mapped_range().unwrap()).to_vec(); rb.unmap();
        times.push(t.elapsed().as_secs_f64());
    }
    let cells = (p * l * l) as f64; let best = times.iter().cloned().fold(f64::INFINITY, f64::min);
    let res = json!({"adapters": names, "init_seconds": init_s, "shader_compile_seconds": compile_s, "P": p, "L": l, "run_seconds": times, "ns_per_cell": best * 1e9 / cells,
                     "shader_f64": feats.contains(wgpu::Features::SHADER_F64), "shader_int64": feats.contains(wgpu::Features::SHADER_INT64), "shader_i16": feats.contains(wgpu::Features::SHADER_I16),
                     "subgroup": feats.contains(wgpu::Features::SUBGROUP), "scores": scores});
    eprintln!("wgpu gotoh P={p} L={l}: {:?} s, {:.4} ns/cell, f64 {}", times, best * 1e9 / cells, res["shader_f64"]);
    std::fs::write(&a[2], serde_json::to_string(&res).unwrap()).unwrap();
}
