//! Where do mistakes surface with WGSL + wgpu? naga validates the shader when the module is created (run time).
use serde_json::json;
fn main() {
    let mut idesc = wgpu::InstanceDescriptor::new_without_display_handle(); idesc.backends = wgpu::Backends::VULKAN;
    let inst = wgpu::Instance::new(idesc);
    let ad = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN)).into_iter().find(|x| x.get_info().name.contains("NVIDIA")).unwrap();
    let (dev, _q) = pollster::block_on(ad.request_device(&Default::default())).unwrap();
    let cases = [
        ("i32 + u32 without a cast", "@group(0) @binding(0) var<storage, read_write> o: array<i32>;\n@compute @workgroup_size(1) fn main() { let a: i32 = 1; let b: u32 = 2u; o[0] = a + b; }"),
        ("write to a read-only buffer", "@group(0) @binding(0) var<storage, read> o: array<i32>;\n@compute @workgroup_size(1) fn main() { o[0] = 1; }"),
        ("f64 without enabling the feature", "@group(0) @binding(0) var<storage, read_write> o: array<f64>;\n@compute @workgroup_size(1) fn main() { o[0] = 1.0lf; }"),
        ("constant index out of bounds", "@group(0) @binding(0) var<storage, read_write> o: array<i32>;\n@compute @workgroup_size(1) fn main() { var a = array<i32, 4>(1, 2, 3, 4); o[0] = a[7]; }"),
        ("correct shader", "@group(0) @binding(0) var<storage, read_write> o: array<i32>;\n@compute @workgroup_size(1) fn main() { o[0] = 1; }"),
    ];
    let mut rows = vec![];
    for (name, src) in cases {
        let g = dev.push_error_scope(wgpu::ErrorFilter::Validation);
        let _m = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let e = pollster::block_on(g.pop());
        rows.push(json!({"case": name, "caught_at": if e.is_some() { "run time, shader module creation (naga)" } else { "not caught" }, "error": e.map(|x| x.to_string().lines().map(|l| l.trim()).filter(|l| !l.is_empty()).collect::<Vec<_>>().join(" | "))}));
    }
    println!("{}", serde_json::to_string_pretty(&rows).unwrap());
}
