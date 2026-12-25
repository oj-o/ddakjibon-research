//! Where does candle catch common mistakes? Each case runs and reports the error (or none) as JSON.
//! Shapes and dtypes are run-time values in candle, so all of these pass `cargo build`.
use candle_core::{DType, Device, Tensor};
use serde_json::json;
fn main() {
    let dev = Device::new_cuda(0).unwrap(); let mut rows = vec![];
    let mut case = |name: &str, r: candle_core::Result<Tensor>| { let e = r.err().map(|e| e.to_string().lines().next().unwrap_or("").to_string()); rows.push(json!({"case": name, "caught_at": if e.is_some() { "run time (Err)" } else { "not caught" }, "error": e})); };
    let a = Tensor::zeros((4, 384), DType::F32, &dev).unwrap(); let w = Tensor::zeros((384, 1152), DType::F32, &dev).unwrap();
    case("matmul with transposed weight forgotten (4x384 by 1152x384)", a.matmul(&w.t().unwrap()));
    case("add f32 and u32", a.add(&Tensor::zeros((4, 384), DType::U32, &dev).unwrap()));
    case("narrow past the end (head split 6 heads x 70)", a.narrow(1, 0, 420));
    case("reshape to wrong element count", a.reshape((4, 6, 63)));
    case("softmax over wrong axis (valid shape: not an error)", candle_nn::ops::softmax(&a, 0));
    case("index_select with f32 indices", a.index_select(&Tensor::zeros(2, DType::F32, &dev).unwrap(), 0));
    let i = Tensor::new(&[0u32, 9999], &dev).unwrap();
    case("embedding index out of range (9999 of 4 rows)", a.index_select(&i, 0).and_then(|t| t.to_vec2::<f32>().map(|_| t)));
    println!("{}", serde_json::to_string_pretty(&rows).unwrap());
}
