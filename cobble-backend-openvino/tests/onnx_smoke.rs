//! Proves the whole in-memory ONNX path in one place: prost-encoded protobuf
//! -> Core::read_model_from_buffer -> compile (CPU, f32) -> infer with a
//! dynamic sequence dimension -> hand-checked result.
//!
//! Requires the OpenVINO runtime on LD_LIBRARY_PATH (source env.sh).

use cobble_backend_openvino::infer::{get_f32, set_f32};
use cobble_backend_openvino::onnx::builder::{encode, Dim, GraphBuilder};
use cobble_backend_openvino::session::{compile_f32, effective_precision, make_core};

#[test]
fn matmul_add_via_memory_buffer() {
    // Y[S,3] = X[S,4] x W[4,3] + B[3], S dynamic.
    let mut g = GraphBuilder::new();
    g.input_f32("X", &[Dim::Sym("S"), Dim::Fixed(4)]);
    g.output_f32("Y", &[Dim::Sym("S"), Dim::Fixed(3)]);
    #[rustfmt::skip]
    g.init_f32("W", &[4, 3], &[
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0,
        1.0, 1.0, 1.0,
    ]);
    g.init_f32("B", &[3], &[10.0, 20.0, 30.0]);
    g.op("MatMul", &["X", "W"], "XW");
    g.op("Add", &["XW", "B"], "Y");
    let bytes = encode(&g.build("smoke"));

    let mut core = make_core().expect("OpenVINO runtime not found");
    let model = core
        .read_model_from_buffer(&bytes, None)
        .expect("ONNX frontend rejected in-memory model");
    let mut compiled = compile_f32(&mut core, &model).expect("compile");
    assert_eq!(effective_precision(&compiled).unwrap(), "f32");

    let mut request = compiled.create_infer_request().expect("infer request");

    // S = 2
    let x = [
        1.0f32, 2.0, 3.0, 4.0, // row 0
        5.0, 6.0, 7.0, 8.0, // row 1
    ];
    set_f32(&mut request, "X", &[2, 4], &x).unwrap();
    request.infer().unwrap();
    let (shape, y) = get_f32(&request, "Y").unwrap();
    assert_eq!(shape, vec![2, 3]);
    // row0: [1+4+10, 2+4+20, 3+4+30]; row1: [5+8+10, 6+8+20, 7+8+30]
    assert_eq!(y, vec![15.0, 26.0, 37.0, 23.0, 34.0, 45.0]);

    // Same compiled model, different dynamic S = 1: no recompilation needed.
    set_f32(&mut request, "X", &[1, 4], &[1.0, 1.0, 1.0, 1.0]).unwrap();
    request.infer().unwrap();
    let (shape, y) = get_f32(&request, "Y").unwrap();
    assert_eq!(shape, vec![1, 3]);
    assert_eq!(y, vec![12.0, 22.0, 32.0]);
}
