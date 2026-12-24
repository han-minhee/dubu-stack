//! Minimal pure-Rust ONNX protobuf builder (`ModelProto` IR v9, opset 19) for dynamic NPU graphs.

fn push_varint(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        if val == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

fn push_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
    push_varint(out, ((field as u64) << 3) | (wire as u64));
}

fn push_field_varint(out: &mut Vec<u8>, field: u32, val: u64) {
    push_tag(out, field, 0);
    push_varint(out, val);
}

fn push_field_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(out, field, 2);
    push_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn push_field_str(out: &mut Vec<u8>, field: u32, s: &str) {
    push_field_bytes(out, field, s.as_bytes());
}

/// ONNX `TensorProto.DataType` enum subset.
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxElemType {
    Float32 = 1,
    Uint8 = 2,
    Int8 = 3,
    Uint16 = 4,
    Int16 = 5,
    Int64 = 7,
    Float16 = 10,
}

fn encode_value_info(name: &str, elem_type: OnnxElemType, dims: &[usize]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        push_field_varint(&mut dim, 1, d as u64);
        push_field_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_t = Vec::new();
    push_field_varint(&mut tensor_t, 1, elem_type as u64);
    push_field_bytes(&mut tensor_t, 2, &shape);

    let mut type_p = Vec::new();
    push_field_bytes(&mut type_p, 1, &tensor_t);

    let mut vi = Vec::new();
    push_field_str(&mut vi, 1, name);
    push_field_bytes(&mut vi, 2, &type_p);
    vi
}

fn encode_node(op_type: &str, inputs: &[&str], outputs: &[&str]) -> Vec<u8> {
    let mut node = Vec::new();
    for &inp in inputs {
        push_field_str(&mut node, 1, inp);
    }
    for &out in outputs {
        push_field_str(&mut node, 2, out);
    }
    push_field_str(&mut node, 4, op_type);
    node
}

fn encode_model(graph: &[u8], ir_version: u64, opset_version: u64) -> Vec<u8> {
    let mut opset = Vec::new();
    push_field_varint(&mut opset, 2, opset_version);

    let mut model = Vec::new();
    push_field_varint(&mut model, 1, ir_version);
    push_field_bytes(&mut model, 7, graph);
    push_field_bytes(&mut model, 8, &opset);
    model
}

/// Build an ONNX IR v9 / opset 19 graph computing `Y[m, n] = X[m, k] * W[k, n]` in `FLOAT16`
/// where both `X` and `W` are dynamic runtime inputs.
pub fn build_fp16_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let node = encode_node("MatMul", &["X", "W"], &["Y"]);
    let vi_x = encode_value_info("X", OnnxElemType::Float16, &[m, k]);
    let vi_w = encode_value_info("W", OnnxElemType::Float16, &[k, n]);
    let vi_y = encode_value_info("Y", OnnxElemType::Float16, &[m, n]);

    let mut graph = Vec::new();
    push_field_bytes(&mut graph, 1, &node);
    push_field_str(&mut graph, 2, "dubu_fp16_matmul");
    push_field_bytes(&mut graph, 11, &vi_x);
    push_field_bytes(&mut graph, 11, &vi_w);
    push_field_bytes(&mut graph, 12, &vi_y);
    encode_model(&graph, 9, 19)
}

/// Build an ONNX IR v9 / opset 19 graph computing two projections sharing input `X[m, k]`:
/// `Y0[m, n] = X[m, k] * W0[k, n]` and `Y1[m, n] = X[m, k] * W1[k, n]` in `FLOAT16`.
pub fn build_fp16_dual_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let n0 = encode_node("MatMul", &["X", "W0"], &["Y0"]);
    let n1 = encode_node("MatMul", &["X", "W1"], &["Y1"]);
    let vi_x = encode_value_info("X", OnnxElemType::Float16, &[m, k]);
    let vi_w0 = encode_value_info("W0", OnnxElemType::Float16, &[k, n]);
    let vi_w1 = encode_value_info("W1", OnnxElemType::Float16, &[k, n]);
    let vi_y0 = encode_value_info("Y0", OnnxElemType::Float16, &[m, n]);
    let vi_y1 = encode_value_info("Y1", OnnxElemType::Float16, &[m, n]);

    let mut graph = Vec::new();
    push_field_bytes(&mut graph, 1, &n0);
    push_field_bytes(&mut graph, 1, &n1);
    push_field_str(&mut graph, 2, "dubu_fp16_dual_matmul");
    push_field_bytes(&mut graph, 11, &vi_x);
    push_field_bytes(&mut graph, 11, &vi_w0);
    push_field_bytes(&mut graph, 11, &vi_w1);
    push_field_bytes(&mut graph, 12, &vi_y0);
    push_field_bytes(&mut graph, 12, &vi_y1);
    encode_model(&graph, 9, 19)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_fp16_matmul_proto_is_deterministic_and_well_formed() {
        let m1 = build_fp16_matmul_model(64, 128, 256);
        let m2 = build_fp16_matmul_model(64, 128, 256);
        assert_eq!(m1, m2);
        assert!(m1.windows(b"MatMul".len()).any(|w| w == b"MatMul"));
        assert!(
            m1.windows(b"dubu_fp16_matmul".len())
                .any(|w| w == b"dubu_fp16_matmul")
        );

        let dual = build_fp16_dual_matmul_model(64, 128, 256);
        assert!(dual.len() > m1.len());
        assert!(dual.windows(b"W1".len()).any(|w| w == b"W1"));
        assert!(dual.windows(b"Y1".len()).any(|w| w == b"Y1"));
    }
}
