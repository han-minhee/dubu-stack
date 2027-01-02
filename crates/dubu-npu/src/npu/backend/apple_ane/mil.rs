// ============================================================================
// Pure-Rust CoreML MLProgram (MILSpec v7 / CoreML6) Protobuf Builder
// ============================================================================

use super::{COREML_ARRAY_DTYPE_FLOAT16, MIL_DTYPE_BOOL, MIL_DTYPE_FLOAT16};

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

fn push_u64(out: &mut Vec<u8>, field: u32, val: u64) {
    push_tag(out, field, 0);
    push_varint(out, val);
}

fn push_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
    push_tag(out, field, 2);
    push_varint(out, data.len() as u64);
    out.extend_from_slice(data);
}

fn push_str(out: &mut Vec<u8>, field: u32, s: &str) {
    push_bytes(out, field, s.as_bytes());
}

fn encode_feature_desc_2d(name: &str, d0: usize, d1: usize, dtype: u64) -> Vec<u8> {
    let mut arr = Vec::new();
    push_u64(&mut arr, 1, d0 as u64);
    push_u64(&mut arr, 1, d1 as u64);
    push_u64(&mut arr, 2, dtype);

    let mut ftype = Vec::new();
    push_bytes(&mut ftype, 5, &arr); // FeatureType.multiArrayType = 5

    let mut fdesc = Vec::new();
    push_str(&mut fdesc, 1, name);
    push_bytes(&mut fdesc, 3, &ftype); // FeatureDescription.type = 3
    fdesc
}

fn encode_mil_tensor_type(mil_dtype: u64, dims: &[usize]) -> Vec<u8> {
    let mut tt = Vec::new();
    push_u64(&mut tt, 1, mil_dtype);
    push_u64(&mut tt, 2, dims.len() as u64);
    for &d in dims {
        let mut cd = Vec::new();
        push_u64(&mut cd, 1, d as u64); // ConstantDimension.size = 1
        let mut dim = Vec::new();
        push_bytes(&mut dim, 1, &cd); // Dimension.constant = 1
        push_bytes(&mut tt, 3, &dim); // TensorType.dimensions = 3
    }
    let mut vt = Vec::new();
    push_bytes(&mut vt, 1, &tt); // ValueType.tensorType = 1
    vt
}

fn encode_named_value_type(name: &str, mil_dtype: u64, dims: &[usize]) -> Vec<u8> {
    let vt = encode_mil_tensor_type(mil_dtype, dims);
    let mut nvt = Vec::new();
    push_str(&mut nvt, 1, name);
    push_bytes(&mut nvt, 2, &vt);
    nvt
}

fn encode_name_arg(key: &str, sym: &str) -> Vec<u8> {
    let mut bind = Vec::new();
    push_str(&mut bind, 1, sym); // Binding.name = 1
    let mut arg = Vec::new();
    push_bytes(&mut arg, 1, &bind); // Argument.arguments = 1
    let mut entry = Vec::new();
    push_str(&mut entry, 1, key);
    push_bytes(&mut entry, 2, &arg);
    entry
}

fn encode_bool_const_arg(key: &str, val: bool) -> Vec<u8> {
    let mut bools = Vec::new();
    push_u64(&mut bools, 1, u64::from(val)); // RepeatedBooleans.values = 1
    let mut tv = Vec::new();
    push_bytes(&mut tv, 3, &bools); // TensorValue.booleans = 3
    let vt = encode_mil_tensor_type(MIL_DTYPE_BOOL, &[]);
    let mut imm = Vec::new();
    push_bytes(&mut imm, 1, &tv); // ImmediateValue.tensor = 1
    let mut val_msg = Vec::new();
    push_bytes(&mut val_msg, 2, &vt); // Value.type = 2
    push_bytes(&mut val_msg, 3, &imm); // Value.immediateValue = 3
    let mut bind = Vec::new();
    push_bytes(&mut bind, 2, &val_msg); // Binding.value = 2
    let mut arg = Vec::new();
    push_bytes(&mut arg, 1, &bind);
    let mut entry = Vec::new();
    push_str(&mut entry, 1, key);
    push_bytes(&mut entry, 2, &arg);
    entry
}

fn encode_matmul_op(x_name: &str, w_name: &str, y_name: &str, m: usize, n: usize) -> Vec<u8> {
    let mut op = Vec::new();
    push_str(&mut op, 1, "matmul");
    push_bytes(&mut op, 2, &encode_name_arg("x", x_name));
    push_bytes(&mut op, 2, &encode_name_arg("y", w_name));
    push_bytes(&mut op, 2, &encode_bool_const_arg("transpose_x", false));
    push_bytes(&mut op, 2, &encode_bool_const_arg("transpose_y", false));
    push_bytes(
        &mut op,
        3,
        &encode_named_value_type(y_name, MIL_DTYPE_FLOAT16, &[m, n]),
    );
    op
}

/// Build a CoreML `MLProgram` (`specificationVersion = 7`, `CoreML6` MIL opset) `.mlmodel`
/// computing `Y[m, n] = X[m, k] * W[k, n]` in native `FLOAT16` with dynamic runtime weights.
pub fn build_coreml_fp16_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let op = encode_matmul_op("X", "W", "Y", m, n);

    let mut blk = Vec::new();
    push_str(&mut blk, 2, "Y");
    push_bytes(&mut blk, 3, &op);

    let mut bspec = Vec::new();
    push_str(&mut bspec, 1, "CoreML6");
    push_bytes(&mut bspec, 2, &blk);

    let mut func = Vec::new();
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("X", MIL_DTYPE_FLOAT16, &[m, k]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_str(&mut func, 2, "CoreML6");
    push_bytes(&mut func, 3, &bspec);

    let mut fentry = Vec::new();
    push_str(&mut fentry, 1, "main");
    push_bytes(&mut fentry, 2, &func);

    let mut prog = Vec::new();
    push_u64(&mut prog, 1, 1);
    push_bytes(&mut prog, 2, &fentry);

    let mut desc = Vec::new();
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("X", m, k, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );

    let mut model = Vec::new();
    push_u64(&mut model, 1, 7); // specificationVersion = 7 (FP16 multiarray I/O)
    push_bytes(&mut model, 2, &desc);
    push_bytes(&mut model, 502, &prog); // mlProgram = 502
    model
}

/// Build a CoreML `MLProgram` (`specificationVersion = 7`, `CoreML6` MIL opset) `.mlmodel`
/// computing dual shared-input FP16 projections: `Y0 = X * W0` and `Y1 = X * W1`.
pub fn build_coreml_fp16_dual_matmul_model(m: usize, k: usize, n: usize) -> Vec<u8> {
    let op0 = encode_matmul_op("X", "W0", "Y0", m, n);
    let op1 = encode_matmul_op("X", "W1", "Y1", m, n);

    let mut blk = Vec::new();
    push_str(&mut blk, 2, "Y0");
    push_str(&mut blk, 2, "Y1");
    push_bytes(&mut blk, 3, &op0);
    push_bytes(&mut blk, 3, &op1);

    let mut bspec = Vec::new();
    push_str(&mut bspec, 1, "CoreML6");
    push_bytes(&mut bspec, 2, &blk);

    let mut func = Vec::new();
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("X", MIL_DTYPE_FLOAT16, &[m, k]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W0", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_bytes(
        &mut func,
        1,
        &encode_named_value_type("W1", MIL_DTYPE_FLOAT16, &[k, n]),
    );
    push_str(&mut func, 2, "CoreML6");
    push_bytes(&mut func, 3, &bspec);

    let mut fentry = Vec::new();
    push_str(&mut fentry, 1, "main");
    push_bytes(&mut fentry, 2, &func);

    let mut prog = Vec::new();
    push_u64(&mut prog, 1, 1);
    push_bytes(&mut prog, 2, &fentry);

    let mut desc = Vec::new();
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("X", m, k, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W0", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        1,
        &encode_feature_desc_2d("W1", k, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y0", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );
    push_bytes(
        &mut desc,
        10,
        &encode_feature_desc_2d("Y1", m, n, COREML_ARRAY_DTYPE_FLOAT16),
    );

    let mut model = Vec::new();
    push_u64(&mut model, 1, 7);
    push_bytes(&mut model, 2, &desc);
    push_bytes(&mut model, 502, &prog);
    model
}
