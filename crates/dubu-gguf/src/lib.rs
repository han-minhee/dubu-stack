pub mod imatrix;
pub mod reader;
pub mod types;
pub mod writer;

pub use imatrix::ImatrixFile;
pub use reader::{FileTensorRegion, GgufFile, MappedTensorView};
pub use types::{GgmlType, GgufError, GgufMetadata, GgufTensorInfo, GgufValue, Result};
pub use writer::GgufWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::{DType, dequantize_row, quantize_q4_k_row};

    #[test]
    fn gguf_write_and_mmap_read_roundtrip() {
        let mut weights = Vec::new();
        for i in 0..512 {
            weights.push(((i as f32) * 0.03).sin());
        }
        let raw_q4k = quantize_q4_k_row(&weights).unwrap();

        let path = std::env::temp_dir().join("dubu_gguf_roundtrip_test.gguf");
        let mut writer = GgufWriter::new();
        writer.add_kv("general.architecture", GgufValue::String("llama".into()));
        writer.add_kv("llama.block_count", GgufValue::U32(2));
        writer.add_kv(
            "tokenizer.ggml.tokens",
            GgufValue::Array(vec![
                GgufValue::String("<unk>".into()),
                GgufValue::String("hello".into()),
            ]),
        );
        writer.add_tensor(
            "blk.0.attn_q.weight",
            vec![256, 2],
            GgmlType::Q4_K,
            &raw_q4k,
        );
        writer.write_to(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.metadata.get_str("general.architecture"), Some("llama"));
        assert_eq!(gguf.metadata.get_u32("llama.block_count"), Some(2));
        assert_eq!(
            gguf.metadata
                .get_str_array("tokenizer.ggml.tokens")
                .unwrap(),
            vec!["<unk>", "hello"]
        );

        let info = gguf.tensor_info("blk.0.attn_q.weight").unwrap();
        assert_eq!(info.matrix_shape().unwrap(), (2, 256));
        let bytes = gguf.tensor_bytes("blk.0.attn_q.weight").unwrap();
        assert_eq!(bytes, raw_q4k.as_slice());

        let mut dec = vec![0.0f32; 256];
        dequantize_row(DType::Q4_K, &bytes[..144], &mut dec).unwrap();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn gguf_3d_experts_and_array_metadata() {
        let mut slice0 = Vec::new();
        let mut slice1 = Vec::new();
        for i in 0..256 {
            slice0.push((i as f32) * 0.01);
            slice1.push(-(i as f32) * 0.01);
        }
        let q0 = quantize_q4_k_row(&slice0).unwrap();
        let q1 = quantize_q4_k_row(&slice1).unwrap();
        let mut packed = q0.clone();
        packed.extend_from_slice(&q1);

        let path = std::env::temp_dir().join("dubu_gguf_3d_test.gguf");
        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen4exp");
        w.add_bool("qwen4exp.mtp_enabled", true);
        w.add_u64_array("qwen4exp.ple.multipliers", &[13, 97, 193]);
        w.add_bool_array("gemma4.sliding_window_pattern", &[true, false, true]);
        w.add_i32_array("deepseek41.csa2.kv_src", &[-1, 0, 1]);
        w.add_tensor_3d(
            "blk.0.ffn_down_exps.weight",
            GgmlType::Q4_K,
            256,
            1,
            2,
            &packed,
        );
        w.write_to(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.metadata.get_bool("qwen4exp.mtp_enabled"), Some(true));
        assert_eq!(
            gguf.metadata.get_u64_array("qwen4exp.ple.multipliers"),
            Some(vec![13, 97, 193])
        );
        assert_eq!(
            gguf.metadata
                .get_bool_array("gemma4.sliding_window_pattern"),
            Some(vec![true, false, true])
        );
        assert_eq!(
            gguf.metadata.get_i32_array("deepseek41.csa2.kv_src"),
            Some(vec![-1, 0, 1])
        );

        let info = gguf.tensor_info("blk.0.ffn_down_exps.weight").unwrap();
        assert_eq!(info.shape_3d().unwrap(), (2, 1, 256));
        assert_eq!(
            gguf.tensor_3d_slice_bytes("blk.0.ffn_down_exps.weight", 0)
                .unwrap(),
            q0.as_slice()
        );
        assert_eq!(
            gguf.tensor_3d_slice_bytes("blk.0.ffn_down_exps.weight", 1)
                .unwrap(),
            q1.as_slice()
        );
        let _ = std::fs::remove_file(&path);
    }
}
