//! GGUF v3 header inspector, mmap reader, writer, and importance-matrix parser.

pub mod header;
pub mod imatrix;
pub mod reader;
#[doc(hidden)]
pub mod test_support;
pub mod types;
pub mod writer;

pub use header::{
    GgufHeader, GgufHeaderTensor, GgufHeaderValue, ggml_block_geometry, ggml_row_bytes,
    inspect_gguf_header, inspect_gguf_header_file, inspect_gguf_header_with,
};
pub use imatrix::ImatrixFile;
pub use reader::{FileTensorRegion, GgufFile, MappedTensorView};
pub use types::{GgmlType, GgufError, GgufMetadata, GgufTensorInfo, GgufValue, Result};
pub use writer::GgufWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DType, dequantize_row, quantize_q4_k_row};

    #[test]
    fn iq_expert_block_layouts_and_codes() {
        for (code, dtype) in [
            (10, DType::Q2_K),
            (18, DType::IQ3_XXS),
            (20, DType::IQ4_NL),
            (23, DType::IQ4_XS),
        ] {
            assert_eq!(GgmlType::from_u32(code).unwrap().to_dtype().unwrap(), dtype);
            assert_eq!(GgmlType::from_dtype(dtype).unwrap() as u32, code);
            let mut row = vec![0.0; dtype.block_size()];
            assert!(dequantize_row(dtype, &vec![0; dtype.block_bytes() - 1], &mut row).is_err());
            assert!(dequantize_row(dtype, &vec![0; dtype.block_bytes()], &mut row[1..]).is_err());
        }
        let mut iq3 = [0u8; 196];
        iq3[..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // 1
        iq3[2] = 1;
        iq3[3] = 255;
        // Odd parity flips the eighth sign. Group seven has the largest scale.
        iq3[66] = 1;
        iq3[97] = 0xf0;
        iq3[98..100].copy_from_slice(&0x4000u16.to_le_bytes()); // 2
        let mut decoded = [0.0; 512];
        dequantize_row(DType::IQ3_XXS, &iq3, &mut decoded).unwrap();
        assert_eq!(&decoded[..8], &[-5., 1., 1., 1., 1., 7., 13., -15.5]);
        assert_eq!(decoded[223], 1.);
        assert_eq!(decoded[255], 31.);
        assert_eq!(decoded[256], 2.);

        let mut iq4 = [0u8; 18];
        iq4[..2].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        iq4[2] = 0xf0;
        iq4[17] = 0x78;
        dequantize_row(DType::IQ4_NL, &iq4, &mut decoded[..32]).unwrap();
        assert_eq!(
            [decoded[0], decoded[15], decoded[16], decoded[31]],
            [-63.5, 0.5, 56.5, -5.]
        );
    }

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

    #[test]
    fn gguf_trims_trailing_singleton_dims() {
        let data_2d = vec![0u8; 64 * 128 * 4];
        let data_1d = vec![0u8; 64 * 4];
        let path = std::env::temp_dir().join("dubu_gguf_singleton_dims_test.gguf");
        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "muse-glimmer");
        w.add_tensor(
            "token_embd.weight",
            vec![64, 128, 1, 1],
            GgmlType::F32,
            &data_2d,
        );
        w.add_tensor(
            "output_norm.weight",
            vec![64, 1, 1, 1],
            GgmlType::F32,
            &data_1d,
        );
        w.write_to(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let t2 = gguf.tensor_info("token_embd.weight").unwrap();
        assert_eq!(t2.dims, vec![64, 128]);
        assert_eq!(t2.matrix_shape().unwrap(), (128, 64));

        let t1 = gguf.tensor_info("output_norm.weight").unwrap();
        assert_eq!(t1.dims, vec![64]);
        assert_eq!(t1.matrix_shape().unwrap(), (1, 64));
        let _ = std::fs::remove_file(&path);
    }
}
