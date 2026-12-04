pub mod dtype;
pub mod memory;
pub mod profile;
pub mod quant;
pub mod repack;
pub mod uma_quant;

pub use dtype::{CoreError, DType, Result, align_up};
pub use memory::UmaMemoryBudget;
pub use profile::{DeviceProfile, TargetFamily};
pub use quant::{
    BlockQ4_0, BlockQ4K, BlockQ6K, BlockQ8_0, dequantize_q4_0_row, dequantize_q4_k_row,
    dequantize_q6_k_row, dequantize_q8_0_row, dequantize_row, f16_bits_to_f32, f32_to_f16_bits,
    get_scale_min_k4, quantize_q4_0_row, quantize_q4_k_row, quantize_q8_0_row,
};
pub use repack::{
    RepackedQ4_0, RepackedQ4K, RepackedQ8_0, RepackedQ8_0Bytes, UmaCacheFile, UmaCacheHeader,
    UmaCacheTensorData, UmaCacheTensorEntry, dequantize_repacked_q4_k_row, q8_0_row_strides,
    repack_q4_0, repack_q4_k, repack_q8_0, repack_q8_0_bytes, repack_q8_0_multi_bytes,
    write_uma_cache,
};
pub use uma_quant::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_detection_targets() {
        let halo = DeviceProfile::detect(
            "AMD Radeon 8060S Graphics (gfx1151)",
            "hip",
            64,
            65536,
            true,
            true,
        );
        assert_eq!(halo.family, TargetFamily::AmdRdnaUma);
        assert_eq!(halo.q4k_ksplit, 2);
        assert_eq!(halo.kv_row_pad_bytes, 128);

        let m4 = DeviceProfile::detect("Apple M4", "metal", 32, 32768, true, true);
        assert_eq!(m4.family, TargetFamily::AppleSilicon);
        assert_eq!(m4.plane_dim, 32);

        let adreno = DeviceProfile::detect(
            "Qualcomm(R) Adreno(TM) X2-90 GPU",
            "vulkan",
            64,
            32768,
            true,
            true,
        );
        assert_eq!(adreno.family, TargetFamily::QualcommAdreno);
        assert_eq!(adreno.plane_dim, 64);
    }

    #[test]
    fn q4k_repack_matches_direct_dequant() {
        let rows = 4;
        let cols = 512;
        let mut src = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            src.push(((i as f32) * 0.0137).sin() * 2.5 - 0.3);
        }
        let mut raw = Vec::new();
        for r in 0..rows {
            raw.extend_from_slice(&quantize_q4_k_row(&src[r * cols..(r + 1) * cols]).unwrap());
        }
        let repacked = repack_q4_k(&raw, rows, cols).unwrap();

        let mut direct_row = vec![0.0f32; cols];
        let mut soa_row = vec![0.0f32; cols];
        let row_bytes = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_q4_k_row(&raw[r * row_bytes..(r + 1) * row_bytes], &mut direct_row).unwrap();
            dequantize_repacked_q4_k_row(&repacked, r, &mut soa_row).unwrap();
            for c in 0..cols {
                let err = (direct_row[c] - soa_row[c]).abs();
                assert!(
                    err < 5e-3,
                    "row {r} col {c}: direct={} soa={}",
                    direct_row[c],
                    soa_row[c]
                );
            }
        }
    }

    #[test]
    fn q4_0_and_q8_0_roundtrip() {
        let data: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.07).cos() * 1.8).collect();
        let q8 = quantize_q8_0_row(&data).unwrap();
        let mut out8 = vec![0.0f32; 128];
        dequantize_q8_0_row(&q8, &mut out8).unwrap();
        for (a, b) in data.iter().zip(out8.iter()) {
            assert!((a - b).abs() < 0.03, "q8 mismatch {a} vs {b}");
        }
        let rep8 = repack_q8_0(&q8, 1, 128).unwrap();
        assert_eq!(rep8.qs.len(), 32);
        assert_eq!(rep8.scales.len(), 2);

        let q4 = quantize_q4_0_row(&data).unwrap();
        let mut out4 = vec![0.0f32; 128];
        dequantize_q4_0_row(&q4, &mut out4).unwrap();
        let rep4 = repack_q4_0(&q4, 1, 128).unwrap();
        assert_eq!(rep4.qs.len(), 16);
        assert_eq!(rep4.scales.len(), 2);
    }

    #[test]
    fn uma_cache_roundtrip() {
        let mut src = Vec::new();
        for i in 0..512 {
            src.push((i as f32 * 0.05).sin());
        }
        let raw = quantize_q4_k_row(&src).unwrap();
        let rep = repack_q4_k(&raw, 2, 256).unwrap();

        let dir = std::env::temp_dir();
        let path = dir.join("uma_core_test_cache.uma-cache");
        write_uma_cache(
            &path,
            0x1234_5678,
            &[UmaCacheTensorData {
                name: "blk.0.attn_q.weight".into(),
                dtype: DType::Q4_K,
                rows: 2,
                cols: 256,
                qs: &rep.qs,
                scales: &rep.scales_mins,
            }],
        )
        .unwrap();

        let cache = UmaCacheFile::open(&path).unwrap();
        assert_eq!(cache.header.source_fingerprint, 0x1234_5678);
        assert_eq!(cache.header.tensors.len(), 1);
        let (qs_bytes, sc_bytes) = cache.tensor_slices(&cache.header.tensors[0]).unwrap();
        assert_eq!(qs_bytes, bytemuck::cast_slice::<u32, u8>(&rep.qs));
        assert_eq!(sc_bytes, bytemuck::cast_slice::<u32, u8>(&rep.scales_mins));
        let _ = std::fs::remove_file(&path);
    }
}
