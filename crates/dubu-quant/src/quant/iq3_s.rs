//! GGML `IQ3_S` (3.4375 bpw) reference packing/dequantization tests.
//!
//! Layout mirrors `block_iq3_s` from `ggml/src/ggml-common.h`: 110 bytes per
//! 256 elements = `d` (f16) + 64B `qs` + 8B `qh` + 32B `signs` + 4B `scales`.

#[cfg(test)]
mod tests {
    use dubu_core::core::quant::IQ3S_GRID;
    use dubu_core::core::{DType, dequantize_row};
    use dubu_core::gguf::{
        GgmlType, GgufFile, GgufWriter, ggml_block_geometry, inspect_gguf_header,
    };

    const BLOCK_BYTES: usize = 110;
    const BLOCK_ELEMS: usize = 256;
    const OFFSET_QH: usize = 66;
    const OFFSET_SIGNS: usize = 74;
    const OFFSET_SCALES: usize = 106;

    fn empty_block() -> [u8; BLOCK_BYTES] {
        [0u8; BLOCK_BYTES]
    }

    fn set_f16_d(block: &mut [u8; BLOCK_BYTES], d: f32) {
        block[..2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
    }

    fn block_with_d(d: f32) -> [u8; BLOCK_BYTES] {
        let mut block = empty_block();
        set_f16_d(&mut block, d);
        block
    }

    #[test]
    fn iq3s_grid_table_is_ggml_standard() {
        assert_eq!(IQ3S_GRID.len(), 512);
        let mut seen = std::collections::BTreeSet::new();
        for &entry in &IQ3S_GRID {
            assert!(seen.insert(entry), "duplicate grid entry {entry:#010x}");
            for byte in entry.to_le_bytes() {
                assert!(
                    [1u8, 3, 5, 7, 9, 11, 13, 15].contains(&byte),
                    "grid byte {byte:#x} is not an odd magnitude in 1..=15"
                );
            }
        }
        assert_eq!(seen.len(), 512);
        assert_eq!(IQ3S_GRID[0], 0x0101_0101);
        assert_eq!(IQ3S_GRID[256].to_le_bytes(), [7, 5, 9, 5]);
    }

    #[test]
    fn iq3_s_block_geometry_and_ggml_mapping() {
        assert_eq!(DType::IQ3_S.block_size(), BLOCK_ELEMS);
        assert_eq!(DType::IQ3_S.block_bytes(), BLOCK_BYTES);
        assert_eq!(DType::IQ3_S.bits_per_weight(), 3.4375);
        assert_eq!(GgmlType::from_u32(21).unwrap(), GgmlType::IQ3_S);
        assert_eq!(GgmlType::IQ3_S.to_dtype().unwrap(), DType::IQ3_S);
        assert_eq!(GgmlType::from_dtype(DType::IQ3_S).unwrap() as u32, 21);
        assert_eq!(ggml_block_geometry(21), Some((256, 110)));
        assert!(GgmlType::from_u32(21).unwrap().to_dtype().is_ok());
    }

    #[test]
    fn iq3_s_dequantizes_scales_signs_and_high_bits() {
        // d = 1, scales[0] = 0xF3 -> sub-block 0 db=7, sub-block 1 db=31.
        // scales[1] = 0x21 -> sub-block 2 db=3, sub-block 3 db=5.
        let mut block = block_with_d(1.0);
        block[OFFSET_SCALES] = 0xf3;
        block[OFFSET_SCALES + 1] = 0x21;
        // qh[0] bits 0/1 set -> grid1 and grid2 for l=0 select index 256
        // (bytes [7, 5, 9, 5]); other qh bytes stay zero -> grid index 0.
        block[OFFSET_QH] = 0x03;
        // signs[0] bits 0 and 3 flip the first four elements.
        block[OFFSET_SIGNS] = 0b0000_1001;

        let mut out = [0.0f32; BLOCK_ELEMS];
        dequantize_row(DType::IQ3_S, &block, &mut out).unwrap();

        // First 8 elements use grid idx 256 for both halves and db=7.
        assert_eq!(&out[..4], &[-49.0, 35.0, 63.0, -35.0]);
        assert_eq!(&out[4..8], &[49.0, 35.0, 63.0, 35.0]);
        // l=1..3 in sub-block 0 use grid idx 0 (all ones) and db=7.
        assert_eq!(&out[8..32], &[7.0; 24]);
        // Sub-block 1 (elements 32..64) uses high nibble db=31.
        assert_eq!(&out[32..64], &[31.0; 32]);
        // Sub-block 2 / 3 use scales[1] low/high nibbles db=3 and db=5.
        assert_eq!(&out[64..96], &[3.0; 32]);
        assert_eq!(&out[96..128], &[5.0; 32]);
        // Pairs 2 and 3 have zero scales -> db = d = 1.
        assert_eq!(&out[128..], &[1.0; 128]);
    }

    #[test]
    fn iq3_s_dequantizes_sign_bits_for_later_groups_and_subblocks() {
        let mut block = block_with_d(0.5);
        // Give every sub-block nonzero scale so sign flips are visible.
        block[OFFSET_SCALES..OFFSET_SCALES + 4].copy_from_slice(&[0x11, 0x11, 0x11, 0x11]);
        // All values come from grid index 0 (all ones) -> magnitude db = 1.5.
        // Flip every sign bit in every signs byte.
        block[OFFSET_SIGNS..OFFSET_SIGNS + 32].fill(0xff);
        let mut out = [0.0f32; BLOCK_ELEMS];
        dequantize_row(DType::IQ3_S, &block, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == -1.5));

        // Flip only sign bit 7 of signs[31] -> element 255 becomes +1.5.
        block[OFFSET_SIGNS + 31] = 0x7f;
        dequantize_row(DType::IQ3_S, &block, &mut out).unwrap();
        assert_eq!(out[255], 1.5);
        assert!(out[..255].iter().all(|&v| v == -1.5));
    }

    #[test]
    fn iq3_s_dequantizes_qh_high_bar_for_all_64_grid_indices() {
        // Set every qh bit so each of the 64 grid indices is 256 + qs_byte.
        // qs bytes are zero -> every index is exactly 256 ([7, 5, 9, 5]).
        let mut block = block_with_d(1.0);
        block[OFFSET_QH..OFFSET_QH + 8].fill(0xff);
        let mut out = [0.0f32; BLOCK_ELEMS];
        dequantize_row(DType::IQ3_S, &block, &mut out).unwrap();
        let expected = [7.0f32, 5.0, 9.0, 5.0];
        for chunk in out.as_chunks::<4>().0 {
            assert_eq!(chunk, &expected);
        }
    }

    #[test]
    fn iq3_s_zero_d_and_multiple_blocks_and_finiteness() {
        let zero = block_with_d(0.0);
        let mut out = [0.0f32; BLOCK_ELEMS];
        dequantize_row(DType::IQ3_S, &zero, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0));

        // Two blocks: block 0 d=1, block 1 d=2, grid idx 0, scales 0.
        let mut two = Vec::with_capacity(2 * BLOCK_BYTES);
        two.extend_from_slice(&block_with_d(1.0));
        two.extend_from_slice(&block_with_d(2.0));
        let mut out2 = [0.0f32; 2 * BLOCK_ELEMS];
        dequantize_row(DType::IQ3_S, &two, &mut out2).unwrap();
        assert!(out2[..256].iter().all(|&v| v == 1.0));
        assert!(out2[256..].iter().all(|&v| v == 2.0));

        // Worst-case all-ones payload stays finite.
        let mut hot = [0xffu8; BLOCK_BYTES];
        set_f16_d(&mut hot, 1.0);
        dequantize_row(DType::IQ3_S, &hot, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn iq3_s_rejects_truncated_and_misaligned_slices() {
        let mut out = [0.0f32; BLOCK_ELEMS];
        let short = [0u8; BLOCK_BYTES - 1];
        assert!(dequantize_row(DType::IQ3_S, &short, &mut out).is_err());

        let mut two_blocks_out = [0.0f32; 2 * BLOCK_ELEMS];
        assert!(dequantize_row(DType::IQ3_S, &[0u8; BLOCK_BYTES], &mut two_blocks_out).is_err());

        let mut misaligned = [0.0f32; BLOCK_ELEMS - 1];
        assert!(dequantize_row(DType::IQ3_S, &[0u8; BLOCK_BYTES], &mut misaligned).is_err());
    }

    #[test]
    fn iq3_s_gguf_header_and_loader_roundtrip() {
        let mut payload = Vec::with_capacity(2 * BLOCK_BYTES);
        payload.extend_from_slice(&block_with_d(1.0));
        payload.extend_from_slice(&block_with_d(2.0));

        let suffix = format!(
            "{}_{}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("t")
                .replace("::", "_")
        );
        let path = std::env::temp_dir().join(format!("dubu_iq3s_roundtrip_{suffix}.gguf"));
        let mut writer = GgufWriter::new();
        writer.add_str("general.architecture", "nemochonk");
        writer.add_tensor("blk.0.test.weight", vec![256, 2], GgmlType::IQ3_S, &payload);
        writer.write_to(&path).unwrap();

        let header = inspect_gguf_header(&path).unwrap();
        let h = header.tensors.get("blk.0.test.weight").unwrap();
        assert_eq!(h.ggml_type, 21);
        assert_eq!(h.byte_len, (2 * BLOCK_BYTES) as u64);

        let gguf = GgufFile::open(&path).unwrap();
        let info = gguf.tensor_info("blk.0.test.weight").unwrap();
        assert_eq!(info.ggml_type, GgmlType::IQ3_S);
        assert_eq!(info.ggml_type.to_dtype().unwrap(), DType::IQ3_S);
        assert_eq!(
            gguf.tensor_bytes("blk.0.test.weight").unwrap(),
            payload.as_slice()
        );

        let (rows, cols, values) =
            super::super::gguf::load_gguf_2d_f32(&gguf, "blk.0.test.weight").unwrap();
        assert_eq!((rows, cols), (2, 256));
        assert!(values[..256].iter().all(|&v| v == 1.0));
        assert!(values[256..].iter().all(|&v| v == 2.0));
        let _ = std::fs::remove_file(&path);
    }
}
