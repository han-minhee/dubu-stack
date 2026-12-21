use super::*;
use crate::dtype::DType;

#[test]
fn stream_writer_matches_mmap_reader() {
    let dir = std::env::temp_dir().join("dubu_core_repack_stream_test");
    let _ = std::fs::create_dir_all(&dir);
    let cache_path = dir.join("stream_test.dubu-cache");
    let _ = std::fs::remove_file(&cache_path);

    let qs0 = vec![0x1122_3344u32, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
    let sc0 = vec![0x3c00_3c00u32];
    let qs1 = vec![0x0102_0304u32, 0x0506_0708];
    let sc1 = vec![0x4000_4000u32, 0x4100_4100];

    let specs = vec![
        CacheTensorSpec {
            name: "blk.0.attn_q.weight".into(),
            dtype: DType::Q4_0,
            rows: 1,
            cols: 32,
            qs_len_bytes: std::mem::size_of_val(qs0.as_slice()),
            scales_len_bytes: std::mem::size_of_val(sc0.as_slice()),
        },
        CacheTensorSpec {
            name: "blk.0.attn_k.weight".into(),
            dtype: DType::Q4_K,
            rows: 1,
            cols: 16,
            qs_len_bytes: std::mem::size_of_val(qs1.as_slice()),
            scales_len_bytes: std::mem::size_of_val(sc1.as_slice()),
        },
    ];

    let mut writer =
        CacheStreamWriter::create(&cache_path, 0xdead_beef, &specs).expect("create stream cache");
    writer
        .write_next("blk.0.attn_q.weight", &qs0, &sc0)
        .expect("write t0");
    writer
        .write_next("blk.0.attn_k.weight", &qs1, &sc1)
        .expect("write t1");
    writer.finish().expect("finish stream cache");

    {
        let mapped = CacheFile::open(&cache_path).expect("open stream cache");
        assert_eq!(mapped.header.source_fingerprint, 0xdead_beef);
        assert_eq!(mapped.header.tensors.len(), 2);

        let (r_qs0, r_sc0) = mapped
            .tensor_slices(&mapped.header.tensors[0])
            .expect("read t0");
        assert_eq!(r_qs0, bytemuck::cast_slice::<u32, u8>(&qs0));
        assert_eq!(r_sc0, bytemuck::cast_slice::<u32, u8>(&sc0));

        let (r_qs1, r_sc1) = mapped
            .tensor_slices(&mapped.header.tensors[1])
            .expect("read t1");
        assert_eq!(r_qs1, bytemuck::cast_slice::<u32, u8>(&qs1));
        assert_eq!(r_sc1, bytemuck::cast_slice::<u32, u8>(&sc1));
    }

    let _ = std::fs::remove_file(&cache_path);
    let _ = std::fs::remove_dir(&dir);
}
