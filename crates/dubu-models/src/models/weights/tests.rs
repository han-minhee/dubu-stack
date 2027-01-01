use super::*;
use dubu_core::core::{CrossLayerRouterPredictor, ShardFile, StorageTier};
use dubu_core::gguf::GgmlType;
use half::bf16;

#[test]
fn cold_expert_ssd_runtime_discovery_prefetch_and_b_star_gate() {
    let dir =
        std::env::temp_dir().join(format!("dubu_models_ssd_tier_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let shard_path = dir.join("model.dubu");

    let mut sw = dubu_core::core::ShardWriter::create(
        &shard_path,
        "minimax-m3",
        0,
        1,
        "tp",
        "budget",
        serde_json::json!({}),
    )
    .unwrap();
    let c0 = vec![0x1Cu8; 4096];
    let c1 = vec![0x2Du8; 4096];
    let ref_slice = vec![0x3Eu8; 4096];
    sw.add_coalesced_expert_cluster(
        "blk.0.ffn_exps.2",
        DType::DQ2,
        vec![1, 64, 64],
        64,
        Some(0),
        StorageTier::SsdColdTail,
        &c0,
    )
    .unwrap();
    sw.add_coalesced_expert_cluster(
        "blk.0.ffn_exps.3",
        DType::DQ2,
        vec![1, 64, 64],
        64,
        Some(0),
        StorageTier::SsdColdTail,
        &c1,
    )
    .unwrap();
    sw.add_coalesced_expert_cluster(
        "blk.0.ffn_exps.0.refine",
        DType::DQ5,
        vec![1, 64, 64],
        64,
        Some(0),
        StorageTier::SsdRefinement,
        &ref_slice,
    )
    .unwrap();
    sw.finish().unwrap();

    let sf = ShardFile::open(&shard_path).unwrap();
    let mut rt = ColdExpertSsdRuntime::open_from_shard(&sf, &SsdOffloadConfig::default())
        .expect("shard with SsdColdTail/SsdRefinement should activate ColdExpertSsdRuntime");
    assert_eq!(rt.registered_clusters, 3);
    assert!(rt.has_refinement_planes);
    assert_eq!(rt.cold_bytes_total, 3 * 4096);
    // Gate B >= B*: decode B=1 must not stream SSD refinement, while B=512 > B* must.
    assert!(!rt.should_stream_refinement(1, 35.0, 14.0));
    assert!(rt.should_stream_refinement(512, 35.0, 14.0));

    // CrossLayerRouterPredictor prefetches cluster 0 for hidden=[0, 1]
    let pred = CrossLayerRouterPredictor::new(2, 3, vec![3.0, 1.0, -1.0, 0.0, 0.5, 0.2]).unwrap();
    rt.install_predictor(0, pred);
    let issued = rt.prefetch_next_layer_experts(0, &[1.0, 0.0], 1);
    assert_eq!(issued, 1);
    let got0 = rt.fetch_cluster(0).unwrap();
    assert_eq!(&*got0, &c0);
    let got1 = rt.fetch_cluster(1).unwrap();
    assert_eq!(&*got1, &c1);
    let st = rt.stats_snapshot();
    assert!(st.ssd_reads >= 2);
    assert!(st.ssd_bytes_read >= 8192);
    assert!(st.ssd_backend.is_some());

    drop(rt);
    drop(sf);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn prepare_raw_slice_keeps_odd_column_bf16_elements() {
    let values = [1.0f32, -2.5, 3.75];
    let mut raw = Vec::with_capacity(values.len() * 2 + 2);
    for v in values {
        raw.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    // Trailing extra bytes must not produce elements beyond rows * cols.
    raw.extend_from_slice(&bf16::from_f32(99.0).to_le_bytes());
    let prepared = prepare_raw_slice("odd", GgmlType::BF16, 1, 3, &raw, true).unwrap();
    assert_eq!(prepared.dtype, DType::F32);
    assert_eq!(prepared.words_a.len(), 3);
    let got: Vec<f32> = prepared
        .words_a
        .iter()
        .map(|&w| f32::from_bits(w))
        .collect();
    assert_eq!(got, values);
}

#[test]
fn prepare_raw_slice_rejects_truncated_f32_payload() {
    let err = match prepare_raw_slice("truncated", GgmlType::F32, 2, 2, &[0u8; 12], true) {
        Ok(_) => panic!("truncated payload must be rejected"),
        Err(err) => err,
    };
    assert!(matches!(
        err,
        crate::models::config::ModelError::Unsupported(_)
    ));
}
