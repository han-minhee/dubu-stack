use super::*;
use dubu_core::{CrossLayerRouterPredictor, DubuShardFile, StorageTier};

#[test]
fn cold_expert_ssd_runtime_discovery_prefetch_and_b_star_gate() {
    let dir =
        std::env::temp_dir().join(format!("dubu_models_ssd_tier_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let shard_path = dir.join("model.dubu");

    let mut sw = dubu_core::DubuShardWriter::create(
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

    let sf = DubuShardFile::open(&shard_path).unwrap();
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
