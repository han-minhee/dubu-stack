use super::*;

#[test]
fn detects_panther_lake_4xe3_by_pci_id_and_fingerprint() {
    for name in [
        "Intel(R) Graphics (spirv_32902_45216)",
        "Intel(R) Graphics (PCI 8086:b0a0)",
    ] {
        let p = DeviceProfile::detect(name, "wgpu-vulkan", 32, 49152, true, true);
        assert_eq!(p.family, TargetFamily::IntelGpu);
        assert!(p.unified_memory);
        assert_eq!(p.last_level_cache_bytes, 4 * 1024 * 1024);
        assert_eq!(p.max_shared_mem_bytes, 49152);
        assert_eq!(p.plane_dim, 32);
    }
}
