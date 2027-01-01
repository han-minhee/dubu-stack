use std::sync::Arc;

use dubu_core::core::{NpuCapability, NpuVendor};

use crate::npu::backend::GemmExecutor;
use crate::npu::probe::probe_all_npus;

/// Pluggable NPU vendor provider discovered or registered at runtime.
pub trait Provider: Send + Sync {
    fn vendor(&self) -> NpuVendor;

    fn name(&self) -> &'static str;

    fn probe(&self) -> Option<NpuCapability>;

    fn create_gemm_executor(&self, _cap: &NpuCapability) -> Option<Arc<dyn GemmExecutor>> {
        None
    }
}

struct BuiltinVendorProvider {
    vendor: NpuVendor,
    name: &'static str,
}

impl Provider for BuiltinVendorProvider {
    fn vendor(&self) -> NpuVendor {
        self.vendor
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn probe(&self) -> Option<NpuCapability> {
        probe_all_npus()
            .into_iter()
            .find(|c| c.available && c.vendor == self.vendor)
    }

    fn create_gemm_executor(&self, cap: &NpuCapability) -> Option<Arc<dyn GemmExecutor>> {
        #[cfg(target_os = "windows")]
        if self.vendor == NpuVendor::QualcommHexagon
            && cap.supports_raw_gemm
            && let Some(qnn_path) = cap.runtime_path.as_deref()
        {
            match crate::npu::backend::qnn_htp::windows_ort_qnn::OrtQnnHtpExecutor::try_new(
                qnn_path, None,
            ) {
                Ok(exec) => return Some(Arc::new(exec)),
                Err(e) => {
                    tracing::warn!(error = %e, "failed to initialize ORT QNN HTP executor");
                }
            }
        }
        #[cfg(target_os = "linux")]
        if self.vendor == NpuVendor::AmdXdna
            && cap.supports_raw_gemm
            && let Some(exec) =
                crate::npu::backend::amd_xdna::linux_xrt::AmdXrtGemmExecutor::try_new_default()
        {
            return Some(Arc::new(exec));
        }
        #[cfg(target_os = "macos")]
        if self.vendor == NpuVendor::AppleAne && cap.supports_raw_gemm {
            match crate::npu::backend::apple_ane::macos_coreml::AppleAneCoreMlExecutor::try_new(
                cap.fingerprint.clone(),
                None,
            ) {
                Ok(exec) => return Some(Arc::new(exec)),
                Err(e) => {
                    tracing::warn!(error = %e, "failed to initialize Apple ANE CoreML executor");
                }
            }
        }
        #[cfg(any(target_os = "windows", target_os = "linux"))]
        if self.vendor == NpuVendor::IntelNpu && cap.supports_raw_gemm {
            let ov_hint = cap.runtime_path.as_deref().filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().contains("openvino_c"))
            });
            match crate::npu::backend::intel_npu::IntelOpenVinoNpuExecutor::try_new(
                ov_hint,
                Some(cap.fingerprint.clone()),
                None,
            ) {
                Ok(exec) => return Some(Arc::new(exec)),
                Err(e) => {
                    tracing::warn!(error = %e, "failed to initialize Intel OpenVINO NPU executor");
                }
            }
        }
        let _ = cap;
        None
    }
}

/// Registry of NPU providers supporting vendor filtering, TOPS-ranked auto selection,
/// and runtime registration of custom executors.
pub struct ProviderRegistry {
    providers: Vec<Arc<dyn Provider>>,
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::with_builtin_providers()
    }
}

impl ProviderRegistry {
    pub fn empty() -> Self {
        Self {
            providers: Vec::new(),
        }
    }

    pub fn with_builtin_providers() -> Self {
        let mut reg = Self::empty();
        reg.register(Arc::new(BuiltinVendorProvider {
            vendor: NpuVendor::QualcommHexagon,
            name: "qualcomm-hexagon",
        }));
        reg.register(Arc::new(BuiltinVendorProvider {
            vendor: NpuVendor::AmdXdna,
            name: "amd-xdna",
        }));
        reg.register(Arc::new(BuiltinVendorProvider {
            vendor: NpuVendor::IntelNpu,
            name: "intel-npu",
        }));
        reg.register(Arc::new(BuiltinVendorProvider {
            vendor: NpuVendor::AppleAne,
            name: "apple-ane",
        }));
        for plugin in crate::npu::plugin::load_discovered_plugins() {
            reg.register(plugin);
        }
        reg
    }

    pub fn register(&mut self, provider: Arc<dyn Provider>) {
        self.providers.push(provider);
    }

    pub fn probe_all(&self) -> Vec<NpuCapability> {
        let mut caps = Vec::new();
        for p in &self.providers {
            if let Some(cap) = p.probe()
                && cap.available
            {
                caps.push(cap);
            }
        }
        caps
    }

    /// Select the best available NPU and optional GEMM executor, honoring `preferred_vendor` when set
    /// and otherwise picking the available provider with the highest `estimated_tops`.
    pub fn select(
        &self,
        preferred_vendor: Option<NpuVendor>,
    ) -> (NpuCapability, Option<Arc<dyn GemmExecutor>>) {
        let mut best: Option<(Arc<dyn Provider>, NpuCapability)> = None;
        for provider in &self.providers {
            if let Some(pref) = preferred_vendor
                && provider.vendor() != pref
            {
                continue;
            }
            let Some(cap) = provider.probe() else {
                continue;
            };
            if !cap.available {
                continue;
            }
            let replace = match &best {
                None => true,
                Some((_, cur)) => cap.estimated_tops > cur.estimated_tops,
            };
            if replace {
                best = Some((Arc::clone(provider), cap));
            }
        }

        if let Some((provider, cap)) = best {
            let exec = provider.create_gemm_executor(&cap);
            (cap, exec)
        } else if let Some(pref) = preferred_vendor {
            (
                NpuCapability::unavailable(format!(
                    "preferred NPU vendor '{}' not available on host",
                    pref.as_str()
                )),
                None,
            )
        } else {
            (
                NpuCapability::unavailable("no NPU provider matched an available device"),
                None,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::backend::reference::ReferenceNpuGemm;
    use dubu_core::core::{DType, NpuBackendKind, NpuZeroCopyKind};

    struct MockProvider {
        vendor: NpuVendor,
        tops: f64,
        with_exec: bool,
    }

    impl Provider for MockProvider {
        fn vendor(&self) -> NpuVendor {
            self.vendor
        }

        fn name(&self) -> &'static str {
            "mock-provider"
        }

        fn probe(&self) -> Option<NpuCapability> {
            Some(NpuCapability {
                available: true,
                vendor: self.vendor,
                backend: NpuBackendKind::Reference,
                device_name: format!("Mock {:?} NPU", self.vendor),
                arch_id: "mock".into(),
                estimated_tops: self.tops,
                supported_dtypes: vec![DType::Q8_0, DType::Q4_0],
                supports_raw_gemm: self.with_exec,
                supports_stateful_kv: true,
                zero_copy: NpuZeroCopyKind::None,
                runtime_path: None,
                unavailable_reason: None,
                fingerprint: format!("mock-{:?}", self.vendor),
            })
        }

        fn create_gemm_executor(&self, _cap: &NpuCapability) -> Option<Arc<dyn GemmExecutor>> {
            if self.with_exec {
                Some(Arc::new(ReferenceNpuGemm))
            } else {
                None
            }
        }
    }

    #[test]
    fn registry_picks_highest_tops_and_respects_vendor_override() {
        let mut reg = ProviderRegistry::empty();
        reg.register(Arc::new(MockProvider {
            vendor: NpuVendor::IntelNpu,
            tops: 48.0,
            with_exec: false,
        }));
        reg.register(Arc::new(MockProvider {
            vendor: NpuVendor::QualcommHexagon,
            tops: 80.0,
            with_exec: true,
        }));

        let (auto_cap, auto_exec) = reg.select(None);
        assert_eq!(auto_cap.vendor, NpuVendor::QualcommHexagon);
        assert!(auto_exec.is_some());

        let (intel_cap, intel_exec) = reg.select(Some(NpuVendor::IntelNpu));
        assert_eq!(intel_cap.vendor, NpuVendor::IntelNpu);
        assert!(intel_exec.is_none());

        let (missing_cap, _) = reg.select(Some(NpuVendor::AppleAne));
        assert!(!missing_cap.available);
    }
}
