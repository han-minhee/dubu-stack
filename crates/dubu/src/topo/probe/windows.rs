#[cfg(target_os = "windows")]
mod imp {
    use core::ffi::{c_char, c_void};
    use std::ptr;

    use crate::topo::ids::{
        AllocDomainId, BackingGroupId, ComputeNodeId, ContentionGroupId, InlineContentionGroups,
        LinkId,
    };
    use crate::topo::model::{
        AllocDomain, BackingGroup, BackingKind, CoherenceMode, ComputeKind, ComputeNode,
        ContentionGroup, ContentionKind, LinkEdge, MappingAlias, ProvenanceTag, ResourceGraph,
        TransferMechanism,
    };
    use crate::topo::probe::smbios::{FlexModeTopology, parse_smbios_type17};

    #[repr(C)]
    #[allow(non_snake_case)]
    struct MemoryStatusEx {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    struct DxgiAdapterDesc1 {
        Description: [u16; 128],
        VendorId: u32,
        DeviceId: u32,
        SubSysId: u32,
        Revision: u32,
        DedicatedVideoMemory: usize,
        DedicatedSystemMemory: usize,
        SharedSystemMemory: usize,
        AdapterLuid: i64,
        Flags: u32,
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        Budget: u64,
        CurrentUsage: u64,
        AvailableForReservation: u64,
        CurrentReservation: u64,
    }

    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        fn GetSystemFirmwareTable(
            firmware_table_provider_signature: u32,
            firmware_table_id: u32,
            p_firmware_table_buffer: *mut u8,
            buffer_size: u32,
        ) -> u32;
    }

    struct LibGuard(*mut c_void);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was returned by `LoadLibraryW` and is non-null.
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
    }

    fn wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(core::iter::once(0)).collect()
    }

    // SAFETY: Caller guarantees `obj` is a valid COM interface pointer with `slot`.
    unsafe fn com_vtbl_slot(obj: *mut c_void, slot: usize) -> *mut c_void {
        unsafe {
            let vtbl = *(obj as *const *const *mut c_void);
            *vtbl.add(slot)
        }
    }

    // SAFETY: Caller guarantees `obj` is null or a live COM pointer released once.
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
                let f: ReleaseFn = core::mem::transmute(com_vtbl_slot(obj, 2));
                let _ = f(obj);
            }
        }
    }

    pub fn query_memory_status() -> Option<(u64, u64)> {
        let mut status = MemoryStatusEx {
            dwLength: core::mem::size_of::<MemoryStatusEx>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: `status.dwLength` is initialized to the struct size.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
            Some((status.ullTotalPhys, status.ullAvailPhys))
        } else {
            None
        }
    }

    fn query_total_phys() -> u64 {
        query_memory_status().map_or(16u64 << 30, |(total, _)| total)
    }

    struct DxgiProbe {
        name: String,
        dedicated_video: u64,
        local_budget: u64,
    }

    fn query_dxgi() -> Option<DxgiProbe> {
        let dll = wide_nul("dxgi.dll");
        // SAFETY: NUL-terminated UTF-16 DLL path.
        let lib = LibGuard(unsafe { LoadLibraryW(dll.as_ptr()) });
        if lib.0.is_null() {
            return None;
        }
        // SAFETY: Valid module handle and NUL-terminated ASCII symbol name.
        let proc = unsafe { GetProcAddress(lib.0, c"CreateDXGIFactory1".as_ptr()) };
        if proc.is_null() {
            return None;
        }
        type CreateFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        // SAFETY: ABI signature matches `CreateDXGIFactory1`.
        let create_factory: CreateFactory1Fn = unsafe { core::mem::transmute(proc) };
        let iid_factory1 = Guid {
            data1: 0x770a_ae78,
            data2: 0xf26f,
            data3: 0x4dba,
            data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
        };
        let mut factory: *mut c_void = ptr::null_mut();
        // SAFETY: Valid IID and out-pointer.
        if unsafe { create_factory(&iid_factory1, &mut factory) } != 0 || factory.is_null() {
            return None;
        }
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        // SAFETY: Slot 12 on `IDXGIFactory1` is `EnumAdapters1`.
        let enum_adapters: EnumAdapters1Fn =
            unsafe { core::mem::transmute(com_vtbl_slot(factory, 12)) };
        let mut adapter: *mut c_void = ptr::null_mut();
        // SAFETY: Valid factory pointer.
        if unsafe { enum_adapters(factory, 0, &mut adapter) } != 0 || adapter.is_null() {
            unsafe { com_release(factory) };
            return None;
        }
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        // SAFETY: Slot 10 on `IDXGIAdapter1` is `GetDesc1`.
        let get_desc: GetDesc1Fn = unsafe { core::mem::transmute(com_vtbl_slot(adapter, 10)) };
        // SAFETY: `DxgiAdapterDesc1` is POD.
        let mut desc: DxgiAdapterDesc1 = unsafe { core::mem::zeroed() };
        // SAFETY: Valid adapter and descriptor pointer.
        let ok = unsafe { get_desc(adapter, &mut desc) } == 0;
        let mut local_budget = 0u64;
        if ok {
            type QiFn =
                unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
            // SAFETY: Slot 0 is `IUnknown::QueryInterface`.
            let qi: QiFn = unsafe { core::mem::transmute(com_vtbl_slot(adapter, 0)) };
            let iid_adapter3 = Guid {
                data1: 0x6459_67a4,
                data2: 0x1392,
                data3: 0x4310,
                data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
            };
            let mut adapter3: *mut c_void = ptr::null_mut();
            // SAFETY: Valid COM pointer and IID.
            if unsafe { qi(adapter, &iid_adapter3, &mut adapter3) } == 0 && !adapter3.is_null() {
                type QvmiFn = unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    i32,
                    *mut DxgiQueryVideoMemoryInfo,
                ) -> i32;
                // SAFETY: Slot 14 on `IDXGIAdapter3` is `QueryVideoMemoryInfo`.
                let qvmi: QvmiFn = unsafe { core::mem::transmute(com_vtbl_slot(adapter3, 14)) };
                let mut info = DxgiQueryVideoMemoryInfo::default();
                // SAFETY: Valid `adapter3` and `info`.
                if unsafe { qvmi(adapter3, 0, 0, &mut info) } == 0 {
                    local_budget = info.Budget;
                }
                unsafe { com_release(adapter3) };
            }
        }
        unsafe {
            com_release(adapter);
            com_release(factory);
        }
        if !ok {
            return None;
        }
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len])
            .trim()
            .to_owned();
        Some(DxgiProbe {
            name: if name.is_empty() {
                "dxgi-adapter-0".to_owned()
            } else {
                name
            },
            dedicated_video: desc.DedicatedVideoMemory as u64,
            local_budget,
        })
    }

    fn query_smbios(total_ram: u64) -> Option<FlexModeTopology> {
        const RSMB_SIG: u32 = 0x5253_4D42;
        // SAFETY: Query buffer size with null output pointer.
        let needed = unsafe { GetSystemFirmwareTable(RSMB_SIG, 0, ptr::null_mut(), 0) };
        if needed <= 8 || needed >= 16 * 1024 * 1024 {
            return None;
        }
        let mut buf = vec![0u8; needed as usize];
        // SAFETY: `buf` holds `needed` writable bytes.
        let written = unsafe { GetSystemFirmwareTable(RSMB_SIG, 0, buf.as_mut_ptr(), needed) };
        if written <= 8 || (written as usize) > buf.len() {
            return None;
        }
        let dimms = parse_smbios_type17(&buf[8..written as usize]);
        if dimms.is_empty() {
            None
        } else {
            Some(FlexModeTopology::from_dimms(dimms, total_ram))
        }
    }

    pub fn discover_graph() -> ResourceGraph {
        let total_ram = query_total_phys();
        let os_reserved = (total_ram / 10).min(12u64 << 30);
        let flex = query_smbios(total_ram);
        let dxgi = query_dxgi();

        let host_bg = BackingGroupId(0);
        let host_dom = AllocDomainId(0);
        let mem_cg = ContentionGroupId(0);
        let cpu = ComputeNodeId(0);
        let bw = flex
            .as_ref()
            .filter(|f| f.peak_interleaved_bw_bytes_per_sec > 0.0)
            .map(|f| f.peak_interleaved_bw_bytes_per_sec)
            .unwrap_or(100_000_000_000.0);

        let is_uma_adapter = dxgi
            .as_ref()
            .is_some_and(|d| d.dedicated_video < (2u64 << 30));

        let mut graph = ResourceGraph {
            backing_groups: vec![BackingGroup {
                id: host_bg,
                name: "windows_system_ram".to_owned(),
                kind: if is_uma_adapter {
                    BackingKind::LpddrUma
                } else {
                    BackingKind::DdrNuma
                },
                physical_bytes: total_ram,
                os_reserved_bytes: os_reserved,
                endurance_budget_bytes_per_day: None,
                allocatable_subregions: false,
                fast_interleaved_bytes: flex.as_ref().map(|f| f.fast_interleaved_bytes),
                slow_tail_bytes: flex.as_ref().map_or(0, |f| f.slow_tail_bytes),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "win32_global_memory_status".to_owned(),
                },
            }],
            alloc_domains: vec![AllocDomain {
                id: host_dom,
                name: "host_ram".to_owned(),
                backing: host_bg,
                alignment_bytes: 4096,
                domain_cap_bytes: None,
                pinned_dma_capable: true,
                direct_io_capable: true,
                supports_inline_bypass: false,
                virtual_addr_space: 0,
            }],
            compute_nodes: vec![ComputeNode {
                id: cpu,
                name: "host_cpu".to_owned(),
                kind: ComputeKind::Cpu,
                effective_tflops_fp16: 1.5,
                effective_tops_int8: 4.0,
                dispatch_overhead_us: 10.0,
                max_power_watts: None,
                contention_groups: InlineContentionGroups::from([mem_cg]),
                provenance: ProvenanceTag::OsDiscovery {
                    source: "win32".to_owned(),
                },
            }],
            mapping_aliases: vec![MappingAlias {
                compute: cpu,
                domain: host_dom,
                coherence: CoherenceMode::HardwareCoherent,
                effective_bw_bytes_per_sec: bw,
                fixed_latency_us: 0.2,
            }],
            links: Vec::new(),
            contention_groups: vec![ContentionGroup {
                id: mem_cg,
                name: "host_mem_ctrl".to_owned(),
                kind: ContentionKind::MemController,
                agg_bw_bytes_per_sec: bw,
                max_power_watts: None,
                active_load_ewma: 0.0,
            }],
        };

        if let Some(d) = dxgi {
            let gpu_id = ComputeNodeId(1);
            if is_uma_adapter {
                // Alias WDDM GPU budget onto the SAME physical BackingGroup (no double-counting).
                let gpu_dom = AllocDomainId(1);
                let cap = (d.local_budget > 0).then_some(d.local_budget.min(total_ram));
                graph.alloc_domains.push(AllocDomain {
                    id: gpu_dom,
                    name: "wddm_igpu_heap".to_owned(),
                    backing: host_bg,
                    alignment_bytes: 4096,
                    domain_cap_bytes: cap,
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 1,
                });
                graph.compute_nodes.push(ComputeNode {
                    id: gpu_id,
                    name: d.name,
                    kind: ComputeKind::IntegratedGpu,
                    effective_tflops_fp16: 10.0,
                    effective_tops_int8: 20.0,
                    dispatch_overhead_us: 300.0,
                    max_power_watts: None,
                    contention_groups: InlineContentionGroups::from([mem_cg]),
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "win32_dxgi".to_owned(),
                    },
                });
                graph.mapping_aliases.push(MappingAlias {
                    compute: gpu_id,
                    domain: gpu_dom,
                    coherence: CoherenceMode::HardwareCoherent,
                    effective_bw_bytes_per_sec: bw,
                    fixed_latency_us: 0.3,
                });
                graph.links.push(LinkEdge {
                    id: LinkId(0),
                    name: "cpu_to_igpu_uma".to_owned(),
                    src: host_dom,
                    dst: gpu_dom,
                    mechanism: TransferMechanism::ZeroCopyView,
                    coherence: CoherenceMode::HardwareCoherent,
                    eff_bw_bytes_per_sec: bw,
                    fixed_latency_us: 0.3,
                    min_efficient_bytes: 64,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::from([mem_cg]),
                    supports_multi_hop: true,
                    verified: true,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "win32_dxgi".to_owned(),
                    },
                });
            } else {
                let vram_bg = BackingGroupId(1);
                let vram_dom = AllocDomainId(1);
                let pcie_cg = ContentionGroupId(1);
                let vram_cap = d.dedicated_video;
                graph.backing_groups.push(BackingGroup {
                    id: vram_bg,
                    name: "discrete_vram".to_owned(),
                    kind: BackingKind::Gddr,
                    physical_bytes: vram_cap,
                    os_reserved_bytes: (vram_cap / 10).min(2u64 << 30),
                    endurance_budget_bytes_per_day: None,
                    allocatable_subregions: true,
                    fast_interleaved_bytes: None,
                    slow_tail_bytes: 0,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "win32_dxgi".to_owned(),
                    },
                });
                graph.alloc_domains.push(AllocDomain {
                    id: vram_dom,
                    name: "dxgi_dedicated_vram".to_owned(),
                    backing: vram_bg,
                    alignment_bytes: 256,
                    domain_cap_bytes: (d.local_budget > 0).then_some(d.local_budget.min(vram_cap)),
                    pinned_dma_capable: true,
                    direct_io_capable: false,
                    supports_inline_bypass: false,
                    virtual_addr_space: 1,
                });
                graph.contention_groups.push(ContentionGroup {
                    id: pcie_cg,
                    name: "pcie_root".to_owned(),
                    kind: ContentionKind::PcieRoot,
                    agg_bw_bytes_per_sec: 25_000_000_000.0,
                    max_power_watts: None,
                    active_load_ewma: 0.0,
                });
                graph.compute_nodes.push(ComputeNode {
                    id: gpu_id,
                    name: d.name,
                    kind: ComputeKind::DiscreteGpu,
                    effective_tflops_fp16: 30.0,
                    effective_tops_int8: 60.0,
                    dispatch_overhead_us: 20.0,
                    max_power_watts: None,
                    contention_groups: InlineContentionGroups::from([pcie_cg]),
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "win32_dxgi".to_owned(),
                    },
                });
                graph.mapping_aliases.push(MappingAlias {
                    compute: gpu_id,
                    domain: vram_dom,
                    coherence: CoherenceMode::HardwareCoherent,
                    effective_bw_bytes_per_sec: 500_000_000_000.0,
                    fixed_latency_us: 0.3,
                });
                graph.links.push(LinkEdge {
                    id: LinkId(0),
                    name: "host_to_vram_dma".to_owned(),
                    src: host_dom,
                    dst: vram_dom,
                    mechanism: TransferMechanism::Dma,
                    coherence: CoherenceMode::NoneExplicitCopyOnly,
                    eff_bw_bytes_per_sec: 25_000_000_000.0,
                    fixed_latency_us: 15.0,
                    min_efficient_bytes: 4096,
                    max_queue_depth: 64,
                    contention_groups: InlineContentionGroups::from([pcie_cg, mem_cg]),
                    supports_multi_hop: true,
                    verified: false,
                    provenance: ProvenanceTag::OsDiscovery {
                        source: "win32_dxgi".to_owned(),
                    },
                });
            }
        }

        graph
    }
}

#[cfg(target_os = "windows")]
pub(super) use imp::{discover_graph, query_memory_status};
