#[cfg(target_os = "windows")]
mod windows_wddm {
    use core::ffi::{c_char, c_void};
    use std::ptr;

    use super::WddmMemoryInfo;
    use crate::core::dtype::{CoreError, Result};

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

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryType {
        property_flags: u32,
        heap_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryHeap {
        size: u64,
        flags: u32,
    }

    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: u32,
        p_application_info: *const c_void,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
    }

    fn wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(core::iter::once(0)).collect()
    }

    struct LibGuard(*mut c_void);
    impl Drop for LibGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is a non-null module handle returned by `LoadLibraryW`.
                unsafe {
                    let _ = FreeLibrary(self.0);
                }
            }
        }
    }

    pub(super) fn query_global_memory_status() -> Option<(u64, u64)> {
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
        // SAFETY: `status` is initialized with `dwLength = size_of::<MemoryStatusEx>()`.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
            Some((status.ullTotalPhys, status.ullAvailPhys))
        } else {
            None
        }
    }

    // SAFETY: Caller guarantees `obj` is a valid COM pointer whose vtable has `slot`.
    unsafe fn com_vtbl_slot(obj: *mut c_void, slot: usize) -> *mut c_void {
        unsafe {
            let vtbl = *(obj as *const *const *mut c_void);
            *vtbl.add(slot)
        }
    }

    // SAFETY: Caller guarantees `obj` is null or a live COM interface pointer to release once.
    unsafe fn com_release(obj: *mut c_void) {
        if !obj.is_null() {
            unsafe {
                type ReleaseFn = unsafe extern "system" fn(*mut c_void) -> u32;
                let f: ReleaseFn = core::mem::transmute(com_vtbl_slot(obj, 2));
                let _ = f(obj);
            }
        }
    }

    struct DxgiResult {
        adapter_name: Option<String>,
        dedicated_video: u64,
        dedicated_system: u64,
        shared_system: u64,
        local_budget: u64,
        local_usage: u64,
    }

    fn query_dxgi() -> Option<DxgiResult> {
        let dll_name = wide_nul("dxgi.dll");
        // SAFETY: `dll_name` is NUL-terminated UTF-16; symbol signature matches DXGI.
        let lib = LibGuard(unsafe { LoadLibraryW(dll_name.as_ptr()) });
        if lib.0.is_null() {
            return None;
        }
        // SAFETY: `lib.0` is a loaded dxgi.dll module and the symbol name is NUL-terminated.
        let proc = unsafe { GetProcAddress(lib.0, c"CreateDXGIFactory1".as_ptr()) };
        if proc.is_null() {
            return None;
        }
        type CreateFactory1Fn = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
        // SAFETY: `CreateDXGIFactory1` uses the system ABI signature above.
        let create_factory: CreateFactory1Fn = unsafe { core::mem::transmute(proc) };

        // IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        let iid_factory1 = Guid {
            data1: 0x770a_ae78,
            data2: 0xf26f,
            data3: 0x4dba,
            data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
        };
        let mut factory: *mut c_void = ptr::null_mut();
        // SAFETY: Valid IID and out-pointer; `factory` is checked non-null and released below.
        if unsafe { create_factory(&iid_factory1, &mut factory) } != 0 || factory.is_null() {
            return None;
        }

        // IDXGIFactory1::EnumAdapters1 is vtable slot 12.
        type EnumAdapters1Fn = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
        // SAFETY: `factory` is a live IDXGIFactory1 whose slot 12 matches `EnumAdapters1Fn`.
        let enum_adapters1: EnumAdapters1Fn =
            unsafe { core::mem::transmute(com_vtbl_slot(factory, 12)) };

        let mut adapter: *mut c_void = ptr::null_mut();
        // SAFETY: `factory` is valid and `adapter` is initialized on success.
        let hr = unsafe { enum_adapters1(factory, 0, &mut adapter) };
        if hr != 0 || adapter.is_null() {
            // SAFETY: `factory` is live and released once on early return.
            unsafe { com_release(factory) };
            return None;
        }

        // IDXGIAdapter1::GetDesc1 is vtable slot 10.
        type GetDesc1Fn = unsafe extern "system" fn(*mut c_void, *mut DxgiAdapterDesc1) -> i32;
        // SAFETY: `adapter` is a live IDXGIAdapter1; slot 10 matches `GetDesc1Fn`.
        let get_desc1: GetDesc1Fn = unsafe { core::mem::transmute(com_vtbl_slot(adapter, 10)) };
        // SAFETY: `DxgiAdapterDesc1` is a plain-old-data Win32 struct.
        let mut desc: DxgiAdapterDesc1 = unsafe { core::mem::zeroed() };
        // SAFETY: `adapter` and `desc` pointers are valid for the call.
        let mut out = if unsafe { get_desc1(adapter, &mut desc) } == 0 {
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len])
                .trim()
                .to_owned();
            DxgiResult {
                adapter_name: (!name.is_empty()).then_some(name),
                dedicated_video: desc.DedicatedVideoMemory as u64,
                dedicated_system: desc.DedicatedSystemMemory as u64,
                shared_system: desc.SharedSystemMemory as u64,
                local_budget: 0,
                local_usage: 0,
            }
        } else {
            // SAFETY: `adapter` and `factory` are live COM pointers released once on failure.
            unsafe {
                com_release(adapter);
                com_release(factory);
            }
            return None;
        };

        // IUnknown::QueryInterface for IDXGIAdapter3 = {645967A4-1392-4310-A798-8053CE3E93FD}
        type QueryInterfaceFn =
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
        let qi: QueryInterfaceFn = unsafe { core::mem::transmute(com_vtbl_slot(adapter, 0)) };
        let iid_adapter3 = Guid {
            data1: 0x6459_67a4,
            data2: 0x1392,
            data3: 0x4310,
            data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
        };
        let mut adapter3: *mut c_void = ptr::null_mut();
        if unsafe { qi(adapter, &iid_adapter3, &mut adapter3) } == 0 && !adapter3.is_null() {
            // IDXGIAdapter3::QueryVideoMemoryInfo is vtable slot 14.
            type QueryVideoMemFn = unsafe extern "system" fn(
                *mut c_void,
                u32,
                i32,
                *mut DxgiQueryVideoMemoryInfo,
            ) -> i32;
            let qvmi: QueryVideoMemFn =
                unsafe { core::mem::transmute(com_vtbl_slot(adapter3, 14)) };
            let mut info = DxgiQueryVideoMemoryInfo::default();
            if unsafe { qvmi(adapter3, 0, 0, &mut info) } == 0 {
                out.local_budget = info.Budget;
                out.local_usage = info.CurrentUsage;
            }
            unsafe { com_release(adapter3) };
        }

        unsafe {
            com_release(adapter);
            com_release(factory);
        }
        Some(out)
    }

    fn query_vulkan_device_local_heap() -> Option<u64> {
        let dll_name = wide_nul("vulkan-1.dll");
        let lib = LibGuard(unsafe { LoadLibraryW(dll_name.as_ptr()) });
        if lib.0.is_null() {
            return None;
        }
        let p_create = unsafe { GetProcAddress(lib.0, c"vkCreateInstance".as_ptr()) };
        let p_destroy = unsafe { GetProcAddress(lib.0, c"vkDestroyInstance".as_ptr()) };
        let p_enum = unsafe { GetProcAddress(lib.0, c"vkEnumeratePhysicalDevices".as_ptr()) };
        let p_mem_props =
            unsafe { GetProcAddress(lib.0, c"vkGetPhysicalDeviceMemoryProperties".as_ptr()) };
        let p_dev_props =
            unsafe { GetProcAddress(lib.0, c"vkGetPhysicalDeviceProperties".as_ptr()) };
        if p_create.is_null() || p_destroy.is_null() || p_enum.is_null() || p_mem_props.is_null() {
            return None;
        }

        type VkCreateInstanceFn = unsafe extern "system" fn(
            *const VkInstanceCreateInfo,
            *const c_void,
            *mut *mut c_void,
        ) -> i32;
        type VkDestroyInstanceFn = unsafe extern "system" fn(*mut c_void, *const c_void);
        type VkEnumPhysicalDevicesFn =
            unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
        type VkGetMemPropsFn =
            unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);
        type VkGetDevPropsFn = unsafe extern "system" fn(*mut c_void, *mut u8);

        let vk_create: VkCreateInstanceFn = unsafe { core::mem::transmute(p_create) };
        let vk_destroy: VkDestroyInstanceFn = unsafe { core::mem::transmute(p_destroy) };
        let vk_enum: VkEnumPhysicalDevicesFn = unsafe { core::mem::transmute(p_enum) };
        let vk_mem_props: VkGetMemPropsFn = unsafe { core::mem::transmute(p_mem_props) };
        let vk_dev_props: Option<VkGetDevPropsFn> = if p_dev_props.is_null() {
            None
        } else {
            Some(unsafe { core::mem::transmute::<*mut c_void, VkGetDevPropsFn>(p_dev_props) })
        };

        let ci = VkInstanceCreateInfo {
            s_type: 1, // VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
            p_next: ptr::null(),
            flags: 0,
            p_application_info: ptr::null(),
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };
        let mut instance: *mut c_void = ptr::null_mut();
        if unsafe { vk_create(&ci, ptr::null(), &mut instance) } != 0 || instance.is_null() {
            return None;
        }

        let mut count: u32 = 0;
        let res = unsafe { vk_enum(instance, &mut count, ptr::null_mut()) };
        if res != 0 || count == 0 {
            unsafe { vk_destroy(instance, ptr::null()) };
            return None;
        }
        let mut devs = vec![ptr::null_mut(); count as usize];
        let res = unsafe { vk_enum(instance, &mut count, devs.as_mut_ptr()) };
        if res != 0 || count == 0 {
            unsafe { vk_destroy(instance, ptr::null()) };
            return None;
        }

        let mut selected_heap: Option<u64> = None;
        for &phys in devs.iter().take(count as usize) {
            if phys.is_null() {
                continue;
            }
            if let Some(get_dev) = vk_dev_props {
                let mut raw_props = [0u8; 2048];
                unsafe { get_dev(phys, raw_props.as_mut_ptr()) };
                let dev_type = u32::from_ne_bytes([
                    raw_props[16],
                    raw_props[17],
                    raw_props[18],
                    raw_props[19],
                ]);
                // Skip VK_PHYSICAL_DEVICE_TYPE_CPU (4) when another device is present.
                if dev_type == 4 && count > 1 {
                    continue;
                }
            }
            let mut props: VkPhysicalDeviceMemoryProperties = unsafe { core::mem::zeroed() };
            unsafe { vk_mem_props(phys, &mut props) };
            let n_heaps = (props.memory_heap_count as usize).min(props.memory_heaps.len());
            let max_local = props.memory_heaps[..n_heaps]
                .iter()
                .filter(|h| (h.flags & 1) != 0) // VK_MEMORY_HEAP_DEVICE_LOCAL_BIT
                .map(|h| h.size)
                .max()
                .unwrap_or(0);
            if max_local > 0 {
                selected_heap = Some(max_local);
                break;
            }
        }

        unsafe { vk_destroy(instance, ptr::null()) };
        selected_heap
    }

    const HKEY_LOCAL_MACHINE: *mut c_void = (0x8000_0002u32 as i32) as isize as *mut c_void;
    const KEY_READ: u32 = 0x20019;
    const KEY_SET_VALUE: u32 = 0x0002;
    const KEY_CREATE_SUB_KEY: u32 = 0x0004;
    const REG_DWORD: u32 = 4;
    const ERROR_SUCCESS: i32 = 0;
    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const ERROR_ACCESS_DENIED: i32 = 5;
    const MEMORY_MANAGER_SUBKEY: &str =
        "SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers\\MemoryManager";
    const VAL_MIN_PCT: &str = "SystemPartitionCommitLimitPercentage";
    const VAL_MAX_PCT: &str = "SystemPartitionCommitLimitPercentageMax";

    type RegOpenKeyExWFn =
        unsafe extern "system" fn(*mut c_void, *const u16, u32, u32, *mut *mut c_void) -> i32;
    type RegCreateKeyExWFn = unsafe extern "system" fn(
        *mut c_void,
        *const u16,
        u32,
        *const u16,
        u32,
        u32,
        *const c_void,
        *mut *mut c_void,
        *mut u32,
    ) -> i32;
    type RegQueryValueExWFn = unsafe extern "system" fn(
        *mut c_void,
        *const u16,
        *mut u32,
        *mut u32,
        *mut u8,
        *mut u32,
    ) -> i32;
    type RegSetValueExWFn =
        unsafe extern "system" fn(*mut c_void, *const u16, u32, u32, *const u8, u32) -> i32;
    type RegDeleteValueWFn = unsafe extern "system" fn(*mut c_void, *const u16) -> i32;
    type RegCloseKeyFn = unsafe extern "system" fn(*mut c_void) -> i32;

    fn query_registry_commit_limits() -> (Option<u32>, Option<u32>) {
        let dll_name = wide_nul("advapi32.dll");
        let lib = LibGuard(unsafe { LoadLibraryW(dll_name.as_ptr()) });
        if lib.0.is_null() {
            return (None, None);
        }
        let p_open = unsafe { GetProcAddress(lib.0, c"RegOpenKeyExW".as_ptr()) };
        let p_query = unsafe { GetProcAddress(lib.0, c"RegQueryValueExW".as_ptr()) };
        let p_close = unsafe { GetProcAddress(lib.0, c"RegCloseKey".as_ptr()) };
        if p_open.is_null() || p_query.is_null() || p_close.is_null() {
            return (None, None);
        }
        let reg_open: RegOpenKeyExWFn = unsafe { core::mem::transmute(p_open) };
        let reg_query: RegQueryValueExWFn = unsafe { core::mem::transmute(p_query) };
        let reg_close: RegCloseKeyFn = unsafe { core::mem::transmute(p_close) };

        let subkey = wide_nul(MEMORY_MANAGER_SUBKEY);
        let mut hkey: *mut c_void = ptr::null_mut();
        if unsafe { reg_open(HKEY_LOCAL_MACHINE, subkey.as_ptr(), 0, KEY_READ, &mut hkey) }
            != ERROR_SUCCESS
            || hkey.is_null()
        {
            return (None, None);
        }

        let read_dword = |name: &str| -> Option<u32> {
            let wname = wide_nul(name);
            let mut val: u32 = 0;
            let mut ty: u32 = 0;
            let mut sz: u32 = core::mem::size_of::<u32>() as u32;
            let rc = unsafe {
                reg_query(
                    hkey,
                    wname.as_ptr(),
                    ptr::null_mut(),
                    &mut ty,
                    (&raw mut val).cast(),
                    &mut sz,
                )
            };
            if rc == ERROR_SUCCESS && ty == REG_DWORD && sz == 4 {
                Some(val)
            } else {
                None
            }
        };

        let min_pct = read_dword(VAL_MIN_PCT);
        let max_pct = read_dword(VAL_MAX_PCT);
        unsafe {
            let _ = reg_close(hkey);
        }
        (min_pct, max_pct)
    }

    pub(super) fn apply_commit_limit_pct(pct: u32) -> Result<()> {
        let dll_name = wide_nul("advapi32.dll");
        let lib = LibGuard(unsafe { LoadLibraryW(dll_name.as_ptr()) });
        if lib.0.is_null() {
            return Err(CoreError::CacheError("failed to load advapi32.dll".into()));
        }
        let p_create = unsafe { GetProcAddress(lib.0, c"RegCreateKeyExW".as_ptr()) };
        let p_set = unsafe { GetProcAddress(lib.0, c"RegSetValueExW".as_ptr()) };
        let p_close = unsafe { GetProcAddress(lib.0, c"RegCloseKey".as_ptr()) };
        if p_create.is_null() || p_set.is_null() || p_close.is_null() {
            return Err(CoreError::CacheError(
                "advapi32 registry symbols missing".into(),
            ));
        }
        let reg_create: RegCreateKeyExWFn = unsafe { core::mem::transmute(p_create) };
        let reg_set: RegSetValueExWFn = unsafe { core::mem::transmute(p_set) };
        let reg_close: RegCloseKeyFn = unsafe { core::mem::transmute(p_close) };

        let subkey = wide_nul(MEMORY_MANAGER_SUBKEY);
        let mut hkey: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            reg_create(
                HKEY_LOCAL_MACHINE,
                subkey.as_ptr(),
                0,
                ptr::null(),
                0,
                KEY_SET_VALUE | KEY_CREATE_SUB_KEY,
                ptr::null(),
                &mut hkey,
                ptr::null_mut(),
            )
        };
        if rc != ERROR_SUCCESS || hkey.is_null() {
            if rc == ERROR_ACCESS_DENIED {
                return Err(CoreError::CacheError(
                    "Administrator elevation is required to write HKLM\\...\\GraphicsDrivers\\MemoryManager (re-run from an elevated PowerShell or use scripts/windows/configure-wddm-memory.ps1)".into(),
                ));
            }
            return Err(CoreError::CacheError(format!(
                "RegCreateKeyExW failed with Win32 error {rc}"
            )));
        }

        let bytes = pct.to_le_bytes();
        for name in [VAL_MIN_PCT, VAL_MAX_PCT] {
            let wname = wide_nul(name);
            let set_rc = unsafe { reg_set(hkey, wname.as_ptr(), 0, REG_DWORD, bytes.as_ptr(), 4) };
            if set_rc != ERROR_SUCCESS {
                unsafe {
                    let _ = reg_close(hkey);
                }
                return Err(CoreError::CacheError(format!(
                    "RegSetValueExW({name}) failed with Win32 error {set_rc}"
                )));
            }
        }
        unsafe {
            let _ = reg_close(hkey);
        }
        Ok(())
    }

    pub(super) fn reset_commit_limit() -> Result<()> {
        let dll_name = wide_nul("advapi32.dll");
        let lib = LibGuard(unsafe { LoadLibraryW(dll_name.as_ptr()) });
        if lib.0.is_null() {
            return Err(CoreError::CacheError("failed to load advapi32.dll".into()));
        }
        let p_open = unsafe { GetProcAddress(lib.0, c"RegOpenKeyExW".as_ptr()) };
        let p_del = unsafe { GetProcAddress(lib.0, c"RegDeleteValueW".as_ptr()) };
        let p_close = unsafe { GetProcAddress(lib.0, c"RegCloseKey".as_ptr()) };
        if p_open.is_null() || p_del.is_null() || p_close.is_null() {
            return Err(CoreError::CacheError(
                "advapi32 registry symbols missing".into(),
            ));
        }
        let reg_open: RegOpenKeyExWFn = unsafe { core::mem::transmute(p_open) };
        let reg_del: RegDeleteValueWFn = unsafe { core::mem::transmute(p_del) };
        let reg_close: RegCloseKeyFn = unsafe { core::mem::transmute(p_close) };

        let subkey = wide_nul(MEMORY_MANAGER_SUBKEY);
        let mut hkey: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            reg_open(
                HKEY_LOCAL_MACHINE,
                subkey.as_ptr(),
                0,
                KEY_SET_VALUE,
                &mut hkey,
            )
        };
        if rc == ERROR_FILE_NOT_FOUND {
            return Ok(());
        }
        if rc != ERROR_SUCCESS || hkey.is_null() {
            if rc == ERROR_ACCESS_DENIED {
                return Err(CoreError::CacheError(
                    "Administrator elevation is required to reset HKLM\\...\\GraphicsDrivers\\MemoryManager".into(),
                ));
            }
            return Err(CoreError::CacheError(format!(
                "RegOpenKeyExW failed with Win32 error {rc}"
            )));
        }

        for name in [VAL_MIN_PCT, VAL_MAX_PCT] {
            let wname = wide_nul(name);
            let del_rc = unsafe { reg_del(hkey, wname.as_ptr()) };
            if del_rc != ERROR_SUCCESS && del_rc != ERROR_FILE_NOT_FOUND {
                unsafe {
                    let _ = reg_close(hkey);
                }
                return Err(CoreError::CacheError(format!(
                    "RegDeleteValueW({name}) failed with Win32 error {del_rc}"
                )));
            }
        }
        unsafe {
            let _ = reg_close(hkey);
        }
        Ok(())
    }

    pub(super) fn detect() -> Option<WddmMemoryInfo> {
        let (total_phys_bytes, avail_phys_bytes) = query_global_memory_status()?;
        let dxgi = query_dxgi();
        let vulkan_device_local_heap_bytes = query_vulkan_device_local_heap();
        let (registry_commit_limit_pct, registry_commit_limit_max_pct) =
            query_registry_commit_limits();
        Some(WddmMemoryInfo {
            total_phys_bytes,
            avail_phys_bytes,
            dxgi_adapter_name: dxgi.as_ref().and_then(|d| d.adapter_name.clone()),
            dxgi_dedicated_video_bytes: dxgi.as_ref().map_or(0, |d| d.dedicated_video),
            dxgi_dedicated_system_bytes: dxgi.as_ref().map_or(0, |d| d.dedicated_system),
            dxgi_shared_system_bytes: dxgi.as_ref().map_or(0, |d| d.shared_system),
            dxgi_local_budget_bytes: dxgi.as_ref().map_or(0, |d| d.local_budget),
            dxgi_local_usage_bytes: dxgi.as_ref().map_or(0, |d| d.local_usage),
            vulkan_device_local_heap_bytes,
            registry_commit_limit_pct,
            registry_commit_limit_max_pct,
        })
    }
}
mod budget;
mod channel;
mod config;
#[cfg(test)]
mod tests;
mod topology;
mod wddm;

pub use budget::MemoryBudget;
pub use channel::{
    DirectBlockChannel, PromotionPolicy, RamLruChannel, TierBlockChannel, TierChannelBuilder,
    TierChannelInfo, TierChannelRegistry, TierChannelStats, TieredBlockCascade,
};
pub use config::{
    MemoryTierPolicy, MemoryTiersConfig, SpillAccessPath, SpillTierConfig, SpillTierKind,
    apply_memory_config_to_graph,
};
pub use topology::ChannelInfo;
pub use topology::DimmInfo;
pub use topology::MemoryTopology;
pub use topology::parse_memory_channels_override;
pub use topology::parse_smbios_type17;
pub use wddm::WddmMemoryInfo;
pub use wddm::apply_wddm_commit_limit_pct;
pub use wddm::reset_wddm_commit_limit;
