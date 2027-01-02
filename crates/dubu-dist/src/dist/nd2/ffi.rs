//! Exact `#[repr(C)]` NDv2 COM vtables, GUIDs, structs, HRESULTs, and `libloading` loader
//! for `microsoft/windows-usb4-rdma` (`v0.1.1`).

use std::ffi::c_void;
use std::path::PathBuf;

/// Required alignment and MR size granularity for `windows-usb4-rdma` (`RdmaIoctl.h`).
pub const RDMA_PAGE_SIZE: usize = 4096;

/// Provider queue depth limit (`src/ndprov/ndprov.h`).
pub const NDPROV_MAX_QUEUE_DEPTH: u32 = 1024;

/// Completion queue notification modes (`nddef.h`).
pub const ND_CQ_NOTIFY_ERRORS: u32 = 0;
pub const ND_CQ_NOTIFY_ANY: u32 = 1;
pub const ND_CQ_NOTIFY_SOLICITED: u32 = 2;

/// Memory region flags (`nddef.h`). `v0.1.1` only accepts `0` or `ND_MR_FLAG_ALLOW_LOCAL_WRITE`.
pub const ND_MR_FLAG_ALLOW_LOCAL_WRITE: u32 = 0x1;

/// NetworkDirect `HRESULT` status codes (`src/ndutil/ndstatus.mc`).
pub const ND_SUCCESS: i32 = 0x0000_0000;
pub const ND_TIMEOUT: i32 = 0x0000_0102;
pub const ND_PENDING: i32 = 0x0000_0103;
pub const ND_BUFFER_OVERFLOW: i32 = 0x8000_0005u32 as i32;
pub const ND_DEVICE_BUSY: i32 = 0x8000_0011u32 as i32;
pub const ND_NO_MORE_ENTRIES: i32 = 0x8000_001Au32 as i32;
pub const ND_UNSUCCESSFUL: i32 = 0xC000_0001u32 as i32;
pub const ND_ACCESS_VIOLATION: i32 = 0xC000_0005u32 as i32;
pub const ND_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
pub const ND_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
pub const ND_INVALID_DEVICE_REQUEST: i32 = 0xC000_0010u32 as i32;
pub const ND_NO_MEMORY: i32 = 0xC000_0017u32 as i32;
pub const ND_INSUFFICIENT_RESOURCES: i32 = 0xC000_009Au32 as i32;
pub const ND_DEVICE_NOT_READY: i32 = 0xC000_00A3u32 as i32;
pub const ND_IO_TIMEOUT: i32 = 0xC000_00B5u32 as i32;
pub const ND_NOT_SUPPORTED: i32 = 0xC000_00BBu32 as i32;
pub const ND_CANCELED: i32 = 0xC000_0120u32 as i32;
pub const ND_REMOTE_ERROR: i32 = 0xC000_013Du32 as i32;
pub const ND_INVALID_ADDRESS: i32 = 0xC000_0141u32 as i32;
pub const ND_INVALID_DEVICE_STATE: i32 = 0xC000_0184u32 as i32;
pub const ND_INVALID_BUFFER_SIZE: i32 = 0xC000_0206u32 as i32;
pub const ND_CONNECTION_REFUSED: i32 = 0xC000_0236u32 as i32;
pub const ND_CONNECTION_INVALID: i32 = 0xC000_023Au32 as i32;
pub const ND_CONNECTION_ACTIVE: i32 = 0xC000_023Bu32 as i32;
pub const ND_NETWORK_UNREACHABLE: i32 = 0xC000_023Cu32 as i32;
pub const ND_HOST_UNREACHABLE: i32 = 0xC000_023Du32 as i32;
pub const ND_CONNECTION_ABORTED: i32 = 0xC000_0241u32 as i32;
pub const ND_DEVICE_REMOVED: i32 = 0xC000_02B6u32 as i32;

#[inline]
pub const fn hr_is_ok(hr: i32) -> bool {
    hr >= 0
}

pub const fn hr_name(hr: i32) -> &'static str {
    match hr {
        ND_SUCCESS => "ND_SUCCESS",
        ND_TIMEOUT => "ND_TIMEOUT",
        ND_PENDING => "ND_PENDING",
        ND_BUFFER_OVERFLOW => "ND_BUFFER_OVERFLOW",
        ND_DEVICE_BUSY => "ND_DEVICE_BUSY",
        ND_NO_MORE_ENTRIES => "ND_NO_MORE_ENTRIES",
        ND_UNSUCCESSFUL => "ND_UNSUCCESSFUL",
        ND_ACCESS_VIOLATION => "ND_ACCESS_VIOLATION",
        ND_INVALID_HANDLE => "ND_INVALID_HANDLE",
        ND_INVALID_PARAMETER => "ND_INVALID_PARAMETER",
        ND_INVALID_DEVICE_REQUEST => "ND_INVALID_DEVICE_REQUEST",
        ND_NO_MEMORY => "ND_NO_MEMORY",
        ND_INSUFFICIENT_RESOURCES => "ND_INSUFFICIENT_RESOURCES",
        ND_DEVICE_NOT_READY => "ND_DEVICE_NOT_READY",
        ND_IO_TIMEOUT => "ND_IO_TIMEOUT",
        ND_NOT_SUPPORTED => "ND_NOT_SUPPORTED",
        ND_CANCELED => "ND_CANCELED",
        ND_REMOTE_ERROR => "ND_REMOTE_ERROR",
        ND_INVALID_ADDRESS => "ND_INVALID_ADDRESS",
        ND_INVALID_DEVICE_STATE => "ND_INVALID_DEVICE_STATE",
        ND_INVALID_BUFFER_SIZE => "ND_INVALID_BUFFER_SIZE",
        ND_CONNECTION_REFUSED => "ND_CONNECTION_REFUSED",
        ND_CONNECTION_INVALID => "ND_CONNECTION_INVALID",
        ND_CONNECTION_ACTIVE => "ND_CONNECTION_ACTIVE",
        ND_NETWORK_UNREACHABLE => "ND_NETWORK_UNREACHABLE",
        ND_HOST_UNREACHABLE => "ND_HOST_UNREACHABLE",
        ND_CONNECTION_ABORTED => "ND_CONNECTION_ABORTED",
        ND_DEVICE_REMOVED => "ND_DEVICE_REMOVED",
        _ => "HRESULT",
    }
}

/// ABI-compatible Windows `GUID`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    pub const fn from_fields(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }

    pub const fn to_le_bytes(self) -> [u8; 16] {
        let d1 = self.data1.to_le_bytes();
        let d2 = self.data2.to_le_bytes();
        let d3 = self.data3.to_le_bytes();
        [
            d1[0],
            d1[1],
            d1[2],
            d1[3],
            d2[0],
            d2[1],
            d3[0],
            d3[1],
            self.data4[0],
            self.data4[1],
            self.data4[2],
            self.data4[3],
            self.data4[4],
            self.data4[5],
            self.data4[6],
            self.data4[7],
        ]
    }
}

// Verified 1:1 against src/ndprov/ndprov.h and src/ndutil/ndspi.h.
pub const CLSID_ND_USB4_PROVIDER: Guid = Guid::from_fields(
    0x1f6a_4848,
    0x5d04,
    0x4c77,
    [0xb9, 0x6c, 0x4a, 0xb2, 0x8a, 0x39, 0x44, 0x9d],
);
pub const IID_IUNKNOWN: Guid = Guid::from_fields(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
pub const IID_IND2_OVERLAPPED: Guid = Guid::from_fields(
    0xabf7_2719,
    0xb016,
    0x4a40,
    [0xa6, 0xf7, 0x62, 0x27, 0x91, 0xa7, 0x04, 0x4c],
);
pub const IID_IND2_COMPLETION_QUEUE: Guid = Guid::from_fields(
    0x20cc_445e,
    0x64a0,
    0x4cbb,
    [0xaa, 0x75, 0xf6, 0xa7, 0x25, 0x1f, 0xda, 0x9e],
);
pub const IID_IND2_SHARED_RECEIVE_QUEUE: Guid = Guid::from_fields(
    0xaabd_67dc,
    0x459a,
    0x4db1,
    [0x82, 0x6b, 0x56, 0xcf, 0xcc, 0x27, 0x88, 0x83],
);
pub const IID_IND2_MEMORY_WINDOW: Guid = Guid::from_fields(
    0x070f_e1f5,
    0x0ab5,
    0x4361,
    [0x88, 0xdb, 0x97, 0x4b, 0xa7, 0x04, 0xd4, 0xb9],
);
pub const IID_IND2_MEMORY_REGION: Guid = Guid::from_fields(
    0x55df_ea2f,
    0xbc56,
    0x4982,
    [0x8a, 0x45, 0x03, 0x01, 0xbe, 0x46, 0xc4, 0x13],
);
pub const IID_IND2_QUEUE_PAIR: Guid = Guid::from_fields(
    0xeef2_f332,
    0xb75d,
    0x4063,
    [0xbc, 0xe3, 0x3a, 0x0b, 0xad, 0x2d, 0x02, 0xce],
);
pub const IID_IND2_CONNECTOR: Guid = Guid::from_fields(
    0x7dd6_15c4,
    0x6b4c,
    0x4866,
    [0x95, 0x0c, 0xf3, 0xb1, 0xd2, 0x5a, 0x53, 0x02],
);
pub const IID_IND2_LISTENER: Guid = Guid::from_fields(
    0x65d2_3d83,
    0x3a57,
    0x4e02,
    [0x86, 0xa4, 0x35, 0x01, 0x65, 0xc2, 0xd1, 0x30],
);
pub const IID_IND2_ADAPTER: Guid = Guid::from_fields(
    0xd89c_798c,
    0x4823,
    0x4d69,
    [0x84, 0x6c, 0xdf, 0xdc, 0xcf, 0xf9, 0xe5, 0xf3],
);
pub const IID_IND2_PROVIDER: Guid = Guid::from_fields(
    0x49ea_e6c1,
    0x76c4,
    0x46d0,
    [0x80, 0x03, 0x5c, 0x2e, 0xaa, 0x2c, 0x9a, 0x8e],
);

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nd2RequestType {
    Receive = 0,
    Send = 1,
    Bind = 2,
    Invalidate = 3,
    Read = 4,
    Write = 5,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nd2AdapterInfo {
    pub info_version: u32,
    pub vendor_id: u16,
    pub device_id: u16,
    pub adapter_id: u64,
    pub max_registration_size: usize,
    pub max_window_size: usize,
    pub max_initiator_sge: u32,
    pub max_receive_sge: u32,
    pub max_read_sge: u32,
    pub max_transfer_length: u32,
    pub max_inline_data_size: u32,
    pub max_inbound_read_limit: u32,
    pub max_outbound_read_limit: u32,
    pub max_receive_queue_depth: u32,
    pub max_initiator_queue_depth: u32,
    pub max_shared_receive_queue_depth: u32,
    pub max_completion_queue_depth: u32,
    pub inline_request_threshold: u32,
    pub large_request_threshold: u32,
    pub max_caller_data: u32,
    pub max_callee_data: u32,
    pub adapter_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Nd2Result {
    pub status: i32,
    pub bytes_transferred: u32,
    pub queue_pair_context: *mut c_void,
    pub request_context: *mut c_void,
    pub request_type: u32,
}

impl Default for Nd2Result {
    fn default() -> Self {
        Self {
            status: 0,
            bytes_transferred: 0,
            queue_pair_context: std::ptr::null_mut(),
            request_context: std::ptr::null_mut(),
            request_type: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Nd2Sge {
    pub buffer: *mut c_void,
    pub buffer_length: u32,
    pub memory_region_token: u32,
}

impl Default for Nd2Sge {
    fn default() -> Self {
        Self {
            buffer: std::ptr::null_mut(),
            buffer_length: 0,
            memory_region_token: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SockAddrIn {
    pub sin_family: u16,
    pub sin_port: u16,
    pub sin_addr: [u8; 4],
    pub sin_zero: [u8; 8],
}

impl SockAddrIn {
    pub const AF_INET: u16 = 2;

    pub fn new(ip: std::net::Ipv4Addr, port: u16) -> Self {
        Self {
            sin_family: Self::AF_INET,
            sin_port: port.to_be(),
            sin_addr: ip.octets(),
            sin_zero: [0; 8],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SocketAddress {
    pub lp_sockaddr: *mut c_void,
    pub i_sockaddr_length: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SocketAddressList {
    pub i_address_count: i32,
    pub address: [SocketAddress; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: *mut c_void,
}

impl Default for Overlapped {
    fn default() -> Self {
        Self {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: std::ptr::null_mut(),
        }
    }
}

pub type DllGetClassObjectFn =
    unsafe extern "system" fn(rclsid: *const Guid, riid: *const Guid, ppv: *mut *mut c_void) -> i32;

#[repr(C)]
pub struct IUnknownVtbl {
    pub query_interface: unsafe extern "system" fn(
        this: *mut c_void,
        riid: *const Guid,
        ppv_obj: *mut *mut c_void,
    ) -> i32,
    pub add_ref: unsafe extern "system" fn(this: *mut c_void) -> u32,
    pub release: unsafe extern "system" fn(this: *mut c_void) -> u32,
}

#[repr(C)]
pub struct IND2ProviderVtbl {
    pub base: IUnknownVtbl,
    pub query_address_list: unsafe extern "system" fn(
        this: *mut IND2Provider,
        address_list: *mut SocketAddressList,
        cb_address_list: *mut u32,
    ) -> i32,
    pub resolve_address: unsafe extern "system" fn(
        this: *mut IND2Provider,
        address: *const SockAddrIn,
        cb_address: u32,
        adapter_id: *mut u64,
    ) -> i32,
    pub open_adapter: unsafe extern "system" fn(
        this: *mut IND2Provider,
        iid: *const Guid,
        adapter_id: u64,
        pp_adapter: *mut *mut c_void,
    ) -> i32,
}

#[repr(C)]
pub struct IND2Provider {
    pub vtbl: *const IND2ProviderVtbl,
}

#[repr(C)]
pub struct IND2AdapterVtbl {
    pub base: IUnknownVtbl,
    pub create_overlapped_file: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        ph_overlapped_file: *mut *mut c_void,
    ) -> i32,
    pub query: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        info: *mut Nd2AdapterInfo,
        cb_info: *mut u32,
    ) -> i32,
    pub query_address_list: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        address_list: *mut SocketAddressList,
        cb_address_list: *mut u32,
    ) -> i32,
    pub create_completion_queue: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        h_overlapped_file: *mut c_void,
        queue_depth: u32,
        group: u16,
        affinity: usize,
        pp_cq: *mut *mut c_void,
    ) -> i32,
    pub create_memory_region: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        h_overlapped_file: *mut c_void,
        pp_mr: *mut *mut c_void,
    ) -> i32,
    pub create_memory_window: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        pp_mw: *mut *mut c_void,
    ) -> i32,
    pub create_shared_receive_queue: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        h_overlapped_file: *mut c_void,
        queue_depth: u32,
        max_request_sge: u32,
        notify_threshold: u32,
        group: u16,
        affinity: usize,
        pp_srq: *mut *mut c_void,
    ) -> i32,
    #[allow(clippy::too_many_arguments)]
    pub create_queue_pair: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        recv_cq: *mut c_void,
        init_cq: *mut c_void,
        context: *mut c_void,
        recv_depth: u32,
        init_depth: u32,
        max_recv_sge: u32,
        max_init_sge: u32,
        inline_data_size: u32,
        pp_qp: *mut *mut c_void,
    ) -> i32,
    #[allow(clippy::too_many_arguments)]
    pub create_queue_pair_with_srq: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        recv_cq: *mut c_void,
        init_cq: *mut c_void,
        srq: *mut c_void,
        context: *mut c_void,
        init_depth: u32,
        max_init_sge: u32,
        inline_data_size: u32,
        pp_qp: *mut *mut c_void,
    ) -> i32,
    pub create_connector: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        h_overlapped_file: *mut c_void,
        pp_connector: *mut *mut c_void,
    ) -> i32,
    pub create_listener: unsafe extern "system" fn(
        this: *mut IND2Adapter,
        iid: *const Guid,
        h_overlapped_file: *mut c_void,
        pp_listener: *mut *mut c_void,
    ) -> i32,
}

#[repr(C)]
pub struct IND2Adapter {
    pub vtbl: *const IND2AdapterVtbl,
}

#[repr(C)]
pub struct IND2OverlappedVtbl {
    pub base: IUnknownVtbl,
    pub cancel_overlapped_requests: unsafe extern "system" fn(this: *mut c_void) -> i32,
    pub get_overlapped_result:
        unsafe extern "system" fn(this: *mut c_void, overlapped: *mut Overlapped, wait: i32) -> i32,
}

#[repr(C)]
pub struct IND2CompletionQueueVtbl {
    pub base: IND2OverlappedVtbl,
    pub get_notify_affinity: unsafe extern "system" fn(
        this: *mut IND2CompletionQueue,
        group: *mut u16,
        affinity: *mut usize,
    ) -> i32,
    pub resize: unsafe extern "system" fn(this: *mut IND2CompletionQueue, queue_depth: u32) -> i32,
    pub notify: unsafe extern "system" fn(
        this: *mut IND2CompletionQueue,
        notify_type: u32,
        overlapped: *mut Overlapped,
    ) -> i32,
    pub get_results: unsafe extern "system" fn(
        this: *mut IND2CompletionQueue,
        results: *mut Nd2Result,
        n_results: u32,
    ) -> u32,
}

#[repr(C)]
pub struct IND2CompletionQueue {
    pub vtbl: *const IND2CompletionQueueVtbl,
}

#[repr(C)]
pub struct IND2MemoryRegionVtbl {
    pub base: IND2OverlappedVtbl,
    pub register: unsafe extern "system" fn(
        this: *mut IND2MemoryRegion,
        buffer: *const c_void,
        cb_buffer: usize,
        flags: u32,
        overlapped: *mut Overlapped,
    ) -> i32,
    pub deregister:
        unsafe extern "system" fn(this: *mut IND2MemoryRegion, overlapped: *mut Overlapped) -> i32,
    pub get_local_token: unsafe extern "system" fn(this: *mut IND2MemoryRegion) -> u32,
    pub get_remote_token: unsafe extern "system" fn(this: *mut IND2MemoryRegion) -> u32,
}

#[repr(C)]
pub struct IND2MemoryRegion {
    pub vtbl: *const IND2MemoryRegionVtbl,
}

#[repr(C)]
pub struct IND2QueuePairVtbl {
    pub base: IUnknownVtbl,
    pub flush: unsafe extern "system" fn(this: *mut IND2QueuePair) -> i32,
    pub send: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        sge: *const Nd2Sge,
        n_sge: u32,
        flags: u32,
    ) -> i32,
    pub receive: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        sge: *const Nd2Sge,
        n_sge: u32,
    ) -> i32,
    pub bind: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        mr: *mut c_void,
        mw: *mut c_void,
        buffer: *const c_void,
        cb_buffer: usize,
        flags: u32,
    ) -> i32,
    pub invalidate: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        mw: *mut c_void,
        flags: u32,
    ) -> i32,
    pub read: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        sge: *const Nd2Sge,
        n_sge: u32,
        remote_address: u64,
        remote_token: u32,
        flags: u32,
    ) -> i32,
    pub write: unsafe extern "system" fn(
        this: *mut IND2QueuePair,
        request_context: *mut c_void,
        sge: *const Nd2Sge,
        n_sge: u32,
        remote_address: u64,
        remote_token: u32,
        flags: u32,
    ) -> i32,
}

#[repr(C)]
pub struct IND2QueuePair {
    pub vtbl: *const IND2QueuePairVtbl,
}

#[repr(C)]
pub struct IND2ConnectorVtbl {
    pub base: IND2OverlappedVtbl,
    pub bind: unsafe extern "system" fn(
        this: *mut IND2Connector,
        address: *const SockAddrIn,
        cb_address: u32,
    ) -> i32,
    #[allow(clippy::too_many_arguments)]
    pub connect: unsafe extern "system" fn(
        this: *mut IND2Connector,
        qp: *mut c_void,
        dest_address: *const SockAddrIn,
        cb_dest_address: u32,
        inbound_read_limit: u32,
        outbound_read_limit: u32,
        private_data: *const c_void,
        cb_private_data: u32,
        overlapped: *mut Overlapped,
    ) -> i32,
    pub complete_connect:
        unsafe extern "system" fn(this: *mut IND2Connector, overlapped: *mut Overlapped) -> i32,
    pub accept: unsafe extern "system" fn(
        this: *mut IND2Connector,
        qp: *mut c_void,
        inbound_read_limit: u32,
        outbound_read_limit: u32,
        private_data: *const c_void,
        cb_private_data: u32,
        overlapped: *mut Overlapped,
    ) -> i32,
    pub reject: unsafe extern "system" fn(
        this: *mut IND2Connector,
        private_data: *const c_void,
        cb_private_data: u32,
    ) -> i32,
    pub get_read_limits: unsafe extern "system" fn(
        this: *mut IND2Connector,
        inbound: *mut u32,
        outbound: *mut u32,
    ) -> i32,
    pub get_private_data: unsafe extern "system" fn(
        this: *mut IND2Connector,
        private_data: *mut c_void,
        cb_private_data: *mut u32,
    ) -> i32,
    pub get_local_address: unsafe extern "system" fn(
        this: *mut IND2Connector,
        address: *mut SockAddrIn,
        cb_address: *mut u32,
    ) -> i32,
    pub get_peer_address: unsafe extern "system" fn(
        this: *mut IND2Connector,
        address: *mut SockAddrIn,
        cb_address: *mut u32,
    ) -> i32,
    pub notify_disconnect:
        unsafe extern "system" fn(this: *mut IND2Connector, overlapped: *mut Overlapped) -> i32,
    pub disconnect:
        unsafe extern "system" fn(this: *mut IND2Connector, overlapped: *mut Overlapped) -> i32,
}

#[repr(C)]
pub struct IND2Connector {
    pub vtbl: *const IND2ConnectorVtbl,
}

#[repr(C)]
pub struct IND2ListenerVtbl {
    pub base: IND2OverlappedVtbl,
    pub bind: unsafe extern "system" fn(
        this: *mut IND2Listener,
        address: *const SockAddrIn,
        cb_address: u32,
    ) -> i32,
    pub listen: unsafe extern "system" fn(this: *mut IND2Listener, backlog: u32) -> i32,
    pub get_local_address: unsafe extern "system" fn(
        this: *mut IND2Listener,
        address: *mut SockAddrIn,
        cb_address: *mut u32,
    ) -> i32,
    pub get_connection_request: unsafe extern "system" fn(
        this: *mut IND2Listener,
        connector: *mut c_void,
        overlapped: *mut Overlapped,
    ) -> i32,
}

#[repr(C)]
pub struct IND2Listener {
    pub vtbl: *const IND2ListenerVtbl,
}

/// Ordered candidate DLL paths: `USB4_NDPROV_PATH`, `DUBU_NDPROV_PATH`, default install, `PATH`.
pub fn candidate_ndprov_paths() -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(4);
    for key in [super::ENV_NDPROV_PATH, super::ENV_DUBU_NDPROV_PATH] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                out.push(PathBuf::from(trimmed));
            }
        }
    }
    let default = PathBuf::from(super::DEFAULT_NDPROV_PATH);
    if !out.contains(&default) {
        out.push(default);
    }
    let bare = PathBuf::from("ndprov.dll");
    if !out.contains(&bare) {
        out.push(bare);
    }
    out
}

#[cfg(target_os = "windows")]
pub struct LoadedNd2Provider {
    pub dll_path: PathBuf,
    provider: *mut IND2Provider,
    _lib: libloading::Library,
}

// SAFETY: `IND2Provider` methods are thread-safe per `ndprov.cpp` SRW locking.
#[cfg(target_os = "windows")]
unsafe impl Send for LoadedNd2Provider {}
// SAFETY: Shared references only call thread-safe provider query methods.
#[cfg(target_os = "windows")]
unsafe impl Sync for LoadedNd2Provider {}

#[cfg(target_os = "windows")]
impl LoadedNd2Provider {
    pub fn load() -> crate::dist::Result<Self> {
        let mut errors = Vec::new();
        for path in candidate_ndprov_paths() {
            match Self::load_from(&path) {
                Ok(p) => return Ok(p),
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            }
        }
        Err(crate::dist::DistError::Unsupported(format!(
            "failed to load ndprov.dll ({})",
            errors.join("; ")
        )))
    }

    pub fn load_from(path: &std::path::Path) -> crate::dist::Result<Self> {
        // SAFETY: Caller supplies a candidate path to the registered NDv2 provider DLL.
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| {
            crate::dist::DistError::Unsupported(format!("Library::new failed: {e}"))
        })?;
        // SAFETY: `DllGetClassObject` is exported with `STDAPICALLTYPE` per `ndprov.def`.
        let get_class_obj: libloading::Symbol<'_, DllGetClassObjectFn> =
            unsafe { lib.get(b"DllGetClassObject\0") }.map_err(|e| {
                crate::dist::DistError::Unsupported(format!("missing DllGetClassObject: {e}"))
            })?;
        let mut ppv: *mut c_void = std::ptr::null_mut();
        // SAFETY: `windows-usb4-rdma` v0.1.1 returns `IND2Provider*` directly for `IID_IND2Provider`
        // (verified in `src/ndprov/dllmain.cpp`). `ppv` is initialized to null and owned on `S_OK`.
        let hr = unsafe { get_class_obj(&CLSID_ND_USB4_PROVIDER, &IID_IND2_PROVIDER, &mut ppv) };
        if !hr_is_ok(hr) || ppv.is_null() {
            return Err(crate::dist::DistError::Unsupported(format!(
                "DllGetClassObject failed: {} (0x{:08X})",
                hr_name(hr),
                hr as u32
            )));
        }
        Ok(Self {
            dll_path: path.to_path_buf(),
            provider: ppv.cast::<IND2Provider>(),
            _lib: lib,
        })
    }

    pub fn as_ptr(&self) -> *mut IND2Provider {
        self.provider
    }

    pub fn query_ipv4_addresses(&self) -> crate::dist::Result<Vec<std::net::Ipv4Addr>> {
        let mut cb: u32 = 0;
        // SAFETY: Null buffer queries the required byte size.
        let hr = unsafe {
            ((*(*self.provider).vtbl).query_address_list)(
                self.provider,
                std::ptr::null_mut(),
                &mut cb,
            )
        };
        if hr != ND_BUFFER_OVERFLOW && !hr_is_ok(hr) {
            return Err(crate::dist::DistError::Protocol(format!(
                "QueryAddressList sizing failed: {} (0x{:08X})",
                hr_name(hr),
                hr as u32
            )));
        }
        if cb == 0 {
            return Ok(Vec::new());
        }
        let mut buf = vec![0u64; (cb as usize).div_ceil(8)];
        // SAFETY: `buf` is 8-byte aligned and holds at least `cb` bytes.
        let hr = unsafe {
            ((*(*self.provider).vtbl).query_address_list)(
                self.provider,
                buf.as_mut_ptr().cast::<SocketAddressList>(),
                &mut cb,
            )
        };
        if !hr_is_ok(hr) {
            return Err(crate::dist::DistError::Protocol(format!(
                "QueryAddressList failed: {} (0x{:08X})",
                hr_name(hr),
                hr as u32
            )));
        }
        let list_ptr = buf.as_ptr().cast::<SocketAddressList>();
        // SAFETY: Provider initialized `i_address_count` entries in `buf`.
        let count = unsafe { (*list_ptr).i_address_count.max(0) as usize };
        let base_addr = unsafe { std::ptr::addr_of!((*list_ptr).address) }.cast::<SocketAddress>();
        let mut addrs = Vec::with_capacity(count);
        for i in 0..count {
            // SAFETY: Bounded by `i_address_count`.
            let entry = unsafe { *base_addr.add(i) };
            if entry.lp_sockaddr.is_null()
                || (entry.i_sockaddr_length as usize) < std::mem::size_of::<SockAddrIn>()
            {
                continue;
            }
            // SAFETY: Non-null and length >= sizeof(SockAddrIn).
            let sin = unsafe { *entry.lp_sockaddr.cast::<SockAddrIn>() };
            if sin.sin_family == SockAddrIn::AF_INET {
                addrs.push(std::net::Ipv4Addr::from(sin.sin_addr));
            }
        }
        Ok(addrs)
    }

    pub fn resolve_address(&self, ip: std::net::Ipv4Addr) -> crate::dist::Result<u64> {
        let sin = SockAddrIn::new(ip, 0);
        let mut adapter_id: u64 = 0;
        // SAFETY: `sin` is valid for `size_of::<SockAddrIn>()` bytes and `adapter_id` is writable.
        let hr = unsafe {
            ((*(*self.provider).vtbl).resolve_address)(
                self.provider,
                &sin,
                std::mem::size_of::<SockAddrIn>() as u32,
                &mut adapter_id,
            )
        };
        if !hr_is_ok(hr) {
            return Err(crate::dist::DistError::Protocol(format!(
                "ResolveAddress({ip}) failed: {} (0x{:08X})",
                hr_name(hr),
                hr as u32
            )));
        }
        Ok(adapter_id)
    }
}

#[cfg(target_os = "windows")]
impl Drop for LoadedNd2Provider {
    fn drop(&mut self) {
        if !self.provider.is_null() {
            // SAFETY: Release runs while `_lib` is still mapped.
            unsafe {
                ((*(*self.provider).vtbl).base.release)(self.provider.cast::<c_void>());
            }
            self.provider = std::ptr::null_mut();
        }
    }
}
