use super::*;
use crate::dist::types::TransportKind;
use std::mem::{align_of, offset_of, size_of};
use std::net::Ipv4Addr;

#[test]
fn guid_constants_match_windows_usb4_rdma_v011() {
    assert_eq!(
        CLSID_ND_USB4_PROVIDER.to_le_bytes(),
        [
            0x48, 0x48, 0x6a, 0x1f, 0x04, 0x5d, 0x77, 0x4c, 0xb9, 0x6c, 0x4a, 0xb2, 0x8a, 0x39,
            0x44, 0x9d
        ]
    );
    assert_eq!(
        IID_IND2_PROVIDER,
        Guid::from_fields(
            0x49ea_e6c1,
            0x76c4,
            0x46d0,
            [0x80, 0x03, 0x5c, 0x2e, 0xaa, 0x2c, 0x9a, 0x8e]
        )
    );
    assert_eq!(
        IID_IND2_QUEUE_PAIR,
        Guid::from_fields(
            0xeef2_f332,
            0xb75d,
            0x4063,
            [0xbc, 0xe3, 0x3a, 0x0b, 0xad, 0x2d, 0x02, 0xce]
        )
    );
}

#[test]
fn vtable_slot_counts_and_struct_layouts_match_ndspi() {
    let ptr = size_of::<usize>();
    assert_eq!(size_of::<ffi::IUnknownVtbl>() / ptr, 3);
    assert_eq!(size_of::<ffi::IND2ProviderVtbl>() / ptr, 6);
    assert_eq!(size_of::<ffi::IND2AdapterVtbl>() / ptr, 14);
    assert_eq!(size_of::<ffi::IND2CompletionQueueVtbl>() / ptr, 9);
    assert_eq!(size_of::<ffi::IND2MemoryRegionVtbl>() / ptr, 9);
    assert_eq!(size_of::<ffi::IND2QueuePairVtbl>() / ptr, 10);
    assert_eq!(size_of::<ffi::IND2ConnectorVtbl>() / ptr, 16);
    assert_eq!(size_of::<ffi::IND2ListenerVtbl>() / ptr, 9);

    assert_eq!(size_of::<Nd2Sge>(), 16);
    assert_eq!(size_of::<Nd2Result>(), 32);
    assert_eq!(size_of::<ffi::Overlapped>(), 32);
    assert_eq!(size_of::<Nd2AdapterInfo>(), 96);
    assert_eq!(align_of::<Nd2AdapterInfo>(), 8);
    assert_eq!(offset_of!(Nd2AdapterInfo, adapter_flags), 92);
}

#[test]
fn slash30_and_link_local_overlap_detection() {
    let clean = analyze_addresses(&[
        Ipv4Addr::new(192, 168, 10, 1),
        Ipv4Addr::new(192, 168, 20, 1),
    ]);
    assert!(!clean.has_ambiguous_link_local);
    assert!(clean.overlapping_slash30.is_empty());
    assert!(clean.warnings.is_empty());

    let ambig = analyze_addresses(&[Ipv4Addr::new(169, 254, 1, 2), Ipv4Addr::new(169, 254, 2, 2)]);
    assert!(ambig.has_ambiguous_link_local);
    assert!(!ambig.warnings.is_empty());

    let dup_net = analyze_addresses(&[
        Ipv4Addr::new(192, 168, 10, 1),
        Ipv4Addr::new(192, 168, 10, 2),
    ]);
    assert_eq!(
        dup_net.overlapping_slash30,
        vec![Ipv4Addr::new(192, 168, 10, 0)]
    );
}

#[test]
fn msg_header_and_ring_layout_round_trip() {
    let hdr = Nd2MsgHeader {
        magic: Nd2MsgHeader::MAGIC,
        payload_len: 4096,
        tag: 0x1234_5678_9ABC_DEF0,
    };
    assert_eq!(Nd2MsgHeader::decode(&hdr.encode()).unwrap(), hdr);
    assert!(Nd2MsgHeader::decode(&[0u8; 4]).is_err());

    let layout = Nd2RingLayout::from_config(Nd2LinkConfig {
        slot_bytes: 5000,
        send_depth: 16,
        recv_depth: 16,
    })
    .unwrap();
    assert_eq!(layout.slot_bytes, 8192);
    assert_eq!(layout.total_bytes % RDMA_PAGE_SIZE, 0);
    assert_eq!(layout.max_payload_bytes(), 8192 - Nd2MsgHeader::SIZE);
}

#[test]
fn transport_kind_parses_windows_nd2_aliases() {
    for alias in ["nd2", "windows-nd2", "usb4-nd2", "networkdirect"] {
        assert_eq!(
            TransportKind::parse(alias).unwrap(),
            TransportKind::WindowsNd2
        );
    }
    assert_eq!(TransportKind::WindowsNd2.as_str(), "windows-nd2");
}

#[cfg(not(target_os = "windows"))]
#[test]
fn non_windows_probe_and_connect_return_unsupported() {
    use crate::dist::types::WireDType;
    let rep = probe_nd2();
    assert!(!rep.available);
    assert!(!rep.dll_loaded);
    assert!(rep.reason.is_some());

    let res =
        Nd2Comm::connect_with_capability(0, 2, "127.0.0.1:42100", None, WireDType::Bf16, None);
    assert!(res.is_err());
}
