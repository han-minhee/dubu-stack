use super::comm::*;
use super::handshake::{establish_base_mesh, spawn_pair_relay};
use super::usb4_upgrade::order_usb4_dial_addrs;
use super::*;
use crate::dist::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use crate::dist::net::{PeerLinkKind, Usb4Interface, Usb4LinkKind};
use crate::dist::{CommBackend, WireDType};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::time::Duration;

#[test]
fn tcp_loopback_2node_allreduce_and_send_recv() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr = format!("127.0.0.1:{port}");

    let h0 = std::thread::spawn({
        let addr = addr.clone();
        move || {
            let c = TcpComm::connect(0, 2, &addr, WireDType::Bf16).unwrap();
            let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
            c.all_reduce_sum_f32(&mut v).unwrap();
            c.send_bytes(1, 77, &[10, 20, 30]).unwrap();
            let mut b = [0u8; 4];
            if c.rank() == 0 {
                b = [1, 2, 3, 4];
            }
            c.broadcast_bytes(0, &mut b).unwrap();
            c.barrier().unwrap();
            (v, b)
        }
    });
    let h1 = std::thread::spawn({
        let addr = addr.clone();
        move || {
            let c = TcpComm::connect(1, 2, &addr, WireDType::Bf16).unwrap();
            let mut v = vec![4.0f32, 3.0, 2.0, 1.0];
            c.all_reduce_sum_f32(&mut v).unwrap();
            let mut rx = [0u8; 3];
            c.recv_bytes(0, 77, &mut rx).unwrap();
            assert_eq!(rx, [10, 20, 30]);
            let mut b = [0u8; 4];
            c.broadcast_bytes(0, &mut b).unwrap();
            c.barrier().unwrap();
            (v, b)
        }
    });
    let (v0, b0) = h0.join().unwrap();
    let (v1, b1) = h1.join().unwrap();
    assert_eq!(v0, vec![5.0, 5.0, 5.0, 5.0]);
    assert_eq!(v1, vec![5.0, 5.0, 5.0, 5.0]);
    assert_eq!(b0, [1, 2, 3, 4]);
    assert_eq!(b1, [1, 2, 3, 4]);
}

#[test]
fn tcp_multistream_striped_usb4_ip_loopback_large_exchange() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr = format!("127.0.0.1:{port}");

    // Force 4 stripes via explicit override on 127.0.0.1 and verify 1 MiB P2P + AllReduce + exchange_peer_bytes.
    let opts = TcpConnectOptions {
        allow_usb4_upgrade: true,
        require_usb4_ip: true,
        explicit_usb4_addr: Some("127.0.0.1".to_owned()),
    };

    let addr0 = addr.clone();
    let opts0 = opts.clone();
    let h0 = std::thread::spawn(move || {
        let c = TcpComm::connect_with_options(0, 2, &addr0, WireDType::F32, None, opts0).unwrap();
        assert_eq!(c.transport_name(), "usb4-ip");
        assert_eq!(c.peer_links().len(), 1);
        assert_eq!(c.peer_links()[0].stripes, 4);

        let send_p2p: Vec<u8> = (0..(1024 * 1024)).map(|i| (i % 251) as u8).collect();
        c.send_bytes(1, 0xABCD, &send_p2p).unwrap();

        let mut ex_send = vec![1.0f32; 128 * 1024]; // 512 KiB F32
        c.all_reduce_sum_f32(&mut ex_send).unwrap();
        assert!(ex_send.iter().all(|&x| (x - 3.0).abs() < 1e-6));

        let raw_send = vec![0xAAu8; 512 * 1024];
        let mut raw_recv = vec![0u8; 512 * 1024];
        c.exchange_peer_bytes(&raw_send, &mut raw_recv).unwrap();
        assert!(raw_recv.iter().all(|&b| b == 0x55));
        c.barrier().unwrap();
    });

    let h1 = std::thread::spawn(move || {
        let c = TcpComm::connect_with_options(1, 2, &addr, WireDType::F32, None, opts).unwrap();
        assert_eq!(c.transport_name(), "usb4-ip");
        assert_eq!(c.peer_links()[0].stripes, 4);

        let mut recv_p2p = vec![0u8; 1024 * 1024];
        c.recv_bytes(0, 0xABCD, &mut recv_p2p).unwrap();
        for (i, &b) in recv_p2p.iter().enumerate() {
            assert_eq!(b, (i % 251) as u8);
        }

        let mut ex_send = vec![2.0f32; 128 * 1024];
        c.all_reduce_sum_f32(&mut ex_send).unwrap();
        assert!(ex_send.iter().all(|&x| (x - 3.0).abs() < 1e-6));

        let raw_send = vec![0x55u8; 512 * 1024];
        let mut raw_recv = vec![0u8; 512 * 1024];
        c.exchange_peer_bytes(&raw_send, &mut raw_recv).unwrap();
        assert!(raw_recv.iter().all(|&b| b == 0xAA));
        c.barrier().unwrap();
    });

    h0.join().unwrap();
    h1.join().unwrap();
}

#[test]
fn tcp_reverse_dial_fallback_when_forward_blocked() {
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let b_addr = probe.local_addr().unwrap().to_string();
    drop(probe);

    let handles: Vec<_> = (0..2usize)
        .map(|r| {
            let b_addr = b_addr.clone();
            std::thread::spawn(move || {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let my_addr = listener.local_addr().unwrap().to_string();
                let (all_peers, ctrl) = exchange_peers_with_ctrl(
                    r,
                    2,
                    &b_addr,
                    BootstrapPeer {
                        rank: r,
                        endpoint_handle: [0u8; 20],
                        mr_rkey: 0,
                        mr_len: 0,
                        tcp_addr: my_addr,
                        capability: None,
                    },
                )
                .unwrap();
                let (raw, relayed) = establish_base_mesh(
                    r,
                    2,
                    &listener,
                    &all_peers,
                    &ctrl,
                    Duration::from_secs(10),
                    r != 0,
                )
                .unwrap();
                assert!(!relayed[1 - r]);
                let (mut s, i_dialed) = raw[1 - r]
                    .as_ref()
                    .map(|(s, d)| (s.try_clone().unwrap(), *d))
                    .unwrap();
                assert_eq!(i_dialed, r == 1);
                if r == 0 {
                    s.write_all(b"OK").unwrap();
                } else {
                    let mut b = [0u8; 2];
                    s.read_exact(&mut b).unwrap();
                    assert_eq!(&b, b"OK");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn order_usb4_dial_addrs_prioritizes_link_local_and_deduplicates() {
    let input = vec![
        "10.0.0.5:4000".to_owned(),
        "169.254.127.187:49321".to_owned(),
        "not-an-addr".to_owned(),
        "10.0.0.5:4000".to_owned(),
        "169.254.126.174:49322".to_owned(),
        "169.254.127.187:49321".to_owned(),
    ];
    let ordered = order_usb4_dial_addrs(&input);
    let expected: Vec<SocketAddr> = vec![
        "169.254.127.187:49321".parse().unwrap(),
        "169.254.126.174:49322".parse().unwrap(),
        "10.0.0.5:4000".parse().unwrap(),
    ];
    assert_eq!(ordered, expected);
}

#[test]
fn resolve_usb4_link_speed_uses_primary_local_ip_and_link_local_preference() {
    let make = |name: &str, ip: Ipv4Addr, speed: f64, link_local: bool| Usb4Interface {
        name: name.into(),
        description: String::new(),
        ipv4: ip,
        mtu: 62000,
        link_speed_gbps: speed,
        kind: Usb4LinkKind::WindowsUsb4Net,
        is_link_local: link_local,
        advisory: None,
    };
    let ifaces = vec![
        // Discovery order puts a routable fallback ahead of the direct P2P link.
        make("lan", Ipv4Addr::new(192, 168, 1, 5), 10.0, false),
        make("usb4", Ipv4Addr::new(169, 254, 127, 187), 40.0, true),
    ];
    // Primary stream local address matches the USB4 interface after upgrade.
    assert_eq!(
        resolve_usb4_link_speed_gbps(
            Some(IpAddr::V4(Ipv4Addr::new(169, 254, 127, 187))),
            None,
            &ifaces
        ),
        40.0
    );
    // A stale routable base address would report its own interface speed, not the USB4 link.
    assert_eq!(
        resolve_usb4_link_speed_gbps(
            Some(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 5))),
            None,
            &ifaces
        ),
        10.0
    );
    // Loopback/upgraded endpoints prefer a link-local USB4 interface.
    assert_eq!(
        resolve_usb4_link_speed_gbps(
            Some(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1))),
            Some(IpAddr::V4(Ipv4Addr::new(169, 254, 126, 174))),
            &ifaces
        ),
        40.0
    );
}

#[test]
fn tcp_loopback_usb4_override_primary_stream_reports_link_speed() {
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);
    let addr = format!("127.0.0.1:{port}");
    let opts = TcpConnectOptions {
        allow_usb4_upgrade: true,
        require_usb4_ip: true,
        explicit_usb4_addr: Some("127.0.0.1".to_owned()),
    };

    let addr0 = addr.clone();
    let opts0 = opts.clone();
    let h0 = std::thread::spawn(move || {
        let c = TcpComm::connect_with_options(0, 2, &addr0, WireDType::F32, None, opts0).unwrap();
        assert_eq!(c.transport_name(), "usb4-ip");
        assert_eq!(c.peer_links().len(), 1);
        assert_eq!(c.peer_links()[0].kind, PeerLinkKind::Usb4Ip);
        assert_eq!(c.peer_links()[0].link_speed_gbps, 40.0);
        c.barrier().unwrap();
    });
    let h1 = std::thread::spawn(move || {
        let c = TcpComm::connect_with_options(1, 2, &addr, WireDType::F32, None, opts).unwrap();
        assert_eq!(c.transport_name(), "usb4-ip");
        assert_eq!(c.peer_links()[0].kind, PeerLinkKind::Usb4Ip);
        assert_eq!(c.peer_links()[0].link_speed_gbps, 40.0);
        c.barrier().unwrap();
    });
    h0.join().unwrap();
    h1.join().unwrap();
}

#[test]
fn tcp_3node_rank0_relay_when_workers_mutually_blocked() {
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let b_addr = probe.local_addr().unwrap().to_string();
    drop(probe);

    // Reserve two closed ports so worker-to-worker direct dials (both forward and reverse)
    // fail fast while every worker can still reach rank 0 (simulating two Windows Public FW nodes
    // bridged through macOS rank 0).
    let closed_ports: Vec<u16> = (0..2)
        .map(|_| {
            TcpListener::bind("127.0.0.1:0")
                .unwrap()
                .local_addr()
                .unwrap()
                .port()
        })
        .collect();

    let handles: Vec<_> = (0..3usize)
        .map(|r| {
            let b_addr = b_addr.clone();
            let closed_ports = closed_ports.clone();
            std::thread::spawn(move || {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let my_addr = if r == 0 {
                    listener.local_addr().unwrap().to_string()
                } else {
                    format!("127.0.0.1:{}", closed_ports[r - 1])
                };
                let (all_peers, ctrl) = exchange_peers_with_ctrl(
                    r,
                    3,
                    &b_addr,
                    BootstrapPeer {
                        rank: r,
                        endpoint_handle: [0u8; 20],
                        mr_rkey: 0,
                        mr_len: 0,
                        tcp_addr: my_addr,
                        capability: None,
                    },
                )
                .unwrap();
                let (raw, relayed) = establish_base_mesh(
                    r,
                    3,
                    &listener,
                    &all_peers,
                    &ctrl,
                    Duration::from_secs(10),
                    true,
                )
                .unwrap();
                if r == 0 {
                    assert!(relayed.iter().all(|&x| !x));
                } else {
                    assert!(!relayed[0]);
                    let other = 3 - r;
                    assert!(
                        relayed[other],
                        "expected worker edge {r}<->{other} to relay"
                    );
                    let mut s = raw[other].as_ref().unwrap().0.try_clone().unwrap();
                    if r == 1 {
                        s.write_all(b"HI").unwrap();
                        let mut ack = [0u8; 2];
                        s.read_exact(&mut ack).unwrap();
                        assert_eq!(&ack, b"OK");
                    } else {
                        let mut got = [0u8; 2];
                        s.read_exact(&mut got).unwrap();
                        assert_eq!(&got, b"HI");
                        s.write_all(b"OK").unwrap();
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn tcp_relay_rejects_bad_token_and_pairs_valid_legs() {
    use std::net::TcpStream;

    let rl = TcpListener::bind("127.0.0.1:0").unwrap();
    let r_addr = rl.local_addr().unwrap();
    let token = [0xABu8; 16];
    spawn_pair_relay(rl, 1, 2, token).unwrap();

    // Intruder presenting wrong token is dropped without pairing.
    let mut bad = TcpStream::connect(r_addr).unwrap();
    bad.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut bad_auth = [0u8; 20];
    bad_auth[0..4].copy_from_slice(&1u32.to_le_bytes());
    bad_auth[4..20].copy_from_slice(&[0xCDu8; 16]);
    bad.write_all(&bad_auth).unwrap();
    let mut bad_ack = [0u8; 1];
    assert!(bad.read_exact(&mut bad_ack).is_err());

    // Legitimate legs pair, receive ready ack=1, transfer payload, and propagate EOF cleanly.
    let mut leg1 = TcpStream::connect(r_addr).unwrap();
    let mut leg2 = TcpStream::connect(r_addr).unwrap();
    for (s, r) in [(&mut leg1, 1u32), (&mut leg2, 2u32)] {
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut auth = [0u8; 20];
        auth[0..4].copy_from_slice(&r.to_le_bytes());
        auth[4..20].copy_from_slice(&token);
        s.write_all(&auth).unwrap();
    }
    let mut ack = [0u8; 1];
    leg1.read_exact(&mut ack).unwrap();
    assert_eq!(ack[0], 1);
    leg2.read_exact(&mut ack).unwrap();
    assert_eq!(ack[0], 1);

    leg1.write_all(b"OK").unwrap();
    let mut got = [0u8; 2];
    leg2.read_exact(&mut got).unwrap();
    assert_eq!(&got, b"OK");
    drop(leg1);
    let mut eof = [0u8; 1];
    assert_eq!(leg2.read(&mut eof).unwrap(), 0);
}
