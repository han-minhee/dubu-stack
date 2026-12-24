use super::comm::*;
use super::handshake::establish_base_mesh;
use super::*;
use crate::dist::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use crate::dist::{CommBackend, WireDType};
use std::io::{Read, Write};
use std::net::TcpListener;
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
                let raw = establish_base_mesh(
                    r,
                    2,
                    &listener,
                    &all_peers,
                    &ctrl,
                    Duration::from_secs(10),
                    r != 0,
                )
                .unwrap();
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
