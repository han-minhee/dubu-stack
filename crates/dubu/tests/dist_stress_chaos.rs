use std::io::Write;
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dubu::tooling::dist::bootstrap::{BootstrapPeer, exchange_peers_with_ctrl};
use dubu::tooling::dist::inproc::create_inproc_world;
use dubu::tooling::dist::tcp::TcpComm;
use dubu::tooling::dist::{CommBackend, DistError, WireDType, WorkerCommand, argmax_better};

fn free_loopback_addr() -> String {
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    probe.local_addr().unwrap().to_string()
}

#[test]
fn bootstrap_ignores_stray_http_and_invalid_rank_frames() {
    let addr = free_loopback_addr();
    let make_peer = |rank: usize| BootstrapPeer {
        rank,
        endpoint_handle: [rank as u8; 20],
        mr_rkey: rank as u64 + 1,
        mr_len: 1024,
        tcp_addr: String::new(),
        capability: None,
    };

    let addr0 = addr.clone();
    let addr_chaos = addr.clone();
    let t0 = std::thread::spawn(move || {
        let (peers, ctrl) = exchange_peers_with_ctrl(0, 2, &addr0, make_peer(0)).unwrap();
        assert_eq!(peers.len(), 2);
        ctrl.barrier().unwrap();
    });

    // Inject both a stray HTTP probe and a syntactically valid BootstrapPeer claiming rank=99 (and rank=0).
    let t_chaos = std::thread::spawn(move || {
        for _ in 0..50 {
            if let Ok(mut s) = TcpStream::connect(&addr_chaos) {
                let _ = s.write_all(b"GET / HTTP/1.0\r\n\r\n");
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        for bogus_rank in [0usize, 99usize] {
            if let Ok(mut s) = TcpStream::connect(&addr_chaos) {
                let encoded = make_peer(bogus_rank).encode();
                let len = (encoded.len() as u32).to_le_bytes();
                let _ = s.write_all(&len);
                let _ = s.write_all(&encoded);
                let _ = s.flush();
            }
        }
    });
    t_chaos.join().unwrap();

    let t1 = std::thread::spawn(move || {
        let (peers, ctrl) = exchange_peers_with_ctrl(1, 2, &addr, make_peer(1)).unwrap();
        assert_eq!(peers.len(), 2);
        ctrl.barrier().unwrap();
    });

    t0.join().unwrap();
    t1.join().unwrap();
}

#[test]
fn tcp_comm_rejects_mismatched_lengths_and_handles_concurrent_collectives() {
    let addr = free_loopback_addr();
    let addr0 = addr.clone();
    let t0 = std::thread::spawn(move || TcpComm::connect(0, 2, &addr0, WireDType::F32).unwrap());
    let t1 = std::thread::spawn(move || TcpComm::connect(1, 2, &addr, WireDType::F32).unwrap());
    let c0 = Arc::new(t0.join().unwrap());
    let c1 = Arc::new(t1.join().unwrap());

    // 1. Concurrent multi-thread all_reduce_sum_f32 on shared Arc<TcpComm> must never interleave or tear wire frames.
    let mut handles0 = Vec::new();
    let mut handles1 = Vec::new();
    for tid in 0..4usize {
        let c0 = Arc::clone(&c0);
        let c1 = Arc::clone(&c1);
        handles0.push(std::thread::spawn(move || {
            let mut buf0 = vec![2.0f32 + tid as f32; 256];
            c0.all_reduce_sum_f32(&mut buf0).unwrap();
            buf0
        }));
        handles1.push(std::thread::spawn(move || {
            let mut buf1 = vec![1.0f32 + tid as f32; 256];
            c1.all_reduce_sum_f32(&mut buf1).unwrap();
            buf1
        }));
    }
    let mut sum0 = 0.0f32;
    let mut sum1 = 0.0f32;
    for (h0, h1) in handles0.into_iter().zip(handles1) {
        let b0 = h0.join().unwrap();
        let b1 = h1.join().unwrap();
        assert!(
            b0.windows(2).all(|w| w[0] == w[1]),
            "torn payload on rank 0"
        );
        assert!(
            b1.windows(2).all(|w| w[0] == w[1]),
            "torn payload on rank 1"
        );
        sum0 += b0[0];
        sum1 += b1[0];
    }
    assert!((sum0 - sum1).abs() < 1e-4);
    assert!((sum0 - 24.0).abs() < 1e-4);

    // 2. Mismatched slice lengths between peers must return Err(Protocol), not hang.
    let c1_m = Arc::clone(&c1);
    let h_err = std::thread::spawn(move || {
        let mut b1 = vec![1.0f32; 8];
        c1_m.all_reduce_sum_f32(&mut b1)
    });
    let mut b0 = vec![1.0f32; 4];
    let r0 = c0.all_reduce_sum_f32(&mut b0);
    let r1 = h_err.join().unwrap();
    assert!(r0.is_err() || r1.is_err());

    // 3. Tag mismatch on send_bytes/recv_bytes returns Protocol error cleanly.
    let c1_t = Arc::clone(&c1);
    let h_tag = std::thread::spawn(move || {
        let mut out = [0u8; 4];
        c1_t.recv_bytes(0, 99, &mut out)
    });
    c0.send_bytes(1, 42, b"test").unwrap();
    assert!(matches!(h_tag.join().unwrap(), Err(DistError::Protocol(_))));
}

#[test]
fn inproc_peer_drop_wakes_surviving_rank_and_rejects_bad_lengths() {
    let world = create_inproc_world(2, WireDType::F32);
    let c0 = Arc::clone(&world[0]);
    let c1 = Arc::clone(&world[1]);
    drop(world);

    // Mismatched batch argmax returns Err instead of OOB panic.
    let c1_bad = Arc::clone(&c1);
    let h_bad = std::thread::spawn(move || {
        let mut out = [(0.0, 0); 2];
        c1_bad.all_reduce_argmax_batch(&[1.0, 2.0], &[0, 1], &mut out)
    });
    let mut out0 = [(0.0, 0); 4];
    let r0 = c0.all_reduce_argmax_batch(&[1.0, 2.0, 3.0, 4.0], &[0, 1, 2, 3], &mut out0);
    let r1 = h_bad.join().unwrap();
    assert!(r0.is_err() && r1.is_err());

    // Peer drop wakes surviving rank from barrier() without hanging.
    let t_start = Instant::now();
    drop(c1);
    let res = c0.barrier();
    assert!(res.is_err());
    assert!(t_start.elapsed() < Duration::from_secs(2));
}

#[test]
fn nan_argmax_converges_identically_across_inproc_and_tcp() {
    assert!(!argmax_better(f32::NAN, 0, 1.0, 1));
    assert!(argmax_better(1.0, 1, f32::NAN, 0));
    assert!(argmax_better(f32::NAN, 0, f32::NAN, 1));
    assert!(!argmax_better(f32::NAN, 1, f32::NAN, 0));

    // InProcessComm NaN convergence.
    let world = create_inproc_world(2, WireDType::F32);
    let w1 = Arc::clone(&world[1]);
    let h = std::thread::spawn(move || w1.all_reduce_argmax(1.0, 1).unwrap());
    let r0 = world[0].all_reduce_argmax(f32::NAN, 0).unwrap();
    let r1 = h.join().unwrap();
    assert_eq!(r0.1, 1);
    assert_eq!(r1.1, 1);
    assert_eq!(r0.0, 1.0);
    assert_eq!(r1.0, 1.0);

    // TcpComm NaN convergence (both NaN case + mixed NaN/finite case).
    let addr = free_loopback_addr();
    let addr0 = addr.clone();
    let t0 = std::thread::spawn(move || TcpComm::connect(0, 2, &addr0, WireDType::F32).unwrap());
    let t1 = std::thread::spawn(move || TcpComm::connect(1, 2, &addr, WireDType::F32).unwrap());
    let c0 = t0.join().unwrap();
    let c1 = t1.join().unwrap();

    let h_tcp = std::thread::spawn(move || {
        let a = c1.all_reduce_argmax(1.0, 1).unwrap();
        let b = c1.all_reduce_argmax(f32::NAN, 1).unwrap();
        (a, b)
    });
    let a0 = c0.all_reduce_argmax(f32::NAN, 0).unwrap();
    let b0 = c0.all_reduce_argmax(f32::NAN, 0).unwrap();
    let (a1, b1) = h_tcp.join().unwrap();
    assert_eq!((a0.1, a1.1), (1, 1));
    assert_eq!((b0.1, b1.1), (0, 0));
}

#[test]
fn worker_command_decode_rejects_trailing_bytes_and_overflows() {
    assert!(WorkerCommand::decode(&[4, 0xFF]).is_err());
    assert!(WorkerCommand::decode(&[5, 0xFF]).is_err());
    // Oversized n_tok on ProfilePrefill -> Err instead of panic.
    let mut bad = vec![3u8];
    bad.extend_from_slice(&0u64.to_le_bytes());
    bad.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(WorkerCommand::decode(&bad).is_err());
}
