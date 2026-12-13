//! Full-mesh collectives between nodes.
//!
//! `all_reduce` is reduce-scatter + all-gather. Rank `c` owns chunk
//! `c * len / n .. (c + 1) * len / n`, sums partials in rank order 0..n-1 (arrival order
//! does not matter), then broadcasts the reduced chunk. The pipelined entry points
//! `ar_begin` / `ar_send` / `ar_finish` are the same algorithm: `ar_send` may post any
//! other rank's chunk as soon as it is computed.
//!
//! `QUILL_TRANSPORT=udp` (or `connect_with`) selects UDP. Default transport is TCP with
//! `busy_poll_us=100` (cluster sweep 2026-12-01: best bare AR mean 216.9 µs at spin=1). UDP datagrams are capped at the IPv4 payload of a
//! 1500-byte MTU (override the *assumption* with `QUILL_UDP_MTU` for a jumbo experiment).
//! This code never changes the host MTU. Each datagram carries a 16-byte header
//! `(magic, kind, src, seq, chunk, frag, nfrag, len)`. A lost data datagram is recovered
//! by NACK + retransmit from a per-peer buffer of recent sends; a peer that makes no
//! progress fails loudly. `SO_BUSY_POLL` / `TCP_QUICKACK` apply on Linux only.

use crate::comm::{chunk_bounds, Comm};
use anyhow::{bail, Context, Result};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::os::unix::io::AsRawFd;
use std::time::{Duration, Instant};

const MAGIC: u16 = 0xC011;
const HDR: usize = 16;
const KIND_RS: u8 = 1;
const KIND_AG: u8 = 2;
const KIND_NACK: u8 = 3;
const KIND_GATHER: u8 = 4;
const KIND_BCAST: u8 = 5;
const KIND_HELLO: u8 = 6;
const KIND_ACK: u8 = 7;
const KIND_RELEASE: u8 = 8;

const MAX_RESENDS: u8 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transport {
    Tcp,
    Udp,
}

impl Transport {
    pub fn name(self) -> &'static str {
        match self {
            Transport::Tcp => "tcp",
            Transport::Udp => "udp",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "tcp" => Ok(Transport::Tcp),
            "udp" => Ok(Transport::Udp),
            other => bail!("unknown transport {other} (expected tcp or udp)"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ConnectOpts {
    pub transport: Transport,
    pub busy_poll_us: i32,
    /// `true`: wait for peers with MSG_DONTWAIT spin (engages SO_BUSY_POLL per call on Linux).
    /// `false`: block in poll(2) until a peer socket is readable.
    pub spin: bool,
    pub sndbuf: i32,
    pub rcvbuf: i32,
    /// IP MTU the UDP framer assumes. Does not configure the NIC.
    pub udp_mtu: u32,
    pub trace: bool,
}

impl Default for ConnectOpts {
    fn default() -> Self {
        Self { transport: Transport::Tcp, busy_poll_us: 100, spin: true, sndbuf: 4 << 20, rcvbuf: 4 << 20, udp_mtu: 1500, trace: false }
    }
}

impl ConnectOpts {
    pub fn from_env() -> Self {
        let mut o = ConnectOpts::default();
        if let Ok(v) = std::env::var("QUILL_TRANSPORT") {
            if let Ok(t) = Transport::parse(&v) {
                o.transport = t;
            }
        }
        if let Ok(v) = std::env::var("QUILL_BUSY_POLL") {
            if let Ok(us) = v.parse() {
                o.busy_poll_us = us;
            }
        }
        if let Ok(v) = std::env::var("QUILL_SPIN") {
            o.spin = v != "0";
        }
        if let Ok(v) = std::env::var("QUILL_UDP_MTU") {
            if let Ok(m) = v.parse::<u32>() {
                o.udp_mtu = m.clamp(576, 9000);
            }
        }
        if let Ok(v) = std::env::var("QUILL_AR_TRACE") {
            o.trace = v != "0";
        }
        o
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NetSnap {
    pub calls: u64,
    pub bytes: u64,
    pub wait_ns: u64,
    pub peer_wait_ns: u64,
    pub rs_send_ns: u64,
    pub rs_first_ns: u64,
    pub rs_last_ns: u64,
    pub rs_spread_ns: u64,
    pub ag_send_ns: u64,
    pub ag_first_ns: u64,
    pub ag_last_ns: u64,
    pub ag_spread_ns: u64,
    pub napi_id: i32,
    pub busy_poll_us: i32,
    pub spin: bool,
    pub transport: Transport,
    pub udp_mtu: u32,
}

#[derive(Clone, Copy)]
struct Mark {
    send_ns: u64,
    send_done: Option<Instant>,
    first: Option<Instant>,
    last: Option<Instant>,
}

impl Mark {
    fn new() -> Self {
        Self { send_ns: 0, send_done: None, first: None, last: None }
    }
}

fn connect_timeout() -> Duration {
    if cfg!(test) {
        Duration::from_secs(30)
    } else {
        Duration::from_secs(600)
    }
}

fn stall_timeout() -> Duration {
    if cfg!(test) {
        Duration::from_secs(8)
    } else {
        Duration::from_secs(120)
    }
}

fn nack_after() -> Duration {
    if cfg!(test) {
        Duration::from_millis(15)
    } else {
        Duration::from_millis(1)
    }
}

fn as_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn load_f32(src: &[u8], i: usize) -> f32 {
    let o = i * 4;
    f32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]])
}

fn store_bytes_as_f32(dst: &mut [f32], src: &[u8]) {
    assert_eq!(src.len(), dst.len() * 4, "quill net: short chunk");
    for (i, d) in dst.iter_mut().enumerate() {
        *d = load_f32(src, i);
    }
}

/// Rank-order fold. `peer_bytes[r]` is rank r's partial (unused for `r == me`, which is read
/// from `buf` so the owner's own contribution is not a second copy).
fn sum_rank_order(buf: &mut [f32], a: usize, b: usize, me: usize, peer_bytes: &[Vec<u8>]) {
    let n = peer_bytes.len();
    for i in 0..(b - a) {
        let mut acc = 0f32;
        for r in 0..n {
            let v = if r == me { buf[a + i] } else { load_f32(&peer_bytes[r], i) };
            if r == 0 {
                acc = v;
            } else {
                acc += v;
            }
        }
        buf[a + i] = acc;
    }
}

fn setsockopt_int(fd: std::os::unix::io::RawFd, level: libc::c_int, name: libc::c_int, val: libc::c_int) -> std::io::Result<()> {
    let rc = unsafe {
        libc::setsockopt(
            fd,
            level,
            name,
            &val as *const libc::c_int as *const libc::c_void,
            std::mem::size_of::<libc::c_int>() as libc::socklen_t,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

fn tune_common(fd: std::os::unix::io::RawFd, opts: &ConnectOpts) {
    let _ = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_SNDBUF, opts.sndbuf);
    let _ = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_RCVBUF, opts.rcvbuf);
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let _ = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_NOSIGPIPE, 1);
    }
    #[cfg(target_os = "linux")]
    if opts.busy_poll_us > 0 {
        // Unprivileged since Linux 6.12. PREFER / BUDGET need CAP_NET_ADMIN; ignore EPERM.
        if let Err(e) = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_BUSY_POLL, opts.busy_poll_us) {
            eprintln!("quill net: SO_BUSY_POLL={} failed: {e}", opts.busy_poll_us);
        }
        let _ = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_PREFER_BUSY_POLL, 1);
        let _ = setsockopt_int(fd, libc::SOL_SOCKET, libc::SO_BUSY_POLL_BUDGET, 64);
    }
}

fn rearm_quickack(fd: std::os::unix::io::RawFd) {
    #[cfg(target_os = "linux")]
    {
        let _ = setsockopt_int(fd, libc::IPPROTO_TCP, libc::TCP_QUICKACK, 1);
    }
    let _ = fd;
}

fn read_napi(fd: std::os::unix::io::RawFd) -> Option<i32> {
    #[cfg(target_os = "linux")]
    {
        let mut id: libc::c_int = -1;
        let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        let rc = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_INCOMING_NAPI_ID,
                &mut id as *mut libc::c_int as *mut libc::c_void,
                &mut len,
            )
        };
        if rc == 0 {
            Some(id)
        } else {
            None
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = fd;
        None
    }
}

fn send_flags(spin_dontwait: bool) -> libc::c_int {
    let mut f = 0;
    #[cfg(target_os = "linux")]
    {
        f |= libc::MSG_NOSIGNAL;
    }
    if spin_dontwait {
        f |= libc::MSG_DONTWAIT;
    }
    f
}

fn sendmsg_once(fd: std::os::unix::io::RawFd, buf: &[u8], dontwait: bool) -> std::io::Result<usize> {
    let mut iov = libc::iovec { iov_base: buf.as_ptr() as *mut libc::c_void, iov_len: buf.len() };
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1 as _;
    let rc = unsafe { libc::sendmsg(fd, &msg, send_flags(dontwait)) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(rc as usize)
    }
}

fn recv_once(fd: std::os::unix::io::RawFd, buf: &mut [u8], dontwait: bool) -> std::io::Result<usize> {
    let flags = if dontwait { libc::MSG_DONTWAIT } else { 0 };
    let rc = unsafe { libc::recv(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), flags) };
    if rc < 0 {
        Err(std::io::Error::last_os_error())
    } else {
        Ok(rc as usize)
    }
}

fn is_again(e: &std::io::Error) -> bool {
    e.kind() == ErrorKind::WouldBlock || e.raw_os_error() == Some(libc::EAGAIN) || e.raw_os_error() == Some(libc::EWOULDBLOCK)
}

fn write_hdr(dst: &mut [u8], kind: u8, src: u8, seq: u32, chunk: u8, frag: u16, nfrag: u16, len: u16) {
    dst[0..2].copy_from_slice(&MAGIC.to_le_bytes());
    dst[2] = kind;
    dst[3] = src;
    dst[4..8].copy_from_slice(&seq.to_le_bytes());
    dst[8] = chunk;
    dst[9] = 0;
    dst[10..12].copy_from_slice(&frag.to_le_bytes());
    dst[12..14].copy_from_slice(&nfrag.to_le_bytes());
    dst[14..16].copy_from_slice(&len.to_le_bytes());
}

#[derive(Clone, Copy)]
struct Hdr {
    kind: u8,
    src: u8,
    seq: u32,
    chunk: u8,
    frag: u16,
    nfrag: u16,
    len: u16,
}

fn parse_hdr(buf: &[u8]) -> Option<Hdr> {
    if buf.len() < HDR {
        return None;
    }
    let magic = u16::from_le_bytes([buf[0], buf[1]]);
    if magic != MAGIC {
        return None;
    }
    Some(Hdr {
        kind: buf[2],
        src: buf[3],
        seq: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
        chunk: buf[8],
        frag: u16::from_le_bytes([buf[10], buf[11]]),
        nfrag: u16::from_le_bytes([buf[12], buf[13]]),
        len: u16::from_le_bytes([buf[14], buf[15]]),
    })
}

fn frag_len(total: usize, frag: u16, nfrag: u16, max_payload: usize) -> usize {
    if nfrag == 0 {
        return 0;
    }
    if frag + 1 == nfrag {
        total - (nfrag as usize - 1) * max_payload
    } else {
        max_payload
    }
}

fn pack(kind: u8, src: u8, seq: u32, chunk: u8, payload: &[u8], max_payload: usize) -> Vec<Vec<u8>> {
    if payload.is_empty() {
        let mut d = vec![0u8; HDR];
        write_hdr(&mut d, kind, src, seq, chunk, 0, 1, 0);
        return vec![d];
    }
    let nfrag = (payload.len() + max_payload - 1) / max_payload;
    assert!(nfrag <= u16::MAX as usize, "quill net: chunk needs {nfrag} datagrams");
    let mut out = Vec::with_capacity(nfrag);
    for frag in 0..nfrag {
        let a = frag * max_payload;
        let b = (a + max_payload).min(payload.len());
        let mut d = vec![0u8; HDR + (b - a)];
        write_hdr(&mut d, kind, src, seq, chunk, frag as u16, nfrag as u16, (b - a) as u16);
        d[HDR..].copy_from_slice(&payload[a..b]);
        out.push(d);
    }
    out
}

struct TcpState {
    peers: Vec<Option<TcpStream>>,
    ar_len: usize,
    active: bool,
    phase: u8,
    rs_buf: Vec<Vec<u8>>,
    rs_have: Vec<usize>,
    rs_done: Vec<bool>,
    ag_buf: Vec<Vec<u8>>,
    ag_have: Vec<usize>,
    ag_done: Vec<bool>,
    rs_mark: Mark,
    ag_mark: Mark,
    napi_id: i32,
    spin: bool,
    /// Bytes of an in-progress all-gather receive, per peer.
    g_buf: Vec<Vec<u8>>,
    g_have: Vec<usize>,
    g_done: Vec<bool>,
    g_send: Vec<usize>,
    g_send_done: Vec<bool>,
}

impl TcpState {
    fn peer_fd(&self, j: usize) -> std::os::unix::io::RawFd {
        self.peers[j].as_ref().unwrap().as_raw_fd()
    }

    fn note_napi(&mut self, fd: std::os::unix::io::RawFd) {
        if self.napi_id >= 0 {
            return;
        }
        if let Some(id) = read_napi(fd) {
            self.napi_id = id;
        }
    }

    fn note_arrival(mark: &mut Mark, all_done: bool) {
        let now = Instant::now();
        if mark.first.is_none() {
            mark.first = Some(now);
        }
        // Do not move `last` once the phase is complete: later pumps would otherwise
        // stamp the wait loop instead of the packet that actually finished it.
        if all_done && mark.last.is_none() {
            mark.last = Some(now);
        }
    }

    fn pump(&mut self, rank: usize, dontwait: bool) -> bool {
        let n = self.peers.len();
        let mut progress = false;
        if self.phase == 1 {
            for r in 0..n {
                if self.rs_done[r] {
                    continue;
                }
                let need = self.rs_buf[r].len();
                let have = self.rs_have[r];
                if have >= need {
                    self.rs_done[r] = true;
                    continue;
                }
                let fd = self.peer_fd(r);
                match recv_once(fd, &mut self.rs_buf[r][have..], dontwait) {
                    Ok(0) => panic!("quill net: tcp peer {r} closed during reduce-scatter"),
                    Ok(k) => {
                        self.rs_have[r] += k;
                        progress = true;
                        rearm_quickack(fd);
                        self.note_napi(fd);
                        if self.rs_have[r] >= need {
                            self.rs_done[r] = true;
                        }
                    }
                    Err(e) if is_again(&e) => {}
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => panic!("quill net: tcp recv rs peer {r}: {e}"),
                }
            }
            let all = self.rs_done.iter().all(|d| *d);
            if progress || all {
                Self::note_arrival(&mut self.rs_mark, all);
            }
        } else if self.phase == 2 {
            for r in 0..n {
                if self.ag_done[r] || r == rank {
                    continue;
                }
                let need = self.ag_buf[r].len();
                let have = self.ag_have[r];
                if have >= need {
                    self.ag_done[r] = true;
                    continue;
                }
                let fd = self.peer_fd(r);
                match recv_once(fd, &mut self.ag_buf[r][have..], dontwait) {
                    Ok(0) => panic!("quill net: tcp peer {r} closed during all-gather"),
                    Ok(k) => {
                        self.ag_have[r] += k;
                        progress = true;
                        rearm_quickack(fd);
                        self.note_napi(fd);
                        if self.ag_have[r] >= need {
                            self.ag_done[r] = true;
                        }
                    }
                    Err(e) if is_again(&e) => {}
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Err(e) => panic!("quill net: tcp recv ag peer {r}: {e}"),
                }
            }
            let all = self.ag_done.iter().all(|d| *d);
            if progress || all {
                Self::note_arrival(&mut self.ag_mark, all);
            }
        }
        progress
    }

    fn phase_done(&self) -> bool {
        if self.phase == 1 {
            self.rs_done.iter().all(|d| *d)
        } else {
            self.ag_done.iter().all(|d| *d)
        }
    }

    fn wait_phase(&mut self, rank: usize) {
        let deadline = Instant::now() + stall_timeout();
        while !self.phase_done() {
            if self.spin {
                self.pump(rank, true);
                if self.phase_done() {
                    break;
                }
                std::hint::spin_loop();
            } else {
                self.pump(rank, true);
                if self.phase_done() {
                    break;
                }
                self.poll_wait(rank, deadline);
            }
            if Instant::now() > deadline {
                panic!("quill net: tcp peer stalled phase {} rank {rank}", self.phase);
            }
        }
    }

    fn poll_wait(&mut self, rank: usize, deadline: Instant) {
        let n = self.peers.len();
        let mut fds = Vec::new();
        for r in 0..n {
            let done = if self.phase == 1 { self.rs_done[r] } else { self.ag_done[r] || r == rank };
            if done {
                continue;
            }
            fds.push(libc::pollfd { fd: self.peer_fd(r), events: libc::POLLIN, revents: 0 });
        }
        if fds.is_empty() {
            return;
        }
        let left = deadline.saturating_duration_since(Instant::now());
        let ms = left.as_millis().min(i32::MAX as u128) as libc::c_int;
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms.max(1)) };
        if rc < 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() != ErrorKind::Interrupted {
                panic!("quill net: poll: {e}");
            }
        }
    }

    /// One sendmsg covering `bytes` (loop only if the kernel takes a prefix). Pumps the
    /// current phase on EAGAIN so a full socket buffer cannot deadlock the mesh.
    fn send_all(&mut self, rank: usize, peer: usize, bytes: &[u8], mark: bool) {
        if bytes.is_empty() {
            return;
        }
        let fd = self.peer_fd(peer);
        let mut off = 0;
        let t0 = Instant::now();
        let deadline = Instant::now() + stall_timeout();
        while off < bytes.len() {
            match sendmsg_once(fd, &bytes[off..], true) {
                Ok(0) => {
                    self.pump(rank, true);
                    std::hint::spin_loop();
                }
                Ok(k) => off += k,
                Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted => {
                    self.pump(rank, true);
                    std::hint::spin_loop();
                }
                Err(e) => panic!("quill net: tcp sendmsg peer {peer}: {e}"),
            }
            if Instant::now() > deadline {
                panic!("quill net: tcp send stalled peer {peer} ({off}/{} bytes)", bytes.len());
            }
        }
        if mark {
            let dt = t0.elapsed().as_nanos() as u64;
            let m = if self.phase == 1 { &mut self.rs_mark } else { &mut self.ag_mark };
            m.send_ns += dt;
            m.send_done = Some(Instant::now());
        }
    }
}

struct Slot {
    buf: Vec<u8>,
    got: Vec<bool>,
    nfrag: u16,
    have: u16,
    done: bool,
}

impl Slot {
    fn done_empty() -> Self {
        Self { buf: Vec::new(), got: Vec::new(), nfrag: 0, have: 0, done: true }
    }

    fn fresh(nbytes: usize, max_payload: usize) -> Self {
        if nbytes == 0 {
            return Self::done_empty();
        }
        let nfrag = ((nbytes + max_payload - 1) / max_payload) as u16;
        Self { buf: vec![0u8; nbytes], got: vec![false; nfrag as usize], nfrag, have: 0, done: false }
    }
}

struct Saved {
    seq: u32,
    kind: u8,
    chunk: u8,
    frag: u16,
    dest: u8,
    bytes: Vec<u8>,
    resends: u8,
}

struct UdpState {
    sock: UdpSocket,
    fd: std::os::unix::io::RawFd,
    peers: Vec<libc::sockaddr_in>,
    seq: u32,
    ar_len: usize,
    active: bool,
    phase: u8,
    rs: Vec<Slot>,
    ag: Vec<Slot>,
    extra: Vec<Slot>,
    acked: Vec<bool>,
    saved: Vec<Saved>,
    inbox: Vec<Vec<u8>>,
    max_payload: usize,
    recv_buf: Vec<u8>,
    drop_every: u32,
    tx_count: u32,
    napi_id: i32,
    rs_mark: Mark,
    ag_mark: Mark,
    progress: bool,
    spin: bool,
    released: bool,
    me: usize,
    /// Owner chunk we are gathering in the reduce-scatter phase (our rank).
    expected_chunk: usize,
}

impl UdpState {
    fn note_napi(&mut self) {
        if self.napi_id >= 0 {
            return;
        }
        if let Some(id) = read_napi(self.fd) {
            self.napi_id = id;
        }
    }

    fn should_drop(&mut self, kind: u8) -> bool {
        if self.drop_every == 0 {
            return false;
        }
        if !matches!(kind, KIND_RS | KIND_AG | KIND_GATHER | KIND_BCAST) {
            return false;
        }
        self.tx_count = self.tx_count.wrapping_add(1);
        self.tx_count % self.drop_every == 0
    }

    fn remember(&mut self, dest: usize, pkt: &[u8]) {
        let Some(h) = parse_hdr(pkt) else { return };
        self.saved.push(Saved {
            seq: h.seq,
            kind: h.kind,
            chunk: h.chunk,
            frag: h.frag,
            dest: dest as u8,
            bytes: pkt.to_vec(),
            resends: 0,
        });
    }

    fn prune(&mut self) {
        let keep = self.seq.saturating_sub(4);
        self.saved.retain(|s| s.seq >= keep);
    }

    fn try_sendto(&self, dest: usize, pkt: &[u8]) -> std::io::Result<()> {
        let sin = self.peers[dest];
        let rc = unsafe {
            libc::sendto(
                self.fd,
                pkt.as_ptr() as *const libc::c_void,
                pkt.len(),
                0,
                &sin as *const libc::sockaddr_in as *const libc::sockaddr,
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        };
        if rc < 0 {
            return Err(std::io::Error::last_os_error());
        }
        if rc as usize != pkt.len() {
            return Err(std::io::Error::new(ErrorKind::WriteZero, "short udp send"));
        }
        Ok(())
    }

    fn try_send_some(&mut self, live: &[(usize, Vec<u8>)]) -> std::io::Result<usize> {
        if live.is_empty() {
            return Ok(0);
        }
        #[cfg(target_os = "linux")]
        {
            self.try_sendmmsg(live)
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.try_sendto(live[0].0, &live[0].1)?;
            Ok(1)
        }
    }

    #[cfg(target_os = "linux")]
    fn try_sendmmsg(&mut self, live: &[(usize, Vec<u8>)]) -> std::io::Result<usize> {
        let n = live.len().min(32);
        let mut sins: Vec<libc::sockaddr_in> = Vec::with_capacity(n);
        let mut iovs: Vec<libc::iovec> = Vec::with_capacity(n);
        for (dest, pkt) in live.iter().take(n) {
            sins.push(self.peers[*dest]);
            iovs.push(libc::iovec { iov_base: pkt.as_ptr() as *mut libc::c_void, iov_len: pkt.len() });
        }
        let mut hdrs: Vec<libc::mmsghdr> = Vec::with_capacity(n);
        for i in 0..n {
            let mut h: libc::msghdr = unsafe { std::mem::zeroed() };
            h.msg_name = &mut sins[i] as *mut libc::sockaddr_in as *mut libc::c_void;
            h.msg_namelen = std::mem::size_of::<libc::sockaddr_in>() as _;
            h.msg_iov = &mut iovs[i];
            h.msg_iovlen = 1 as _;
            hdrs.push(libc::mmsghdr { msg_hdr: h, msg_len: 0 });
        }
        let rc = unsafe { libc::sendmmsg(self.fd, hdrs.as_mut_ptr(), n as libc::c_uint, 0) };
        if rc < 0 {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(rc as usize)
        }
    }

    fn emit(&mut self, batch: &[(usize, Vec<u8>)]) {
        let mut live = Vec::new();
        for (dest, pkt) in batch {
            let kind = if pkt.len() > 2 { pkt[2] } else { 0 };
            if self.should_drop(kind) {
                continue;
            }
            live.push((*dest, pkt.clone()));
        }
        let deadline = Instant::now() + stall_timeout();
        let mut off = 0;
        while off < live.len() {
            match self.try_send_some(&live[off..]) {
                Ok(0) => {
                    self.drain();
                    std::hint::spin_loop();
                }
                Ok(k) => off += k,
                Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted => {
                    self.drain();
                    std::hint::spin_loop();
                }
                Err(e) => panic!("quill net: udp send: {e}"),
            }
            if Instant::now() > deadline {
                panic!("quill net: udp send stalled at {off}/{}", live.len());
            }
        }
    }

    fn resend(&mut self, dest: u8, seq: u32, kind: u8, chunk: u8, frag: u16) {
        let idx = self.saved.iter().position(|s| s.dest == dest && s.seq == seq && s.kind == kind && s.chunk == chunk && s.frag == frag);
        let Some(idx) = idx else { return };
        if self.saved[idx].resends >= MAX_RESENDS {
            panic!(
                "quill net: udp retransmit budget exhausted seq={seq} kind={kind} chunk={chunk} frag={frag} dest={dest}"
            );
        }
        let bytes = self.saved[idx].bytes.clone();
        match self.try_sendto(dest as usize, &bytes) {
            Ok(()) => self.saved[idx].resends += 1,
            Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted => {}
            Err(e) => panic!("quill net: udp resend: {e}"),
        }
    }

    fn on_nack(&mut self, h: Hdr, payload: &[u8]) {
        if payload.len() < 2 {
            return;
        }
        let count = u16::from_le_bytes([payload[0], payload[1]]) as usize;
        let mut off = 2;
        for _ in 0..count {
            if off + 4 > payload.len() {
                return;
            }
            let kind = payload[off];
            let chunk = payload[off + 1];
            let frag = u16::from_le_bytes([payload[off + 2], payload[off + 3]]);
            off += 4;
            self.resend(h.src, h.seq, kind, chunk, frag);
        }
    }

    fn place(slot: &mut Slot, frag: u16, nfrag: u16, payload: &[u8], max_payload: usize) -> bool {
        if slot.done {
            return false;
        }
        if nfrag != slot.nfrag || frag >= slot.nfrag {
            panic!("quill net: udp frag {frag}/{nfrag} expected {}", slot.nfrag);
        }
        let expect = frag_len(slot.buf.len(), frag, slot.nfrag, max_payload);
        if payload.len() != expect {
            panic!("quill net: udp frag len {} expected {expect}", payload.len());
        }
        if slot.got[frag as usize] {
            return false;
        }
        let off = frag as usize * max_payload;
        slot.buf[off..off + payload.len()].copy_from_slice(payload);
        slot.got[frag as usize] = true;
        slot.have += 1;
        if slot.have == slot.nfrag {
            slot.done = true;
        }
        true
    }

    fn handle(&mut self, pkt: &[u8]) {
        let Some(h) = parse_hdr(pkt) else { return };
        let payload = if pkt.len() >= HDR + h.len as usize { &pkt[HDR..HDR + h.len as usize] } else { return };
        if h.kind == KIND_NACK {
            self.on_nack(h, payload);
            return;
        }
        if h.kind == KIND_HELLO {
            return;
        }
        if h.kind == KIND_RELEASE && h.seq == self.seq {
            self.released = true;
            return;
        }
        if h.kind == KIND_ACK && h.seq == self.seq {
            let s = h.src as usize;
            if s < self.acked.len() {
                self.acked[s] = true;
                self.progress = true;
            }
            return;
        }
        if h.seq > self.seq {
            if self.inbox.len() > 4096 {
                panic!("quill net: udp inbox overflow (peer ran ahead)");
            }
            self.inbox.push(pkt.to_vec());
            return;
        }
        if h.seq < self.seq {
            return;
        }
        let src = h.src as usize;
        let newly = match h.kind {
            KIND_RS => {
                if src >= self.rs.len() || h.chunk as usize != self.rank_of_rs() {
                    return;
                }
                let max_payload = self.max_payload;
                Self::place(&mut self.rs[src], h.frag, h.nfrag, payload, max_payload)
            }
            KIND_AG => {
                if src >= self.ag.len() || h.chunk != h.src {
                    return;
                }
                let max_payload = self.max_payload;
                Self::place(&mut self.ag[src], h.frag, h.nfrag, payload, max_payload)
            }
            KIND_GATHER | KIND_BCAST => {
                if src >= self.extra.len() {
                    return;
                }
                let max_payload = self.max_payload;
                Self::place(&mut self.extra[src], h.frag, h.nfrag, payload, max_payload)
            }
            _ => false,
        };
        if newly {
            self.progress = true;
            self.note_napi();
            self.note_phase_arrival(h.kind);
        }
    }

    fn rank_of_rs(&self) -> usize {
        // RS chunks are addressed to us; the slot's chunk id is our rank, stored as the
        // index we expect. Recover it as the only rank whose rs slot was sized for our chunk.
        // Callers check `h.chunk == me`. We stash `me` in peers.len() context via ar owner:
        // `chunk` must equal the receiver. The receiver's rank is not stored on UdpState
        // separately — TcpComm passes it by writing `expected_chunk` into phase. Use the
        // convention that RS slots exist for every rank and `chunk` is checked by the caller
        // before place. This method is only used as a filter; see `handle` which passes
        // `self.expected_chunk`.
        self.expected_chunk
    }

    fn note_phase_arrival(&mut self, kind: u8) {
        let now = Instant::now();
        if kind == KIND_RS {
            if self.rs_mark.first.is_none() {
                self.rs_mark.first = Some(now);
            }
            if self.rs.iter().all(|s| s.done) {
                self.rs_mark.last = Some(now);
            }
        } else if kind == KIND_AG {
            if self.ag_mark.first.is_none() {
                self.ag_mark.first = Some(now);
            }
            if self.ag.iter().all(|s| s.done) {
                self.ag_mark.last = Some(now);
            }
        }
    }

    fn drain(&mut self) {
        let old = std::mem::take(&mut self.inbox);
        for pkt in old {
            self.handle(&pkt);
        }
        loop {
            #[cfg(target_os = "linux")]
            let more = self.drain_mmsg();
            #[cfg(not(target_os = "linux"))]
            let more = self.drain_one();
            if !more {
                break;
            }
        }
    }

    fn drain_one(&mut self) -> bool {
        let cap = self.recv_buf.len();
        let rc = unsafe { libc::recv(self.fd, self.recv_buf.as_mut_ptr() as *mut libc::c_void, cap, libc::MSG_DONTWAIT) };
        if rc < 0 {
            let e = std::io::Error::last_os_error();
            if is_again(&e) {
                return false;
            }
            if e.kind() == ErrorKind::Interrupted || is_unreachable(&e) {
                // macOS queues ICMP port-unreachable on the socket until recv consumes it.
                return true;
            }
            panic!("quill net: udp recv: {e}");
        }
        let n = rc as usize;
        if n < HDR {
            return true;
        }
        let pkt = self.recv_buf[..n].to_vec();
        self.handle(&pkt);
        true
    }

    #[cfg(target_os = "linux")]
    fn drain_mmsg(&mut self) -> bool {
        const N: usize = 8;
        let cap = self.recv_buf.len();
        let mut bufs: Vec<Vec<u8>> = (0..N).map(|_| vec![0u8; cap]).collect();
        let mut iovs: Vec<libc::iovec> = Vec::with_capacity(N);
        for b in &mut bufs {
            iovs.push(libc::iovec { iov_base: b.as_mut_ptr() as *mut libc::c_void, iov_len: b.len() });
        }
        let mut hdrs: Vec<libc::mmsghdr> = Vec::with_capacity(N);
        for i in 0..N {
            let mut h: libc::msghdr = unsafe { std::mem::zeroed() };
            h.msg_iov = &mut iovs[i];
            h.msg_iovlen = 1 as _;
            hdrs.push(libc::mmsghdr { msg_hdr: h, msg_len: 0 });
        }
        let rc = unsafe { libc::recvmmsg(self.fd, hdrs.as_mut_ptr(), N as libc::c_uint, libc::MSG_DONTWAIT, std::ptr::null_mut()) };
        if rc < 0 {
            let e = std::io::Error::last_os_error();
            if is_again(&e) {
                return false;
            }
            if e.kind() == ErrorKind::Interrupted || is_unreachable(&e) {
                return true;
            }
            panic!("quill net: recvmmsg: {e}");
        }
        let got = rc as usize;
        let mut pkts = Vec::with_capacity(got);
        for i in 0..got {
            let n = hdrs[i].msg_len as usize;
            if n >= HDR {
                pkts.push(bufs[i][..n].to_vec());
            }
        }
        for p in pkts {
            self.handle(&p);
        }
        true
    }

    fn send_nack(&mut self, dest: usize, missing: &[(u8, u8, u16)]) {
        if missing.is_empty() {
            return;
        }
        let mut payload = Vec::with_capacity(2 + missing.len() * 4);
        payload.extend_from_slice(&(missing.len() as u16).to_le_bytes());
        for (kind, chunk, frag) in missing {
            payload.push(*kind);
            payload.push(*chunk);
            payload.extend_from_slice(&frag.to_le_bytes());
        }
        // NACK itself is one datagram. If the missing-list exceeds the payload budget,
        // send several NACKs. max_payload is at least 500 bytes, so a few peers fit.
        for piece in payload.chunks(self.max_payload.max(1)) {
            // Rebuild a well-formed count per piece: only the first layout is parsed as
            // one NACK. Keep each NACK self-contained by slicing the record list.
            let _ = piece;
        }
        // One NACK, records only (the chunk() split above is unused). Cap the record count.
        let take = missing.len().min(self.max_payload.saturating_sub(2) / 4);
        let mut body = Vec::with_capacity(2 + take * 4);
        body.extend_from_slice(&(take as u16).to_le_bytes());
        for (kind, chunk, frag) in missing.iter().take(take) {
            body.push(*kind);
            body.push(*chunk);
            body.extend_from_slice(&frag.to_le_bytes());
        }
        let mut d = vec![0u8; HDR + body.len()];
        write_hdr(&mut d, KIND_NACK, self.me as u8, self.seq, 0, 0, 1, body.len() as u16);
        d[HDR..].copy_from_slice(&body);
        let _ = self.try_sendto(dest, &d);
    }

    fn missing_from(slot: &Slot, kind: u8, chunk: u8) -> Vec<(u8, u8, u16)> {
        let mut v = Vec::new();
        if slot.done {
            return v;
        }
        for (i, g) in slot.got.iter().enumerate() {
            if !g {
                v.push((kind, chunk, i as u16));
            }
        }
        v
    }

    fn wait_pred(&mut self, mut done: impl FnMut(&UdpState) -> bool, mut nack: impl FnMut(&mut UdpState)) {
        let start = Instant::now();
        let mut last_progress = Instant::now();
        let mut last_nack = start;
        let fatal = stall_timeout();
        let nack_iv = nack_after();
        loop {
            self.progress = false;
            if self.spin {
                self.drain();
            } else {
                self.drain();
                let finished = done(self);
                if !finished && !self.progress {
                    let mut pfd = libc::pollfd { fd: self.fd, events: libc::POLLIN, revents: 0 };
                    let _ = unsafe { libc::poll(&mut pfd, 1, 2) };
                    self.drain();
                }
            }
            if done(self) {
                break;
            }
            if self.progress {
                last_progress = Instant::now();
            }
            if last_progress.elapsed() > fatal {
                let rs = UdpState::missing_summary(&self.rs);
                let ag = UdpState::missing_summary(&self.ag);
                let extra = UdpState::missing_summary(&self.extra);
                panic!(
                    "quill net: udp peer stalled seq={} phase={} missing rs [{rs}] ag [{ag}] extra [{extra}]",
                    self.seq, self.phase
                );
            }
            if start.elapsed() > nack_iv && last_nack.elapsed() > nack_iv {
                nack(self);
                last_nack = Instant::now();
            }
            std::hint::spin_loop();
        }
    }

    fn missing_summary(slots: &[Slot]) -> String {
        let mut s = String::new();
        for (i, sl) in slots.iter().enumerate() {
            if !sl.done {
                let n = sl.got.iter().filter(|g| !**g).count();
                s.push_str(&format!("{i}:{n} "));
            }
        }
        s
    }

    fn hello(&mut self, rank: usize, size: usize) -> Result<()> {
        // Flag bit 0 means "I have heard every rank". Exit only after every peer has sent
        // that flag, then keep transmitting it briefly: the last rank to observe the set
        // would otherwise stop sending before the others receive its flag, and those peers
        // stay in hello while the rest enter the collective and stall.
        let deadline = Instant::now() + connect_timeout();
        let mut got = vec![false; size];
        got[rank] = true;
        let mut peer_complete = vec![false; size];
        let nbytes = (size + 7) / 8;
        let _keep_socket = &self.sock;
        let _ = _keep_socket;
        let mut linger_until: Option<Instant> = None;
        loop {
            let i_complete = got.iter().all(|g| *g);
            if i_complete {
                peer_complete[rank] = true;
            }
            let mut payload = vec![0u8; nbytes];
            for (i, g) in got.iter().enumerate() {
                if *g {
                    payload[i / 8] |= 1 << (i % 8);
                }
            }
            let mut hello = vec![0u8; HDR + nbytes];
            write_hdr(&mut hello, KIND_HELLO, rank as u8, 0, 0, 0, 1, nbytes as u16);
            hello[9] = if i_complete { 1 } else { 0 };
            hello[HDR..].copy_from_slice(&payload);
            for j in 0..size {
                if j != rank {
                    match self.try_sendto(j, &hello) {
                        Ok(()) => {}
                        Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted || is_unreachable(&e) => {}
                        Err(e) => bail!("udp hello send: {e}"),
                    }
                }
            }
            let mut pfd = libc::pollfd { fd: self.fd, events: libc::POLLIN, revents: 0 };
            let _ = unsafe { libc::poll(&mut pfd, 1, 5) };
            loop {
                let cap = self.recv_buf.len();
                let rc = unsafe { libc::recv(self.fd, self.recv_buf.as_mut_ptr() as *mut libc::c_void, cap, libc::MSG_DONTWAIT) };
                if rc < 0 {
                    let e = std::io::Error::last_os_error();
                    if is_again(&e) {
                        break;
                    }
                    if e.kind() == ErrorKind::Interrupted || is_unreachable(&e) {
                        continue;
                    }
                    bail!("udp hello recv: {e}");
                }
                let n = rc as usize;
                if let Some(h) = parse_hdr(&self.recv_buf[..n]) {
                    let src = h.src as usize;
                    if h.kind == KIND_HELLO && src < size {
                        got[src] = true;
                        if n > 9 && self.recv_buf[9] & 1 != 0 {
                            peer_complete[src] = true;
                        }
                    }
                }
            }
            if peer_complete.iter().all(|g| *g) && linger_until.is_none() {
                linger_until = Some(Instant::now() + Duration::from_millis(150));
            }
            if let Some(until) = linger_until {
                if Instant::now() >= until {
                    return Ok(());
                }
            } else if Instant::now() > deadline {
                let missing: Vec<_> = got.iter().enumerate().filter(|(_, g)| !**g).map(|(i, _)| i).collect();
                let incomplete: Vec<_> = peer_complete.iter().enumerate().filter(|(_, g)| !**g).map(|(i, _)| i).collect();
                bail!("udp hello timed out, missing ranks {missing:?}, no complete-flag from {incomplete:?}");
            }
        }
    }
}

fn is_unreachable(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(libc::ECONNREFUSED) | Some(libc::EHOSTUNREACH) | Some(libc::ENETUNREACH))
}

impl Drop for UdpState {
    fn drop(&mut self) {
        // The sender of a chunk can finish as soon as it has everyone else's data, while a
        // peer is still NACKing a datagram this socket already "sent" (it was dropped). Keep
        // answering those NACKs briefly so the peer can finish the same collective.
        let grace = if cfg!(test) { Duration::from_millis(800) } else { Duration::from_millis(100) };
        let deadline = Instant::now() + grace;
        let mut quiet = Instant::now();
        while Instant::now() < deadline {
            let before: u32 = self.saved.iter().map(|s| s.resends as u32).sum();
            self.drain();
            let after: u32 = self.saved.iter().map(|s| s.resends as u32).sum();
            if after != before {
                quiet = Instant::now();
                continue;
            }
            std::thread::sleep(Duration::from_millis(2));
            // NACK interval is 15ms in tests. Quiet for longer than that means peers finished.
            // Tests run 4 spinning ranks as threads of one process, often on a loaded Mac: a
            // peer that still needs a resend may not get scheduled to NACK within 50 ms, and
            // leaving then stalls it for good (gate flake "udp peer stalled ... ag [2:1 3:1]").
            // So tests wait out most of the grace; the production value is unchanged.
            let quiet_for = if cfg!(test) { Duration::from_millis(600) } else { Duration::from_millis(30) };
            if self.inbox.is_empty() && quiet.elapsed() > quiet_for {
                break;
            }
        }
    }
}

fn resolve_v4(addr: &str) -> Result<libc::sockaddr_in> {
    use std::net::ToSocketAddrs;
    let sa = addr.to_socket_addrs()?.find(|a| a.is_ipv4()).with_context(|| format!("resolve {addr}"))?;
    let std::net::SocketAddr::V4(v4) = sa else { bail!("ipv4 only") };
    let mut sin: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd", target_os = "openbsd"))]
    {
        sin.sin_len = std::mem::size_of::<libc::sockaddr_in>() as u8;
    }
    sin.sin_family = libc::AF_INET as libc::sa_family_t;
    sin.sin_port = u16::to_be(v4.port());
    let o = v4.ip().octets();
    sin.sin_addr = libc::in_addr { s_addr: u32::from_ne_bytes(o) };
    Ok(sin)
}

enum Inner {
    Tcp(TcpState),
    Udp(UdpState),
}

pub struct TcpComm {
    rank: usize,
    size: usize,
    inner: Inner,
    pub calls: u64,
    pub bytes: u64,
    pub wait_ns: u64,
    pub peer_wait_ns: u64,
    pub rs_send_ns: u64,
    pub rs_first_ns: u64,
    pub rs_last_ns: u64,
    pub rs_spread_ns: u64,
    pub ag_send_ns: u64,
    pub ag_first_ns: u64,
    pub ag_last_ns: u64,
    pub ag_spread_ns: u64,
    pub napi_id: i32,
    busy_poll_us: i32,
    spin: bool,
    transport: Transport,
    udp_mtu: u32,
    trace: bool,
    /// Collective digests for the cross-rank check (`QUILL_XRANK_HASH`); None when off.
    diag: Option<Box<crate::diag::ArDigest>>,
}

impl TcpComm {
    pub fn connect(rank: usize, addrs: &[String]) -> Result<TcpComm> {
        Self::connect_with(rank, addrs, ConnectOpts::from_env())
    }

    pub fn connect_with(rank: usize, addrs: &[String], opts: ConnectOpts) -> Result<TcpComm> {
        let size = addrs.len();
        if rank >= size {
            bail!("rank {rank} out of range for {size} peers");
        }
        if size > 255 {
            bail!("at most 255 ranks");
        }
        let inner = match opts.transport {
            Transport::Tcp => Inner::Tcp(connect_tcp(rank, addrs, &opts)?),
            Transport::Udp => Inner::Udp(connect_udp(rank, addrs, &opts)?),
        };
        Ok(TcpComm {
            rank,
            size,
            inner,
            calls: 0,
            bytes: 0,
            wait_ns: 0,
            peer_wait_ns: 0,
            rs_send_ns: 0,
            rs_first_ns: 0,
            rs_last_ns: 0,
            rs_spread_ns: 0,
            ag_send_ns: 0,
            ag_first_ns: 0,
            ag_last_ns: 0,
            ag_spread_ns: 0,
            napi_id: -1,
            busy_poll_us: opts.busy_poll_us,
            spin: opts.spin,
            transport: opts.transport,
            udp_mtu: opts.udp_mtu,
            trace: opts.trace,
            diag: crate::diag::ArDigest::new_if_on(size),
        })
    }

    pub fn snap(&self) -> NetSnap {
        let napi = match &self.inner {
            Inner::Tcp(t) => {
                if t.napi_id >= 0 {
                    t.napi_id
                } else {
                    self.napi_id
                }
            }
            Inner::Udp(u) => {
                if u.napi_id >= 0 {
                    u.napi_id
                } else {
                    self.napi_id
                }
            }
        };
        NetSnap {
            calls: self.calls,
            bytes: self.bytes,
            wait_ns: self.wait_ns,
            peer_wait_ns: self.peer_wait_ns,
            rs_send_ns: self.rs_send_ns,
            rs_first_ns: self.rs_first_ns,
            rs_last_ns: self.rs_last_ns,
            rs_spread_ns: self.rs_spread_ns,
            ag_send_ns: self.ag_send_ns,
            ag_first_ns: self.ag_first_ns,
            ag_last_ns: self.ag_last_ns,
            ag_spread_ns: self.ag_spread_ns,
            napi_id: napi,
            busy_poll_us: self.busy_poll_us,
            spin: self.spin,
            transport: self.transport,
            udp_mtu: self.udp_mtu,
        }
    }

    /// Rank 0 sends `v` to everyone; others receive into `v` (same length on every rank).
    pub fn broadcast_u32(&mut self, v: &mut [u32]) -> Result<()> {
        match &mut self.inner {
            Inner::Tcp(t) => broadcast_tcp(t, self.rank, self.size, v),
            Inner::Udp(u) => broadcast_udp(u, self.rank, self.size, v),
        }
    }

    fn account(&mut self, phase: u8, mark: &Mark) {
        let send_done = mark.send_done.unwrap_or_else(Instant::now);
        let first = mark.first.unwrap_or(send_done);
        let last = mark.last.unwrap_or(first);
        let spread = last.saturating_duration_since(first).as_nanos() as u64;
        let peer = if last > send_done { last.saturating_duration_since(send_done).as_nanos() as u64 } else { 0 };
        let first_rel = if first > send_done { first.saturating_duration_since(send_done).as_nanos() as u64 } else { 0 };
        if phase == 1 {
            self.rs_send_ns += mark.send_ns;
            self.rs_first_ns += first_rel;
            self.rs_last_ns += peer;
            self.rs_spread_ns += spread;
        } else {
            self.ag_send_ns += mark.send_ns;
            self.ag_first_ns += first_rel;
            self.ag_last_ns += peer;
            self.ag_spread_ns += spread;
        }
        self.peer_wait_ns += peer;
        if self.trace {
            eprintln!(
                "quill ar rank={} phase={phase} send_us={:.1} first_after_send_us={:.1} last_after_send_us={:.1} spread_us={:.1}",
                self.rank,
                mark.send_ns as f64 / 1e3,
                first_rel as f64 / 1e3,
                peer as f64 / 1e3,
                spread as f64 / 1e3
            );
        }
    }

    fn pull_napi(&mut self) {
        let id = match &self.inner {
            Inner::Tcp(t) => t.napi_id,
            Inner::Udp(u) => u.napi_id,
        };
        if id >= 0 {
            self.napi_id = id;
        }
    }
}

fn connect_tcp(rank: usize, addrs: &[String], opts: &ConnectOpts) -> Result<TcpState> {
    let size = addrs.len();
    let port = addrs[rank].rsplit(':').next().context("port")?;
    let listener = TcpListener::bind(format!("0.0.0.0:{port}")).with_context(|| format!("bind :{port}"))?;
    listener.set_nonblocking(true)?;
    let mut peers: Vec<Option<TcpStream>> = (0..size).map(|_| None).collect();
    let deadline = Instant::now() + connect_timeout();
    for j in 0..rank {
        let t0 = Instant::now();
        let s = loop {
            match TcpStream::connect(&addrs[j]) {
                Ok(s) => break s,
                Err(e) => {
                    if t0.elapsed() > connect_timeout() {
                        bail!("connect to rank {j} at {}: {e}", addrs[j]);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };
        tune_tcp(&s, opts)?;
        (&s).write_all(&(rank as u32).to_le_bytes())?;
        peers[j] = Some(s);
    }
    let mut got = 0;
    while got < size - rank - 1 {
        if Instant::now() > deadline {
            bail!("accept timeout waiting for higher ranks");
        }
        match listener.accept() {
            Ok((s, _)) => {
                tune_tcp(&s, opts)?;
                let mut b = [0u8; 4];
                s.set_nonblocking(false)?;
                (&s).read_exact(&mut b)?;
                let j = u32::from_le_bytes(b) as usize;
                if j <= rank || j >= size || peers[j].is_some() {
                    bail!("unexpected handshake from rank {j}");
                }
                peers[j] = Some(s);
                got += 1;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e).context("accept"),
        }
    }
    let n = size;
    Ok(TcpState {
        peers,
        ar_len: 0,
        active: false,
        phase: 0,
        rs_buf: (0..n).map(|_| Vec::new()).collect(),
        rs_have: vec![0; n],
        rs_done: vec![true; n],
        ag_buf: (0..n).map(|_| Vec::new()).collect(),
        ag_have: vec![0; n],
        ag_done: vec![true; n],
        rs_mark: Mark::new(),
        ag_mark: Mark::new(),
        napi_id: -1,
        spin: opts.spin,
        g_buf: Vec::new(),
        g_have: Vec::new(),
        g_done: Vec::new(),
        g_send: Vec::new(),
        g_send_done: Vec::new(),
    })
}

fn tune_tcp(s: &TcpStream, opts: &ConnectOpts) -> Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(stall_timeout()))?;
    let fd = s.as_raw_fd();
    tune_common(fd, opts);
    rearm_quickack(fd);
    Ok(())
}

fn connect_udp(rank: usize, addrs: &[String], opts: &ConnectOpts) -> Result<UdpState> {
    let size = addrs.len();
    let port: u16 = addrs[rank].rsplit(':').next().context("port")?.parse().context("port")?;
    let sock = UdpSocket::bind(("0.0.0.0", port)).with_context(|| format!("udp bind :{port}"))?;
    sock.set_nonblocking(true)?;
    let fd = sock.as_raw_fd();
    tune_common(fd, opts);
    #[cfg(target_os = "linux")]
    {
        let _ = setsockopt_int(fd, libc::IPPROTO_IP, libc::IP_MTU_DISCOVER, libc::IP_PMTUDISC_DO);
    }
    #[cfg(target_os = "macos")]
    {
        let _ = setsockopt_int(fd, libc::IPPROTO_IP, libc::IP_DONTFRAG, 1);
    }
    let mtu = opts.udp_mtu.clamp(576, 9000) as usize;
    // UDP payload budget inside `mtu`, then our 16-byte header.
    let udp_payload = mtu.saturating_sub(28).max(HDR + 1);
    let max_payload = udp_payload - HDR;
    let mut peers = vec![unsafe { std::mem::zeroed() }; size];
    for j in 0..size {
        if j == rank {
            continue;
        }
        peers[j] = resolve_v4(&addrs[j])?;
    }
    let mut st = UdpState {
        sock,
        fd,
        peers,
        seq: 1,
        ar_len: 0,
        active: false,
        phase: 0,
        rs: Vec::new(),
        ag: Vec::new(),
        extra: Vec::new(),
        acked: Vec::new(),
        saved: Vec::new(),
        inbox: Vec::new(),
        max_payload,
        recv_buf: vec![0u8; udp_payload.max(2048)],
        drop_every: 0,
        tx_count: 0,
        napi_id: -1,
        rs_mark: Mark::new(),
        ag_mark: Mark::new(),
        progress: false,
        spin: opts.spin,
        released: false,
        me: rank,
        expected_chunk: rank,
    };
    st.hello(rank, size)?;
    Ok(st)
}

fn broadcast_tcp(t: &mut TcpState, rank: usize, size: usize, v: &mut [u32]) -> Result<()> {
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };
    if rank == 0 {
        for j in 1..size {
            t.peers[j].as_ref().unwrap().write_all(b)?;
        }
    } else {
        read_from_root(t.peers[0].as_ref().unwrap(), b)?;
        rearm_quickack(t.peer_fd(0));
    }
    Ok(())
}

/// Workers wait here for rank 0's next command, which can be any length of time on an idle API
/// server. The socket's read timeout (stall_timeout) therefore only counts once a message has
/// started: a timeout before its first byte means "idle", keep waiting. A dead rank 0 still ends
/// the wait (EOF or reset).
fn read_from_root(mut s: &TcpStream, b: &mut [u8]) -> Result<()> {
    let mut got = 0;
    while got < b.len() {
        match s.read(&mut b[got..]) {
            Ok(0) => bail!("quill net: rank 0 closed the connection"),
            Ok(n) => got += n,
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) if got == 0 && (is_again(&e) || e.kind() == ErrorKind::TimedOut) => {}
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

fn broadcast_udp(u: &mut UdpState, rank: usize, size: usize, v: &mut [u32]) -> Result<()> {
    if size == 1 {
        u.seq = u.seq.wrapping_add(1);
        return Ok(());
    }
    let seq = u.seq;
    let nbytes = v.len() * 4;
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, nbytes) };
    u.released = false;
    u.acked = vec![false; size];
    u.acked[0] = true;
    u.phase = 5;
    if rank == 0 {
        let pkts = pack(KIND_BCAST, 0, seq, 0, bytes, u.max_payload);
        let mut batch = Vec::new();
        for dest in 1..size {
            for p in &pkts {
                u.remember(dest, p);
                batch.push((dest, p.clone()));
            }
        }
        u.emit(&batch);
        // Peers NACK missing fragments; handle() retransmits from the saved buffer.
        u.wait_pred(
            |s| s.acked.iter().all(|a| *a),
            |_s| {},
        );
        // RELEASE, repeated so a single loss does not stick the receivers in this collective.
        let mut rel = vec![0u8; HDR];
        write_hdr(&mut rel, KIND_RELEASE, 0, seq, 0, 0, 1, 0);
        for _ in 0..16 {
            for dest in 1..size {
                let _ = u.try_sendto(dest, &rel);
            }
        }
    } else {
        u.extra = (0..size).map(|_| Slot::done_empty()).collect();
        u.extra[0] = Slot::fresh(nbytes, u.max_payload);
        u.wait_pred(
            |s| s.extra.first().map(|sl| sl.done).unwrap_or(true) && s.released,
            |s| {
                if s.extra.is_empty() || s.extra[0].done {
                    let mut ack = vec![0u8; HDR];
                    write_hdr(&mut ack, KIND_ACK, s.me as u8, s.seq, 0, 0, 1, 0);
                    let _ = s.try_sendto(0, &ack);
                } else {
                    let miss = UdpState::missing_from(&s.extra[0], KIND_BCAST, 0);
                    s.send_nack(0, &miss);
                }
            },
        );
        store_bytes_as_f32_bytes(v, &u.extra[0].buf);
    }
    u.seq = u.seq.wrapping_add(1);
    u.prune();
    Ok(())
}

fn store_bytes_as_f32_bytes(v: &mut [u32], src: &[u8]) {
    assert_eq!(src.len(), v.len() * 4);
    let dst = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, src.len()) };
    dst.copy_from_slice(src);
}

impl Comm for TcpComm {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.size
    }
    fn all_reduce(&mut self, buf: &mut [f32]) {
        if self.size <= 1 || buf.is_empty() {
            return;
        }
        let t0 = Instant::now();
        let len = buf.len();
        let n = self.size;
        let me = self.rank;
        self.ar_begin(len);
        for k in 1..n {
            let c = (me + k) % n;
            let (a, b) = chunk_bounds(len, n, c);
            self.ar_send(c, &buf[a..b]);
        }
        self.ar_finish(buf);
        self.wait_ns += t0.elapsed().as_nanos() as u64;
    }
    fn all_gather(&mut self, mine: &[f32], out: &mut Vec<f32>) {
        let n = self.size;
        let me = self.rank;
        let count = mine.len();
        out.clear();
        out.resize(count * n, 0.0);
        if count > 0 {
            out[me * count..(me + 1) * count].copy_from_slice(mine);
        }
        if n == 1 {
            return;
        }
        match &mut self.inner {
            Inner::Tcp(t) => all_gather_tcp(t, me, n, mine, out),
            Inner::Udp(u) => all_gather_udp(u, me, n, mine, out),
        }
        if let Some(d) = self.diag.as_mut() {
            d.out(out);
        }
    }
    fn stats(&self) -> (u64, u64) {
        (self.calls, self.bytes)
    }
    fn diag_take(&mut self) -> String {
        self.diag.as_mut().map(|d| d.take()).unwrap_or_default()
    }
    fn ar_begin(&mut self, len: usize) {
        if self.size <= 1 {
            return;
        }
        let rank = self.rank;
        let size = self.size;
        match &mut self.inner {
            Inner::Tcp(t) => {
                assert!(!t.active, "ar_begin while a collective is in flight");
                t.ar_len = len;
                t.active = true;
                t.phase = 1;
                t.rs_mark = Mark::new();
                let (a, b) = chunk_bounds(len, size, rank);
                let mine = (b - a) * 4;
                for r in 0..size {
                    let skip = mine == 0 || r == rank;
                    t.rs_buf[r].clear();
                    t.rs_buf[r].resize(mine, 0);
                    t.rs_have[r] = 0;
                    t.rs_done[r] = skip;
                    t.ag_done[r] = true;
                    t.ag_have[r] = 0;
                    t.ag_buf[r].clear();
                }
                if t.rs_done.iter().all(|d| *d) {
                    let now = Instant::now();
                    t.rs_mark.first = Some(now);
                    t.rs_mark.last = Some(now);
                }
            }
            Inner::Udp(u) => {
                assert!(!u.active, "ar_begin while a collective is in flight");
                u.prune();
                u.ar_len = len;
                u.active = true;
                u.phase = 1;
                u.expected_chunk = rank;
                u.rs_mark = Mark::new();
                u.ag_mark = Mark::new();
                let (a, b) = chunk_bounds(len, size, rank);
                let mine = (b - a) * 4;
                u.rs = (0..size)
                    .map(|r| if r == rank { Slot::done_empty() } else { Slot::fresh(mine, u.max_payload) })
                    .collect();
                // Allocate AG slots now. A fast peer can send its reduced chunk before we
                // finish reduce-scatter; a done-empty placeholder would discard those datagrams.
                u.ag = (0..size)
                    .map(|r| {
                        if r == rank {
                            Slot::done_empty()
                        } else {
                            let (ca, cb) = chunk_bounds(len, size, r);
                            Slot::fresh((cb - ca) * 4, u.max_payload)
                        }
                    })
                    .collect();
                if u.rs.iter().all(|s| s.done) {
                    let now = Instant::now();
                    u.rs_mark.first = Some(now);
                    u.rs_mark.last = Some(now);
                }
            }
        }
    }
    fn ar_send(&mut self, c: usize, data: &[f32]) {
        if self.size <= 1 {
            return;
        }
        let rank = self.rank;
        let size = self.size;
        let (a, b) = chunk_bounds(self.ar_len_now(), size, c);
        assert_eq!(data.len(), b - a, "ar_send length");
        assert!(c != rank, "ar_send of own chunk");
        if data.is_empty() {
            return;
        }
        self.bytes += (data.len() * 4) as u64;
        match &mut self.inner {
            Inner::Tcp(t) => {
                assert!(t.active && t.phase == 1, "ar_send outside reduce-scatter");
                let bytes_len = data.len() * 4;
                // send_all borrows t mutably and data immutably.
                let ptr = data.as_ptr();
                let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, bytes_len) };
                if let Some(d) = self.diag.as_mut() {
                    d.rs_sent(c, bytes);
                }
                t.send_all(rank, c, bytes, true);
            }
            Inner::Udp(u) => {
                assert!(u.active && u.phase == 1, "ar_send outside reduce-scatter");
                let t0 = Instant::now();
                if let Some(d) = self.diag.as_mut() {
                    d.rs_sent(c, as_bytes(data));
                }
                let pkts = pack(KIND_RS, rank as u8, u.seq, c as u8, as_bytes(data), u.max_payload);
                let mut batch = Vec::new();
                for p in &pkts {
                    u.remember(c, p);
                    batch.push((c, p.clone()));
                }
                u.emit(&batch);
                u.rs_mark.send_ns += t0.elapsed().as_nanos() as u64;
                u.rs_mark.send_done = Some(Instant::now());
            }
        }
    }
    fn ar_finish(&mut self, buf: &mut [f32]) {
        if self.size <= 1 {
            return;
        }
        let rank = self.rank;
        let size = self.size;
        let len = buf.len();
        let (a, b) = chunk_bounds(len, size, rank);
        let mut diag = self.diag.take();
        let accounted = match &mut self.inner {
            Inner::Tcp(t) => {
                assert!(t.active, "ar_finish without ar_begin");
                assert_eq!(t.ar_len, len, "ar_finish length");
                t.wait_phase(rank);
                if let Some(d) = diag.as_mut() {
                    for r in 0..size {
                        if r != rank && !t.rs_buf[r].is_empty() {
                            d.rs_recv(r, &t.rs_buf[r]);
                        }
                    }
                }
                let peer_bufs = t.rs_buf.clone();
                sum_rank_order(buf, a, b, rank, &peer_bufs);
                let rs_mark = t.rs_mark;
                // Switch to all-gather before sending so EAGAIN pumps AG bytes, not RS.
                t.phase = 2;
                t.ag_mark = Mark::new();
                for r in 0..size {
                    if r == rank {
                        t.ag_done[r] = true;
                        continue;
                    }
                    let (ca, cb) = chunk_bounds(len, size, r);
                    let nbytes = (cb - ca) * 4;
                    t.ag_buf[r].clear();
                    t.ag_buf[r].resize(nbytes, 0);
                    t.ag_have[r] = 0;
                    t.ag_done[r] = nbytes == 0;
                }
                if t.ag_done.iter().all(|d| *d) {
                    let now = Instant::now();
                    t.ag_mark.first = Some(now);
                    t.ag_mark.last = Some(now);
                }
                if b > a {
                    let mine = as_bytes(&buf[a..b]).to_vec();
                    if let Some(d) = diag.as_mut() {
                        d.ag_sent(&mine);
                    }
                    for k in 1..size {
                        let j = (rank + k) % size;
                        t.send_all(rank, j, &mine, true);
                    }
                } else if t.ag_mark.send_done.is_none() {
                    t.ag_mark.send_done = Some(Instant::now());
                }
                let ag_bytes = (size - 1) * (b - a) * 4;
                t.wait_phase(rank);
                for r in 0..size {
                    if r == rank || t.ag_buf[r].is_empty() {
                        continue;
                    }
                    let (ca, cb) = chunk_bounds(len, size, r);
                    store_bytes_as_f32(&mut buf[ca..cb], &t.ag_buf[r]);
                    if let Some(d) = diag.as_mut() {
                        d.ag_recv(r, &t.ag_buf[r]);
                    }
                }
                t.active = false;
                t.phase = 0;
                let ag_mark = t.ag_mark;
                Some((rs_mark, ag_mark, ag_bytes as u64))
            }
            Inner::Udp(u) => {
                assert!(u.active, "ar_finish without ar_begin");
                assert_eq!(u.ar_len, len, "ar_finish length");
                let seq = u.seq;
                u.wait_pred(
                    |s| s.rs.iter().all(|sl| sl.done),
                    |s| {
                        let me = s.me as u8;
                        for r in 0..s.rs.len() {
                            if s.rs[r].done {
                                continue;
                            }
                            let miss = UdpState::missing_from(&s.rs[r], KIND_RS, me);
                            s.send_nack(r, &miss);
                        }
                    },
                );
                if let Some(d) = diag.as_mut() {
                    for r in 0..size {
                        if r != rank && !u.rs[r].buf.is_empty() {
                            d.rs_recv(r, &u.rs[r].buf);
                        }
                    }
                }
                let peer_bufs: Vec<Vec<u8>> = u.rs.iter().map(|s| s.buf.clone()).collect();
                sum_rank_order(buf, a, b, rank, &peer_bufs);
                let rs_mark = u.rs_mark;
                u.phase = 2;
                if u.ag.iter().all(|s| s.done) {
                    let now = Instant::now();
                    if u.ag_mark.first.is_none() {
                        u.ag_mark.first = Some(now);
                    }
                    if u.ag_mark.last.is_none() {
                        u.ag_mark.last = Some(now);
                    }
                }
                let ag_bytes = (size - 1) * (b - a) * 4;
                if b > a {
                    let t0 = Instant::now();
                    if let Some(d) = diag.as_mut() {
                        d.ag_sent(as_bytes(&buf[a..b]));
                    }
                    let pkts = pack(KIND_AG, rank as u8, seq, rank as u8, as_bytes(&buf[a..b]), u.max_payload);
                    let mut batch = Vec::new();
                    for dest in 0..size {
                        if dest == rank {
                            continue;
                        }
                        for p in &pkts {
                            u.remember(dest, p);
                            batch.push((dest, p.clone()));
                        }
                    }
                    u.emit(&batch);
                    u.ag_mark.send_ns += t0.elapsed().as_nanos() as u64;
                    u.ag_mark.send_done = Some(Instant::now());
                } else {
                    u.ag_mark.send_done = Some(Instant::now());
                }
                u.wait_pred(
                    |s| s.ag.iter().all(|sl| sl.done),
                    |s| {
                        for r in 0..s.ag.len() {
                            if s.ag[r].done {
                                continue;
                            }
                            let miss = UdpState::missing_from(&s.ag[r], KIND_AG, r as u8);
                            s.send_nack(r, &miss);
                        }
                    },
                );
                for r in 0..size {
                    if r == rank || u.ag[r].buf.is_empty() {
                        continue;
                    }
                    let (ca, cb) = chunk_bounds(len, size, r);
                    store_bytes_as_f32(&mut buf[ca..cb], &u.ag[r].buf);
                    if let Some(d) = diag.as_mut() {
                        d.ag_recv(r, &u.ag[r].buf);
                    }
                }
                let ag_mark = u.ag_mark;
                u.active = false;
                u.phase = 0;
                u.seq = u.seq.wrapping_add(1);
                u.prune();
                Some((rs_mark, ag_mark, ag_bytes as u64))
            }
        };
        if let Some(d) = diag.as_mut() {
            d.out(buf);
        }
        self.diag = diag;
        if let Some((rs_mark, ag_mark, ag_bytes)) = accounted {
            self.account(1, &rs_mark);
            self.account(2, &ag_mark);
            self.bytes += ag_bytes;
            self.calls += 1;
            self.pull_napi();
        }
    }
}

fn all_gather_tcp(t: &mut TcpState, me: usize, n: usize, mine: &[f32], out: &mut [f32]) {
    assert!(!t.active, "all_gather during all-reduce");
    let count = mine.len();
    let nbytes = count * 4;
    t.g_buf = (0..n).map(|_| vec![0u8; nbytes]).collect();
    t.g_have = vec![0; n];
    t.g_done = vec![false; n];
    t.g_done[me] = true;
    t.g_send = vec![0; n];
    t.g_send_done = vec![false; n];
    t.g_send_done[me] = true;
    let send_bytes = as_bytes(mine).to_vec();
    let deadline = Instant::now() + stall_timeout();
    while t.g_send_done.iter().any(|d| !*d) || t.g_done.iter().any(|d| !*d) {
        for j in 0..n {
            if t.g_send_done[j] {
                continue;
            }
            let fd = t.peer_fd(j);
            let off = t.g_send[j];
            match sendmsg_once(fd, &send_bytes[off..], true) {
                Ok(0) => {}
                Ok(k) => {
                    t.g_send[j] += k;
                    if t.g_send[j] >= send_bytes.len() {
                        t.g_send_done[j] = true;
                    }
                }
                Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted => {}
                Err(e) => panic!("quill net: tcp gather send peer {j}: {e}"),
            }
        }
        for j in 0..n {
            if t.g_done[j] {
                continue;
            }
            let fd = t.peer_fd(j);
            let have = t.g_have[j];
            match recv_once(fd, &mut t.g_buf[j][have..], true) {
                Ok(0) => panic!("quill net: tcp peer {j} closed during all-gather"),
                Ok(k) => {
                    t.g_have[j] += k;
                    rearm_quickack(fd);
                    t.note_napi(fd);
                    if t.g_have[j] >= nbytes {
                        t.g_done[j] = true;
                    }
                }
                Err(e) if is_again(&e) || e.kind() == ErrorKind::Interrupted => {}
                Err(e) => panic!("quill net: tcp gather recv peer {j}: {e}"),
            }
        }
        if Instant::now() > deadline {
            panic!("quill net: tcp all-gather stalled");
        }
        if !t.spin {
            let mut fds = Vec::new();
            for j in 0..n {
                if !t.g_done[j] {
                    fds.push(libc::pollfd { fd: t.peer_fd(j), events: libc::POLLIN, revents: 0 });
                }
            }
            if !fds.is_empty() && t.g_send_done.iter().all(|d| *d) {
                let _ = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, 2) };
            } else {
                std::hint::spin_loop();
            }
        } else {
            std::hint::spin_loop();
        }
    }
    for j in 0..n {
        if j == me || count == 0 {
            continue;
        }
        store_bytes_as_f32(&mut out[j * count..(j + 1) * count], &t.g_buf[j]);
    }
}

fn all_gather_udp(u: &mut UdpState, me: usize, n: usize, mine: &[f32], out: &mut [f32]) {
    assert!(!u.active, "all_gather during all-reduce");
    let count = mine.len();
    let nbytes = count * 4;
    u.prune();
    let seq = u.seq;
    u.phase = 4;
    u.extra = (0..n).map(|r| if r == me { Slot::done_empty() } else { Slot::fresh(nbytes, u.max_payload) }).collect();
    if nbytes > 0 {
        let pkts = pack(KIND_GATHER, me as u8, seq, me as u8, as_bytes(mine), u.max_payload);
        let mut batch = Vec::new();
        for dest in 0..n {
            if dest == me {
                continue;
            }
            for p in &pkts {
                u.remember(dest, p);
                batch.push((dest, p.clone()));
            }
        }
        u.emit(&batch);
    }
    u.wait_pred(
        |s| s.extra.iter().all(|sl| sl.done),
        |s| {
            for r in 0..s.extra.len() {
                if s.extra[r].done {
                    continue;
                }
                let miss = UdpState::missing_from(&s.extra[r], KIND_GATHER, r as u8);
                s.send_nack(r, &miss);
            }
        },
    );
    for r in 0..n {
        if r == me || count == 0 {
            continue;
        }
        store_bytes_as_f32(&mut out[r * count..(r + 1) * count], &u.extra[r].buf);
    }
    u.seq = u.seq.wrapping_add(1);
    u.phase = 0;
    u.prune();
}

impl TcpComm {
    fn ar_len_now(&self) -> usize {
        match &self.inner {
            Inner::Tcp(t) => t.ar_len,
            Inner::Udp(u) => u.ar_len,
        }
    }
}

#[cfg(test)]
fn set_drop_every(comm: &mut TcpComm, n: u32) {
    if let Inner::Udp(u) = &mut comm.inner {
        u.drop_every = n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU16, Ordering};

    static NEXT_PORT: AtomicU16 = AtomicU16::new(24000);

    fn opts(transport: Transport, sndbuf: i32) -> ConnectOpts {
        ConnectOpts { transport, busy_poll_us: 0, spin: true, sndbuf, rcvbuf: sndbuf, udp_mtu: 1500, trace: false }
    }

    fn run_mesh<F>(n: usize, opt: ConnectOpts, drop_every: u32, f: F)
    where
        F: Fn(usize, &mut TcpComm) + Send + Sync,
    {
        let base = NEXT_PORT.fetch_add(n as u16 + 2, Ordering::Relaxed);
        let addrs: Vec<String> = (0..n).map(|i| format!("127.0.0.1:{}", base as usize + i as usize)).collect();
        std::thread::scope(|scope| {
            for rank in 0..n {
                let addrs = addrs.clone();
                let f = &f;
                scope.spawn(move || {
                    let mut comm = TcpComm::connect_with(rank, &addrs, opt).unwrap();
                    if drop_every > 0 {
                        set_drop_every(&mut comm, drop_every);
                    }
                    f(rank, &mut comm);
                });
            }
        });
    }

    fn lcg(seed: u64) -> impl FnMut() -> f32 {
        let mut rng = seed;
        move || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 33) % 8192) as f32 / 8.0 - 512.0
        }
    }

    fn reference(parts: &[Vec<f32>]) -> Vec<f32> {
        let mut acc = parts[0].clone();
        for p in &parts[1..] {
            for (a, v) in acc.iter_mut().zip(p.iter()) {
                *a += *v;
            }
        }
        acc
    }

    fn cases(n: usize, lens: &[usize]) -> Vec<(Vec<Vec<f32>>, Vec<f32>)> {
        lens.iter()
            .enumerate()
            .map(|(i, &len)| {
                let mut next = lcg(0xA11C0 + (i as u64 + 1) * 97 + n as u64 * 13);
                let parts: Vec<Vec<f32>> = (0..n).map(|_| (0..len).map(|_| next()).collect()).collect();
                let exp = reference(&parts);
                (parts, exp)
            })
            .collect()
    }

    fn exercise(comm: &mut TcpComm, rank: usize, cases: &[(Vec<Vec<f32>>, Vec<f32>)]) {
        let n = comm.size();
        for (ci, (parts, exp)) in cases.iter().enumerate() {
            let mut buf = parts[rank].clone();
            let len = buf.len();
            let me = comm.rank();
            if ci % 2 == 0 {
                comm.all_reduce(&mut buf);
            } else {
                comm.ar_begin(len);
                let mut order: Vec<usize> = (0..n).filter(|&c| c != me).collect();
                if !order.is_empty() {
                    let rot = (ci + rank) % order.len();
                    order.rotate_left(rot);
                    if rank % 2 == 1 {
                        order.reverse();
                    }
                }
                for c in order {
                    if (c + ci + rank) % 3 == 0 {
                        std::thread::yield_now();
                    }
                    let (a, b) = chunk_bounds(len, n, c);
                    comm.ar_send(c, &buf[a..b]);
                }
                comm.ar_finish(&mut buf);
            }
            assert_eq!(&buf, exp, "rank {rank} call {ci} len {len} transport");
        }
    }

    #[test]
    fn tcp_loopback_pipeline_bit_identical() {
        let lens = [1usize, 3, 4, 5, 17, 128, 2304, 2305];
        let mut many = Vec::new();
        for _ in 0..2 {
            many.extend_from_slice(&lens);
        }
        let cases = cases(4, &many);
        run_mesh(4, opts(Transport::Tcp, 4 << 20), 0, move |rank, comm| exercise(comm, rank, &cases));
    }

    #[test]
    fn udp_loopback_pipeline_bit_identical() {
        let lens = [1usize, 4, 5, 64, 2304, 2305, 3000];
        let mut many = Vec::new();
        for _ in 0..2 {
            many.extend_from_slice(&lens);
        }
        let cases = cases(4, &many);
        run_mesh(4, opts(Transport::Udp, 4 << 20), 0, move |rank, comm| exercise(comm, rank, &cases));
    }

    #[test]
    fn udp_loopback_survives_loss() {
        // Every 3rd data datagram is dropped. NACK + resend must still match the reference.
        let lens = [8usize, 64, 2304, 2305, 4000];
        let cases = cases(4, &lens);
        run_mesh(4, opts(Transport::Udp, 4 << 20), 3, move |rank, comm| exercise(comm, rank, &cases));
    }

    #[test]
    fn tcp_loopback_small_buffers_no_deadlock() {
        // Chunk is larger than the socket buffer, so send and recv must be interleaved.
        let lens = [80_000usize];
        let cases = cases(4, &lens);
        run_mesh(4, opts(Transport::Tcp, 8 * 1024), 0, move |rank, comm| exercise(comm, rank, &cases));
    }

    #[test]
    fn udp_and_tcp_gather_and_broadcast() {
        for transport in [Transport::Tcp, Transport::Udp] {
            run_mesh(4, opts(transport, 4 << 20), 0, move |rank, comm| {
                let count = 1000;
                let mine: Vec<f32> = (0..count).map(|i| (rank * 1000 + i) as f32 * 0.125).collect();
                let mut out = Vec::new();
                comm.all_gather(&mine, &mut out);
                assert_eq!(out.len(), count * 4);
                for r in 0..4 {
                    for i in 0..count {
                        assert_eq!(out[r * count + i], (r * 1000 + i) as f32 * 0.125);
                    }
                }
                let mut msg = if rank == 0 { vec![9u32, 8, 7, 6, 1_000_003] } else { vec![0u32; 5] };
                comm.broadcast_u32(&mut msg).unwrap();
                assert_eq!(msg, vec![9, 8, 7, 6, 1_000_003]);
            });
        }
    }

    /// An idle API server: workers wait in broadcast_u32 for longer than the socket read timeout.
    /// That is not a stall; they must still get the next command (it used to fail with EAGAIN).
    #[test]
    fn tcp_broadcast_survives_idle_longer_than_read_timeout() {
        run_mesh(3, opts(Transport::Tcp, 1 << 20), 0, move |rank, comm| {
            if let Inner::Tcp(t) = &comm.inner {
                for p in t.peers.iter().flatten() {
                    p.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
                }
            }
            if rank == 0 {
                std::thread::sleep(Duration::from_millis(600));
            }
            let mut msg = if rank == 0 { vec![5u32, 4, 3] } else { vec![0u32; 3] };
            comm.broadcast_u32(&mut msg).unwrap();
            assert_eq!(msg, vec![5, 4, 3]);
        });
    }

    #[test]
    fn header_roundtrip_and_two_fragments() {
        let payload = vec![7u8; 2304];
        let pkts = pack(KIND_RS, 2, 9, 1, &payload, 1456);
        assert_eq!(pkts.len(), 2, "2304 bytes must be two datagrams under a 1500-byte MTU");
        let h0 = parse_hdr(&pkts[0]).unwrap();
        let h1 = parse_hdr(&pkts[1]).unwrap();
        assert_eq!(h0.nfrag, 2);
        assert_eq!(h0.frag, 0);
        assert_eq!(h1.frag, 1);
        assert_eq!(h0.src, 2);
        assert_eq!(h0.seq, 9);
        assert_eq!(h0.chunk, 1);
        assert_eq!(h0.len as usize, 1456);
        assert_eq!(h1.len as usize, 2304 - 1456);
        let mut back = vec![0u8; 2304];
        back[..1456].copy_from_slice(&pkts[0][HDR..]);
        back[1456..].copy_from_slice(&pkts[1][HDR..]);
        assert_eq!(back, payload);
    }
}
