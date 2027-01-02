# Windows USB4 P2P RDMA (`windows-usb4-rdma` / NDv2)

`dubu-stack` integrates Microsoft's [`windows-usb4-rdma`](https://github.com/microsoft/windows-usb4-rdma)
(`v0.1.1`, MIT) as a pure-Rust, zero-C-dependency transport (`--transport nd2` /
`windows-nd2`). At runtime on Windows 11, `dubu-dist` dynamically loads `ndprov.dll` via
`libloading` and drives NetworkDirect v2 (`IND2Provider` / `IND2Adapter` /
`IND2CompletionQueue` / `IND2MemoryRegion` / `IND2QueuePair`) through `#[repr(C)]` COM
vtables.

## Provider Search Order

1. `USB4_NDPROV_PATH`
2. `DUBU_NDPROV_PATH`
3. `C:\Tools\windows-usb4-rdma\ndprov.dll`
4. System `PATH` (`ndprov.dll`)

## Installation (Windows 11 x64 / ARM64)

1. Download and extract `windows-usb4-rdma-0.1.1-{x64,ARM64}.zip` to
   `C:\Tools\windows-usb4-rdma\`.
2. From an elevated PowerShell prompt, register the NDv2 provider:
   ```powershell
   C:\Tools\windows-usb4-rdma\ndprov_install.exe install
   C:\Tools\windows-usb4-rdma\ndprov_install.exe dump
   ```
   Confirm `NetworkDirect USB4 Provider` (`{1F6A4848-5D04-4C77-B96C-4AB28A39449D}`,
   `NDv2 0x20000`) appears.
3. Verify readiness:
   ```powershell
   dubu doctor
   dubu cluster status --json
   ```

## Addressing & Multi-Cable `/30` Subnets

With multiple USB4 cables attached, Windows assigns overlapping link-local
`169.254.0.0/16` routes across adapters, which breaks `NdResolveAddress`. Assign a
unique `/30` IPv4 subnet to each cable:

| Cable | Node A | Node B |
| --- | --- | --- |
| Rail 1 | `192.168.10.1/30` | `192.168.10.2/30` |
| Rail 2 | `192.168.20.1/30` | `192.168.20.2/30` |

`dubu doctor` automatically flags ambiguous `169.254.0.0/16` multi-adapter setups and
overlapping `/30` subnets.

## Firewall Profile

Windows places gateway-less USB4 P2P adapters into the **Public** firewall profile.
Either switch the adapter to `Private` or add CIDR-scoped rules for your `/30` subnets
(and `169.254.0.0/16` if single-cable link-local) allowing TCP `19400` (NDv2 listener /
`usb4-rdma`), `42100` (bootstrap), and `49152-65535` (dynamic ephemeral data ports used
by `usb4-ip` fallback).

## OS Driver Availability (`GUID_DEVINTERFACE_RDMA`)

`ndprov.dll` (`v0.1.1`) enumerates adapters exposing `GUID_DEVINTERFACE_RDMA`
(`{F2E7CE00-5BD5-4E0C-B4A0-4A2D3FCCE7A3}`). On Windows 11 24H2 builds `26100.1742` and
`26100.9457`, the inbox `USB4(TM) P2P Network Adapter` driver does not publish this
device interface class, so `ndprov.dll` loads cleanly (`dll_loaded=true`) but reports
`adapter_addresses=[]` (`available=false`, `ndadapterinfo.exe` returns `0xC0000141`).
`--transport usb4` and `--transport auto` automatically fall back to `usb4-ip` over the
same `/30` USB4 P2P links.

## Running Distributed Ranks

```powershell
# Rank 0 (head)
dubu -s cluster.mode=tp -s cluster.transport=nd2 -s cluster.world_size=2 `
  -s cluster.rank=0 -s cluster.bootstrap=192.168.1.10:42100 `
  -s cluster.usb4_addr=192.168.10.1 serve model.gguf

# Rank 1 (worker)
dubu -s cluster.mode=tp -s cluster.transport=nd2 -s cluster.world_size=2 `
  -s cluster.rank=1 -s cluster.bootstrap=192.168.1.10:42100 `
  -s cluster.usb4_addr=192.168.10.2 cluster worker model.gguf
```

When `-s cluster.transport=usb4` or `-s cluster.transport=auto` is set on Windows,
`dubu-dist` automatically prefers `windows-nd2` when `ndprov.dll` reports active USB4 P2P
adapters and falls back to `usb4-ip` / `tcp` otherwise.

## Current `v0.1.1` Provider Constraints

- `DllGetClassObject` returns `IND2Provider*` directly for `IID_IND2Provider` (no
  `IClassFactory` indirection).
- Data path is strictly two-sided `Send`/`Receive`; `Read`/`Write`/`Bind`/`Invalidate`
  return `ND_NOT_SUPPORTED`.
- Buffers and MR registrations must be 4 KiB page-aligned, MR lengths must be multiples of
  4 KiB, `nSge <= 1`, and only `0` or `ND_MR_FLAG_ALLOW_LOCAL_WRITE` is accepted.

See also [Multi-node USB4](usb4.md).
