#!/usr/bin/env python3
"""Static ISA zero-spill and VGPR/LDS cliff gate for HIPRTC kernels.

Parses AMDGPU ELF `.note` (`NT_AMDGPU_METADATA`, MsgPack `amdhsa.kernels`)
directly with zero external dependencies and compares against a checked-in
baseline JSON for gfx1151 / gfx1150 across both fast (`-O3 -ffast-math`) and
strict (`-O3`) compilation modes.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Exact concatenation order from crates/dubu-kernels/src/kernels/hiprtc/kernels.rs.
HIPRTC_SRC_FILES = [
    "01_prelude.hip",
    "02_gemm_base.hip",
    "03_bidir_attn.hip",
    "04_dist_moe_gemv.hip",
    "05_gemm_q8_t1_rq.hip",
    "06_paged_attn_pack.hip",
    "07_gemm_int8_wmma.hip",
    "10_paged_lds_fa.hip",
    "11_moe_supertile.hip",
    "12_t1_diet_fused.hip",
    "13_dist_rdma_fused.hip",
    "14_cdna_mfma.hip",
    "15_deltanet_b1.hip",
    "16_xdna_bfp16.hip",
    "17_w4a4_arcquant.hip",
    "18_sol_attn2_wmma.hip",
]

GFX11_VGPR_CLIFFS = (96, 128, 160, 192, 256)
LDS_CLIFFS = (16384, 21845, 32768, 65536)
MAX_VGPR_DELTA = 8

SHT_NOTE = 7
NT_AMDGPU_METADATA = 32


class MsgPackReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def _take(self, n: int) -> bytes:
        end = self.pos + n
        if end > len(self.data):
            raise ValueError(f"truncated msgpack at {self.pos} (need {n})")
        out = self.data[self.pos : end]
        self.pos = end
        return out

    def read(self) -> Any:
        b = self._take(1)[0]
        if b <= 0x7F:
            return b
        if 0x80 <= b <= 0x8F:
            return self._read_map(b & 0x0F)
        if 0x90 <= b <= 0x9F:
            return self._read_array(b & 0x0F)
        if 0xA0 <= b <= 0xBF:
            return self._take(b & 0x1F).decode("utf-8", errors="replace")
        if b >= 0xE0:
            return b - 0x100
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self._take(self._take(1)[0])
        if b == 0xC5:
            return self._take(struct.unpack(">H", self._take(2))[0])
        if b == 0xC6:
            return self._take(struct.unpack(">I", self._take(4))[0])
        if b == 0xCA:
            return struct.unpack(">f", self._take(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", self._take(8))[0]
        if b == 0xCC:
            return self._take(1)[0]
        if b == 0xCD:
            return struct.unpack(">H", self._take(2))[0]
        if b == 0xCE:
            return struct.unpack(">I", self._take(4))[0]
        if b == 0xCF:
            return struct.unpack(">Q", self._take(8))[0]
        if b == 0xD0:
            return struct.unpack(">b", self._take(1))[0]
        if b == 0xD1:
            return struct.unpack(">h", self._take(2))[0]
        if b == 0xD2:
            return struct.unpack(">i", self._take(4))[0]
        if b == 0xD3:
            return struct.unpack(">q", self._take(8))[0]
        if b == 0xD9:
            return self._take(self._take(1)[0]).decode("utf-8", errors="replace")
        if b == 0xDA:
            n = struct.unpack(">H", self._take(2))[0]
            return self._take(n).decode("utf-8", errors="replace")
        if b == 0xDB:
            n = struct.unpack(">I", self._take(4))[0]
            return self._take(n).decode("utf-8", errors="replace")
        if b == 0xDC:
            return self._read_array(struct.unpack(">H", self._take(2))[0])
        if b == 0xDD:
            return self._read_array(struct.unpack(">I", self._take(4))[0])
        if b == 0xDE:
            return self._read_map(struct.unpack(">H", self._take(2))[0])
        if b == 0xDF:
            return self._read_map(struct.unpack(">I", self._take(4))[0])
        if b == 0xC7:
            n = self._take(1)[0]
            ext_type = struct.unpack(">b", self._take(1))[0]
            return (ext_type, self._take(n))
        if b == 0xC8:
            n = struct.unpack(">H", self._take(2))[0]
            ext_type = struct.unpack(">b", self._take(1))[0]
            return (ext_type, self._take(n))
        if b == 0xC9:
            n = struct.unpack(">I", self._take(4))[0]
            ext_type = struct.unpack(">b", self._take(1))[0]
            return (ext_type, self._take(n))
        raise ValueError(f"unsupported msgpack tag 0x{b:02x} at {self.pos - 1}")

    def _read_array(self, n: int) -> list[Any]:
        return [self.read() for _ in range(n)]

    def _read_map(self, n: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for _ in range(n):
            k = self.read()
            v = self.read()
            out[str(k)] = v
        return out


def unwrap_offload_bundle(data: bytes) -> bytes:
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if not data.startswith(magic):
        return data
    pos = len(magic)
    num_entries = struct.unpack_from("<Q", data, pos)[0]
    pos += 8
    for _ in range(num_entries):
        off, size, id_len = struct.unpack_from("<QQQ", data, pos)
        pos += 24
        entry_id = data[pos : pos + id_len].decode("utf-8", errors="replace")
        pos += id_len
        if "hip" in entry_id and "amdgcn" in entry_id and size >= 64:
            return data[off : off + size]
    raise ValueError("no amdgcn HIP entry found in clang offload bundle")


def parse_amdgpu_metadata_elf(data: bytes) -> dict[str, dict[str, int]]:
    data = unwrap_offload_bundle(data)
    if len(data) < 64 or data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file")
    ei_class = data[4]
    ei_data = data[5]
    if ei_class != 2 or ei_data != 1:
        raise ValueError(f"expected ELF64 little-endian, got class={ei_class} data={ei_data}")

    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize = struct.unpack_from("<H", data, 58)[0]
    e_shnum = struct.unpack_from("<H", data, 60)[0]

    kernels: dict[str, dict[str, int]] = {}
    for i in range(e_shnum):
        sh_off = e_shoff + i * e_shentsize
        sh_type = struct.unpack_from("<I", data, sh_off + 4)[0]
        if sh_type != SHT_NOTE:
            continue
        sec_off = struct.unpack_from("<Q", data, sh_off + 24)[0]
        sec_size = struct.unpack_from("<Q", data, sh_off + 32)[0]
        pos = sec_off
        end = sec_off + sec_size
        while pos + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", data, pos)
            pos += 12
            name = data[pos : pos + namesz]
            pos += (namesz + 3) & ~3
            desc = data[pos : pos + descsz]
            pos += (descsz + 3) & ~3
            if ntype == NT_AMDGPU_METADATA and name.rstrip(b"\x00") == b"AMDGPU":
                meta = MsgPackReader(desc).read()
                for k in meta.get("amdhsa.kernels", []):
                    kname = str(k.get(".name", ""))
                    if not kname:
                        continue
                    kernels[kname] = {
                        "vgpr_count": int(k.get(".vgpr_count", 0)),
                        "sgpr_count": int(k.get(".sgpr_count", 0)),
                        "agpr_count": int(k.get(".agpr_count", 0)),
                        "group_segment_fixed_size": int(k.get(".group_segment_fixed_size", 0)),
                        "private_segment_fixed_size": int(k.get(".private_segment_fixed_size", 0)),
                        "vgpr_spill_count": int(k.get(".vgpr_spill_count", 0)),
                        "sgpr_spill_count": int(k.get(".sgpr_spill_count", 0)),
                        "max_flat_workgroup_size": int(k.get(".max_flat_workgroup_size", 0)),
                    }
    if not kernels:
        raise ValueError("no amdhsa.kernels metadata found in ELF .note section")
    return kernels


def assemble_hiprtc_src(src_dir: Path) -> str:
    kernels_rs = src_dir.parent / "kernels.rs"
    if kernels_rs.exists():
        import re

        listed = re.findall(r'include_str!\("src/([^"]+)"\)', kernels_rs.read_text(encoding="utf-8"))
        files = listed if listed else HIPRTC_SRC_FILES
    else:
        files = HIPRTC_SRC_FILES
    parts = [(src_dir / name).read_text(encoding="utf-8") for name in files]
    return "".join(parts)


def compile_src_to_hsaco(src: str, arch: str, fast_math: bool, clang: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="hiprtc_isa_") as td:
        cu_path = Path(td) / "dubu_hiprtc.hip"
        out_path = Path(td) / "dubu_hiprtc.hsaco"
        cu_path.write_text("#include <hip/hip_runtime.h>\n" + src, encoding="utf-8")
        cmd = [
            clang,
            "-x",
            "hip",
            "--offload-device-only",
            f"--offload-arch={arch}",
            "-D__HIP_PLATFORM_AMD__",
            "-std=c++17",
            "-O3",
        ]
        if fast_math:
            cmd.append("-ffast-math")
        cmd.extend(["-o", str(out_path), str(cu_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"compile failed for {arch} (fast_math={fast_math}):\n{proc.stderr.strip()}"
            )
        return out_path.read_bytes()


def crossed_cliff(old: int, new: int, cliffs: tuple[int, ...]) -> int | None:
    for c in cliffs:
        if old <= c < new:
            return c
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=Path("crates/dubu-kernels/src/kernels/hiprtc/src"),
        help="Path to hiprtc/src directory",
    )
    ap.add_argument("--arches", default="gfx1151,gfx1150", help="Comma-separated gfx arches")
    ap.add_argument("--modes", default="fast,strict", help="Comma-separated modes: fast,strict")
    ap.add_argument(
        "--clang",
        default=os.environ.get("HIP_CLANG", "/opt/rocm/llvm/bin/clang++"),
        help="Path to ROCm clang++",
    )
    ap.add_argument("--hsaco", type=Path, help="Inspect an existing .hsaco directly")
    ap.add_argument(
        "--baseline",
        type=Path,
        default=Path("scripts/hiprtc-isa-baseline.json"),
        help="Baseline JSON path for VGPR/LDS delta checks",
    )
    ap.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write current metrics to --baseline after passing zero-spill gate",
    )
    ap.add_argument("--max-vgpr-delta", type=int, default=MAX_VGPR_DELTA)
    ap.add_argument("--json-out", type=Path, help="Optional JSON report output path")
    args = ap.parse_args()

    errors: list[str] = []
    report: dict[str, dict[str, dict[str, dict[str, int]]]] = {}

    if args.hsaco:
        kernels = parse_amdgpu_metadata_elf(args.hsaco.read_bytes())
        spills = 0
        for name, m in sorted(kernels.items()):
            if (
                m["private_segment_fixed_size"] > 0
                or m["vgpr_spill_count"] > 0
                or m["sgpr_spill_count"] > 0
            ):
                spills += 1
                errors.append(
                    f"SPILL {name}: priv={m['private_segment_fixed_size']} "
                    f"vspill={m['vgpr_spill_count']} sspill={m['sgpr_spill_count']}"
                )
        max_vgpr = max(m["vgpr_count"] for m in kernels.values())
        print(
            f"{args.hsaco}: {len(kernels)} kernels, spills={spills}, max_vgpr={max_vgpr}"
        )
        for name, m in sorted(kernels.items()):
            if name.startswith("moe_supertile"):
                print(
                    f"  {name}: vgpr={m['vgpr_count']} sgpr={m['sgpr_count']} "
                    f"lds={m['group_segment_fixed_size']} priv={m['private_segment_fixed_size']}"
                )
        if errors:
            for e in errors:
                print(e, file=sys.stderr)
            return 1
        return 0

    src = assemble_hiprtc_src(args.src_dir)
    arches = [a.strip() for a in args.arches.split(",") if a.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    for arch in arches:
        report[arch] = {}
        for mode in modes:
            fast_math = mode == "fast"
            hsaco = compile_src_to_hsaco(src, arch, fast_math, args.clang)
            kernels = parse_amdgpu_metadata_elf(hsaco)
            report[arch][mode] = dict(sorted(kernels.items()))
            spills = 0
            for name, m in sorted(kernels.items()):
                if (
                    m["private_segment_fixed_size"] > 0
                    or m["vgpr_spill_count"] > 0
                    or m["sgpr_spill_count"] > 0
                ):
                    spills += 1
                    errors.append(
                        f"SPILL [{arch}/{mode}] {name}: "
                        f"priv={m['private_segment_fixed_size']} "
                        f"vspill={m['vgpr_spill_count']} sspill={m['sgpr_spill_count']}"
                    )
            max_vgpr = max(m["vgpr_count"] for m in kernels.values())
            print(f"[{arch}/{mode}] {len(kernels)} kernels, spills={spills}, max_vgpr={max_vgpr}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if errors:
        for e in errors:
            print(e, file=sys.stderr)
        return 1

    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"updated baseline: {args.baseline}")
        return 0

    if args.baseline.exists():
        base = json.loads(args.baseline.read_text(encoding="utf-8"))
        for arch, mode_map in report.items():
            base_arch = base.get(arch, {})
            for mode, kernels in mode_map.items():
                base_kernels = base_arch.get(mode, {})
                for name, m in kernels.items():
                    bm = base_kernels.get(name)
                    if not bm:
                        continue
                    v_old, v_new = bm["vgpr_count"], m["vgpr_count"]
                    if v_new - v_old > args.max_vgpr_delta:
                        errors.append(
                            f"VGPR_DELTA [{arch}/{mode}] {name}: {v_old} -> {v_new} (+{v_new - v_old} > {args.max_vgpr_delta})"
                        )
                    v_cliff = crossed_cliff(v_old, v_new, GFX11_VGPR_CLIFFS)
                    if v_cliff is not None:
                        errors.append(
                            f"VGPR_CLIFF [{arch}/{mode}] {name}: {v_old} -> {v_new} (crossed {v_cliff})"
                        )
                    l_old, l_new = bm["group_segment_fixed_size"], m["group_segment_fixed_size"]
                    l_cliff = crossed_cliff(l_old, l_new, LDS_CLIFFS)
                    if l_cliff is not None:
                        errors.append(
                            f"LDS_CLIFF [{arch}/{mode}] {name}: {l_old} -> {l_new} (crossed {l_cliff} B)"
                        )
        if errors:
            for e in errors:
                print(e, file=sys.stderr)
            return 1
        print(f"PASS: zero spills and all VGPR/LDS deltas within limits vs {args.baseline}")
    else:
        print("PASS: zero spills (no baseline file found to compare deltas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
