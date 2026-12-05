#!/usr/bin/env python3
"""Run the pinned converter with disk-backed eager NVFP4 writer payloads."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile


GIB = 1024 ** 3
CONVERTER_REVISION = "171527522610996f5f0acf12334e185156ca8f44"
SOURCE_HASHES = {
    "convert_hf_to_gguf.py": "e816a9d7a0d10433009a2fa594e95e8d942f5ba5a40a57d3747708bd43884133",
    "conversion/base.py": "8b6e30398655f427184af739768ffe165c4664610c9a480f9da65496bfc06619",
    "conversion/minimax.py": "011e2294dacdaa0aae5a6eabf0fdccb3e472d114b37e0cd26b32dcdefd3f15e8",
    "gguf-py/gguf/gguf_writer.py": "f3f74557d3cba35956b3f233b57c3f7cc8837a14799c12bdd284073621d70830",
}
COPY_BYTES = 1024 ** 2
NVFP4_BLOCK_BYTES = 36


@dataclass(frozen=True)
class SpooledTensor:
    fd: int
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: object

    def tofile(self, target):
        remaining = self.nbytes
        offset = self.offset
        while remaining:
            block = os.pread(self.fd, min(COPY_BYTES, remaining), offset)
            if not block or target.write(block) != len(block):
                raise OSError("short read from NVFP4 spool or short GGUF write")
            offset += len(block)
            remaining -= len(block)


@contextmanager
def spool_nvfp4(gguf, numpy, scratch, cap):
    """Spill eager NVFP4 bytes while preserving the writer's layout and sharding."""
    original = gguf.GGUFWriter.add_tensor
    with tempfile.TemporaryFile(mode="w+b", buffering=0, dir=scratch) as spool:
        fd = spool.fileno()
        # A killed converter must release the spool even if Python cleanup cannot run.
        if os.fstat(fd).st_nlink:
            raise OSError("the NVFP4 spool is not anonymous")

        def add_tensor(writer, name, tensor, raw_shape=None, raw_dtype=None,
                       tensor_endianess=None):
            if raw_dtype == gguf.GGMLQuantizationType.NVFP4 and isinstance(tensor, numpy.ndarray):
                if (writer.use_temp_file or writer.endianess != gguf.GGUFEndian.LITTLE
                        or tensor_endianess not in (None, gguf.GGUFEndian.LITTLE)
                        or sys.byteorder != "little"):
                    raise ValueError("NVFP4 spooling requires the standard little-endian GGUF writer")
                shape = tuple(tensor.shape)
                if (tensor.dtype != numpy.uint8 or not tensor.flags.c_contiguous
                        or len(shape) not in (2, 3) or min(shape) <= 0
                        or shape[-1] % NVFP4_BLOCK_BYTES or math.prod(shape) != tensor.nbytes
                        or (raw_shape is not None and tuple(raw_shape) != shape)):
                    raise ValueError(f"invalid packed NVFP4 byte layout for {name}")
                start = spool.tell()
                end = start + tensor.nbytes
                if end > cap:
                    raise OSError("NVFP4 spool exceeded its configured byte limit")
                tensor.tofile(spool)
                if spool.tell() != end:
                    raise OSError(f"short NVFP4 spool write for {name}")
                tensor = SpooledTensor(fd, start, tensor.nbytes, shape, tensor.dtype)
            return original(writer, name, tensor, raw_shape=raw_shape, raw_dtype=raw_dtype,
                            tensor_endianess=tensor_endianess)

        gguf.GGUFWriter.add_tensor = add_tensor
        try:
            yield spool
        finally:
            gguf.GGUFWriter.add_tensor = original


def run(source, scratch, cap, converter_args):
    for relative, expected in SOURCE_HASHES.items():
        if hashlib.sha256((source / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"converter source does not match pinned revision: {relative}")
    if shutil.disk_usage(scratch).free < cap:
        raise OSError("insufficient free space for the configured NVFP4 spool")

    gguf_source = source / "gguf-py"
    sys.path[:0] = [str(gguf_source), str(source)]
    import gguf
    import numpy

    if not Path(gguf.__file__).resolve().is_relative_to(gguf_source):
        raise ValueError("the converter did not import GGUF from the pinned source tree")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    entrypoint = str(source / "convert_hf_to_gguf.py")
    original_argv = sys.argv
    with spool_nvfp4(gguf, numpy, scratch, cap) as spool:
        sys.argv = [entrypoint, *converter_args]
        try:
            runpy.run_path(entrypoint, run_name="__main__")
        finally:
            sys.argv = original_argv
        print(f"Spilled {spool.tell():,} NVFP4 bytes", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", required=True, type=Path, help="Pinned llama.cpp source tree")
    parser.add_argument("--converter-revision", required=True, choices=[CONVERTER_REVISION])
    parser.add_argument("--spool-parent", required=True, type=Path, help="Directory for the anonymous spool")
    parser.add_argument("--spool-cap-bytes", type=int, default=260 * GIB)
    parser.add_argument("converter_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    forwarded = args.converter_args
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]
    flags = {option.partition("=")[0] for option in forwarded}
    if not forwarded or flags & {"--remote", "--use-temp-file", "--bigendian", "--no-lazy", "--dry-run"}:
        parser.error("provide local converter arguments without remote, eager, temp-file, big-endian or dry-run mode")
    if args.spool_cap_bytes <= 0:
        parser.error("--spool-cap-bytes must be positive")
    try:
        run(args.converter.resolve(strict=True), args.spool_parent.resolve(strict=True),
            args.spool_cap_bytes, forwarded)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
