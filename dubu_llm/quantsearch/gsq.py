"""Refine a GGUF seed in its existing Q2_K and Q3_K block formats."""

import math
import os
from contextlib import ExitStack
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from ..common import IN_WHEEL, identity, require, save_json
from .taxonomy import shards

if IN_WHEEL:
    from .._assets.catalog.gguf import GGUF, row_size
else:
    from catalog.gguf import GGUF, row_size


def chunks(packed, bits, width):
    import numpy as np

    shift = np.arange(0, 8, bits, dtype=np.uint8).reshape(1, 1, -1, 1)
    values = packed.reshape(len(packed), -1, 1, width) >> shift
    return (values & ((1 << bits) - 1)).reshape(len(packed), -1)


def pack_chunks(values, bits, width):
    import numpy as np

    shift = np.arange(0, 8, bits, dtype=np.uint8).reshape(1, 1, -1, 1)
    lanes = values.reshape(len(values), -1, 8 // bits, width)
    return np.bitwise_or.reduce(lanes << shift, axis=2).reshape(len(values), -1)


def unpack(blocks, kind):
    """Return code indices, local scale codes, and the shared FP16 scales."""
    import numpy as np

    if kind == 10:
        scales = blocks[:, :16]
        codes = chunks(blocks[:, 16:80], 2, 32)
        return codes, scales & 15, scales >> 4, blocks[:, 80:]
    require(kind == 11, "GSQ requires Q2_K or Q3_K")
    codes = chunks(blocks[:, 32:96], 2, 32) + (chunks(blocks[:, :32], 1, 32) << 2)
    scales = chunks(blocks[:, 96:104], 4, 8) | (chunks(blocks[:, 104:108], 2, 4) << 4)
    return codes, scales, np.zeros_like(scales), blocks[:, 108:]


def pack(codes, scales, mins, shared, kind):
    import numpy as np

    low = pack_chunks(codes & 3, 2, 32)
    if kind == 10:
        return np.column_stack((scales | (mins << 4), low, shared))
    return np.column_stack((pack_chunks(codes >> 2, 1, 32), low,
                            pack_chunks(scales & 15, 4, 8), pack_chunks(scales >> 4, 2, 4), shared))


def refine(blocks, reference, importance, kind, generator, steps, device):
    import numpy as np
    import torch
    from torch.nn import functional as fn

    packed_codes, packed_scales, packed_mins, shared = unpack(blocks, kind)
    x = torch.as_tensor(reference.reshape(-1, 16, 16), dtype=torch.float32, device=device)
    weights = torch.as_tensor(importance.reshape(-1, 16, 16), dtype=torch.float32, device=device)
    weights = weights / weights.amax(dim=(1, 2), keepdim=True).clamp_min(1e-20)
    bases = torch.as_tensor(shared.copy().view("<f2").astype(np.float32), device=device)
    levels = torch.arange(4 if kind == 10 else 8, dtype=torch.float32, device=device)
    if kind == 11:
        levels -= 4
    code = torch.as_tensor(packed_codes.astype(np.int64), device=device).reshape(-1, 16, 16)
    logits = (2.0 * fn.one_hot(code, len(levels)).float()).requires_grad_()
    scales = torch.as_tensor(packed_scales.astype(np.float32), device=device).requires_grad_()
    mins = torch.as_tensor(packed_mins.astype(np.float32), device=device).requires_grad_(kind == 10)
    optimizer = torch.optim.Adam([logits, scales, mins] if kind == 10 else [logits, scales], lr=0.08)

    def error(values):
        return ((values - x).square() * weights).sum(dim=(1, 2))

    def decode(codes, sc, mn):
        if kind == 10:
            return ((sc * bases[:, :1]).unsqueeze(-1) * codes -
                    (mn * bases[:, 1:2]).unsqueeze(-1))
        return ((sc - 32) * bases).unsqueeze(-1) * codes

    def rounded(values, limit):
        clamped = values.clamp(0, limit)
        return clamped + (clamped.round() - clamped).detach()

    best_code = code.clone()
    best_sc, best_min = scales.detach().clone(), mins.detach().clone()
    best_error = seed_error = error(decode(levels[code], best_sc, best_min))
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        u = torch.rand(logits.shape, generator=generator, device=device).clamp_(1e-6, 1 - 1e-6)
        temperature = 0.2 ** (step / max(1, steps - 1))
        probabilities = ((logits - (-u.log()).log()) / temperature).softmax(-1)
        soft = probabilities @ levels
        hard = levels[probabilities.argmax(-1)]
        sc = rounded(scales, 15 if kind == 10 else 63)
        mn = rounded(mins, 15)
        error(decode(soft + (hard - soft).detach(), sc, mn)).sum().backward()
        optimizer.step()
        with torch.no_grad():
            code = logits.argmax(-1)
            sc = scales.round().clamp_(0, 15 if kind == 10 else 63)
            mn = mins.round().clamp_(0, 15)
            current = error(decode(levels[code], sc, mn))
            improved = current < best_error
            best_error = torch.where(improved, current, best_error)
            best_code = torch.where(improved[:, None, None], code, best_code)
            best_sc = torch.where(improved[:, None], sc, best_sc)
            best_min = torch.where(improved[:, None], mn, best_min)
    codes = best_code.reshape(-1, 256).to(torch.uint8).cpu().numpy()
    sc = best_sc.to(torch.uint8).cpu().numpy()
    mn = best_min.to(torch.uint8).cpu().numpy()
    return pack(codes, sc, mn, shared, kind), seed_error.sum().item(), best_error.sum().item()


def inventory(path, stack):
    handles = {}
    tensors = {}
    for part in shards(path):
        stream = stack.enter_context(part.open("rb"))
        header = GGUF(stream, part.stat().st_size, include_shapes=True)
        handles[part] = stream
        for name, (shape, kind) in header.tensor_shapes.items():
            require(name not in tensors, f"duplicate tensor across shards: {name}")
            tensors[name] = part, shape, kind, header.data_start + header.tensor_offsets[name]
    return handles, tensors


def read_at(stream, offset, size):
    stream.seek(offset)
    data = stream.read(size)
    require(len(data) == size, "unexpected end of GGUF tensor")
    return data


def reference_rows(raw, kind, rows, columns):
    import numpy as np

    if kind == 30:
        # BF16 stores the high 16 bits of FP32.
        floats = (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    else:
        floats = np.frombuffer(raw, dtype="<f4" if kind == 0 else "<f2").astype(np.float32)
    return floats.reshape(rows, columns)


def copy_seed(source, target):
    if sys.platform == "linux" and shutil.which("cp"):
        subprocess.run(["cp", "--reflink=auto", "--", source, target], check=True)
    else:
        shutil.copyfile(source, target)


def run(args):
    import numpy as np
    import torch

    output = args.output.resolve()
    require(not output.exists() and output.parent.is_dir(), "output must name a new directory")
    matches = re.compile(args.tensor)
    device = torch.device(args.device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    stats = []
    with ExitStack() as stack:
        sources, source_tensors = inventory(args.reference.resolve(), stack)
        seeds, seed_tensors = inventory(args.gguf_seed.resolve(), stack)
        matrices, matrix_tensors = inventory(args.imatrix.resolve(), stack)
        selected = [name for name, (_, _, kind, _) in seed_tensors.items()
                    if kind in (10, 11) and matches.search(name)]
        require(selected, "no Q2_K or Q3_K tensors matched")
        for name in selected:
            _, shape, _, _ = seed_tensors[name]
            require(name in source_tensors and name + ".in_sum2" in matrix_tensors,
                    f"missing source or importance tensor: {name}")
            _, shape_ref, kind_ref, _ = source_tensors[name]
            _, mat_shape, mat_kind, _ = matrix_tensors[name + ".in_sum2"]
            require(len(shape) in (2, 3) and shape == shape_ref and kind_ref in (0, 1, 30),
                    f"expected a matching high-precision tensor: {name}")
            require(mat_kind == 0 and mat_shape[0] == shape[0] and
                    math.prod(mat_shape[1:]) == math.prod(shape[2:]), f"invalid importance layout: {name}")
        temp_dir = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        try:
            with ExitStack() as destination:
                weights = {}
                for part in seeds:
                    new = temp_dir / part.name
                    copy_seed(part, new)
                    weights[part] = destination.enter_context(new.open("r+b"))
                for name in selected:
                    part, shape, kind, offset = seed_tensors[name]
                    ref_part, _, ref_kind, ref_offset = source_tensors[name]
                    mat_part, _, _, mat_offset = matrix_tensors[name + ".in_sum2"]
                    columns, rows = shape[:2]
                    blocks_per_row = columns // 256
                    batch_rows = max(1, args.blocks // blocks_per_row)
                    stride, ref_stride = row_size(columns, kind), row_size(columns, ref_kind)
                    errors = [0.0, 0.0]
                    experts_refined = 0
                    for expert in range(math.prod(shape[2:])):
                        raw = read_at(matrices[mat_part], mat_offset + expert * columns * 4, columns * 4)
                        imatrix = np.frombuffer(raw, dtype="<f4")
                        require(np.isfinite(imatrix).all() and (imatrix >= 0).all(),
                                f"invalid importance weights for {name}, expert {expert}")
                        if not imatrix.any():
                            continue
                        experts_refined += 1
                        for start in range(0, rows, batch_rows):
                            count = min(batch_rows, rows - start)
                            index = expert * rows + start
                            raw = read_at(sources[ref_part], ref_offset + index * ref_stride, count * ref_stride)
                            original = reference_rows(raw, ref_kind, count, columns)
                            address = offset + index * stride
                            raw = read_at(seeds[part], address, count * stride)
                            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(count * blocks_per_row, -1)
                            scores = np.broadcast_to(imatrix, (count, columns)).copy()
                            packed, before, after = refine(blocks, original, scores, kind, generator, args.steps, device)
                            require(packed.shape == blocks.shape, "GSQ changed the block layout")
                            weights[part].seek(address)
                            weights[part].write(packed.tobytes())
                            errors[0] += before
                            errors[1] += after
                    stats.append({"name": name, "type": kind, "seed_error": errors[0], "gsq_error": errors[1],
                                  "experts_refined": experts_refined, "experts_total": math.prod(shape[2:])})
                require(any(row["experts_refined"] for row in stats), "no tensor has nonzero importance weights")
            receipt = {
                "schema": 1, "method": "gsq", "seed": args.seed, "steps": args.steps, "device": str(device),
                "reference": [identity(path) for path in sources],
                "gguf_seed": [identity(path) for path in seeds],
                "imatrix": [identity(path) for path in matrices],
                "files": [{"path": part.name, **identity(temp_dir / part.name)} for part in seeds],
                "tensors": stats,
            }
            save_json(temp_dir / "gsq.json", receipt)
            os.rename(temp_dir, output)
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
    return receipt
