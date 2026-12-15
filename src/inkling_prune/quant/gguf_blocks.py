"""Exact differentiable GGML block dequantizer and binary GGUF scale patcher.

Supports all GGML quantization formats used by `LA-Quant` (`Q2_0`, `NVFP4`, `IQ1_S`,
`IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_K`, `Q3_K`,
`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) with exact gradients flowing into super-block FP16
scales `d` (and `dmin` where applicable) while keeping integer payloads frozen.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gguf
import gguf.quants as gq
import numpy as np
import torch

# Ground-truth GGML type table matching llama.cpp b12818 (`ggml-base.dll`):
# type_id -> (name, block_size, type_size_bytes)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}

NAME_TO_TYPE_ID: dict[str, int] = {name: tid for tid, (name, _, _) in GGML_TYPE_INFO.items()}

SUPPORTED_QUANT_TYPES: frozenset[int] = frozenset(
    {
        8,  # Q8_0
        10,  # Q2_K
        11,  # Q3_K
        12,  # Q4_K
        13,  # Q5_K
        14,  # Q6_K
        16,  # IQ2_XXS
        17,  # IQ2_XS
        18,  # IQ3_XXS
        19,  # IQ1_S
        20,  # IQ4_NL
        21,  # IQ3_S
        22,  # IQ2_S
        23,  # IQ4_XS
        29,  # IQ1_M
        40,  # NVFP4
        42,  # Q2_0
    }
)

DUAL_SCALE_TYPES: frozenset[int] = frozenset({10, 12, 13})  # Q2_K, Q4_K, Q5_K

_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

# Per-device lookup table cache for IQ/NVFP4 grids
_LUT_CACHE: dict[tuple[str, torch.device], torch.Tensor] = {}
# Per-(type_id, has_d, has_dmin) torch.compile Triton kernel cache for CUDA dequantization (~40x speedup)
_COMPILED_DEQ_CACHE: dict[tuple[int, bool, bool], Callable[..., torch.Tensor]] = {}


@dataclass(frozen=True)
class GGUFTensorInfo:
    """Header descriptor for a single tensor stored inside a GGUF file."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    n_elements: int
    n_bytes: int
    data_offset: int
    abs_offset: int


@dataclass(frozen=True)
class GGUFFileIndex:
    """Fast parsed tensor index for a GGUF v2/v3 file (handles Q2_0=42 & NVFP4=40)."""

    path: Path
    file_size: int
    version: int
    alignment: int
    data_start: int
    tensors: dict[str, GGUFTensorInfo]


def _read_u64(buf: memoryview, pos: int) -> tuple[int, int]:
    return int(struct.unpack_from("<Q", buf, pos)[0]), pos + 8


def _read_u32(buf: memoryview, pos: int) -> tuple[int, int]:
    return int(struct.unpack_from("<I", buf, pos)[0]), pos + 4


def _read_str(buf: memoryview, pos: int) -> tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    return bytes(buf[pos : pos + n]).decode("utf-8", errors="replace"), pos + n


def _skip_kv_value(
    buf: memoryview, pos: int, vtype: int, *, read_int: bool = False
) -> tuple[Any, int]:
    if vtype == 8:
        n, pos = _read_u64(buf, pos)
        return None, pos + n
    if vtype == 9:
        et, pos = _read_u32(buf, pos)
        n, pos = _read_u64(buf, pos)
        if et in _GGUF_SCALAR_SIZES:
            return None, pos + _GGUF_SCALAR_SIZES[et] * n
        for _ in range(n):
            _, pos = _skip_kv_value(buf, pos, et)
        return None, pos
    size = _GGUF_SCALAR_SIZES[vtype]
    if read_int and vtype in (4, 5, 10, 11):
        fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
        return int(struct.unpack_from(fmt, buf, pos)[0]), pos + size
    return None, pos + size


def index_gguf_file(path: Path | str) -> GGUFFileIndex:
    """Parse a GGUF file header into a `GGUFFileIndex` without loading tensor payloads."""
    p = Path(path)
    file_size = p.stat().st_size
    chunk_size = min(file_size, 32 * 1024 * 1024)
    with p.open("rb") as f:
        raw = f.read(chunk_size)

    buf = memoryview(raw)
    if bytes(buf[:4]) != b"GGUF":
        raise ValueError(f"{p} is not a valid GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    pos = 24
    alignment = int(gguf.GGUF_DEFAULT_ALIGNMENT)

    for _ in range(n_kv):
        if pos + 64 > len(buf) and len(buf) < file_size:
            with p.open("rb") as f:
                raw = f.read(min(file_size, len(raw) * 2))
            buf = memoryview(raw)
        key, pos = _read_str(buf, pos)
        vtype, pos = _read_u32(buf, pos)
        val, pos = _skip_kv_value(buf, pos, vtype, read_int=(key == "general.alignment"))
        if key == "general.alignment" and val is not None:
            alignment = int(val)

    raw_entries: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        if pos + 256 > len(buf) and len(buf) < file_size:
            with p.open("rb") as f:
                raw = f.read(min(file_size, len(raw) * 2))
            buf = memoryview(raw)
        name, pos = _read_str(buf, pos)
        n_dims, pos = _read_u32(buf, pos)
        dims = tuple(int(d) for d in struct.unpack_from(f"<{n_dims}Q", buf, pos))
        pos += 8 * n_dims
        ttype, offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        raw_entries.append((name, dims, int(ttype), int(offset)))

    data_start = ((pos + alignment - 1) // alignment) * alignment
    tensors: dict[str, GGUFTensorInfo] = {}
    for name, dims, ttype, offset in raw_entries:
        n_elem = math.prod(dims) if dims else 0
        if ttype not in GGML_TYPE_INFO:
            raise ValueError(f"Unknown GGML tensor type id {ttype} for tensor {name}")
        tname, blck, tsize = GGML_TYPE_INFO[ttype]
        if n_elem % blck != 0:
            raise ValueError(
                f"Tensor {name} has {n_elem} elements, not divisible by {tname} block size {blck}"
            )
        n_bytes = (n_elem // blck) * tsize
        tensors[name] = GGUFTensorInfo(
            name=name,
            dims=dims,
            type_id=ttype,
            type_name=tname,
            n_elements=n_elem,
            n_bytes=n_bytes,
            data_offset=offset,
            abs_offset=data_start + offset,
        )

    return GGUFFileIndex(
        path=p,
        file_size=file_size,
        version=int(version),
        alignment=alignment,
        data_start=data_start,
        tensors=tensors,
    )


def read_tensor_blocks(
    index: GGUFFileIndex,
    tensor_name: str,
    *,
    max_blocks: int | None = None,
) -> tuple[np.ndarray, GGUFTensorInfo]:
    """Read raw quantized blocks `(n_blocks, type_size)` uint8 from a GGUF file."""
    info = index.tensors[tensor_name]
    _, _, type_size = GGML_TYPE_INFO[info.type_id]
    total_blocks = info.n_bytes // type_size
    n_blocks = total_blocks if max_blocks is None else min(total_blocks, max_blocks)
    n_read = n_blocks * type_size
    with index.path.open("rb") as f:
        f.seek(info.abs_offset)
        raw = f.read(n_read)
    if len(raw) != n_read:
        raise OSError(f"Short read for {tensor_name}: got {len(raw)} != {n_read}")
    arr = np.frombuffer(raw, dtype=np.uint8).copy().reshape(n_blocks, type_size)
    return arr, info


def _get_lut(name: str, device: torch.device) -> torch.Tensor:
    key = (name, device)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached

    if name == "ksigns":
        arr = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8).copy()
        t = torch.from_numpy(arr).to(device=device, dtype=torch.int32)
    elif name == "iq4nl_kvalues":
        t = torch.tensor(gq.IQ4_NL.kvalues, dtype=torch.float32, device=device)
    elif name == "nvfp4_kvalues":
        t = torch.tensor(gq.NVFP4.kvalues, dtype=torch.float32, device=device)
    elif name == "iq2xxs_grid":
        gq.IQ2_XXS.init_grid()
        assert gq.IQ2_XXS.grid is not None
        t = torch.from_numpy(gq.IQ2_XXS.grid.reshape(256, 8).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "iq2xs_grid":
        gq.IQ2_XS.init_grid()
        assert gq.IQ2_XS.grid is not None
        t = torch.from_numpy(gq.IQ2_XS.grid.reshape(512, 8).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "iq2s_grid":
        gq.IQ2_S.init_grid()
        assert gq.IQ2_S.grid is not None
        t = torch.from_numpy(gq.IQ2_S.grid.reshape(1024, 8).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "iq3xxs_grid":
        gq.IQ3_XXS.init_grid()
        assert gq.IQ3_XXS.grid is not None
        t = torch.from_numpy(gq.IQ3_XXS.grid.reshape(256, 4).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "iq3s_grid":
        gq.IQ3_S.init_grid()
        assert gq.IQ3_S.grid is not None
        t = torch.from_numpy(gq.IQ3_S.grid.reshape(512, 4).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "iq1s_grid":
        gq.IQ1_S.init_grid()
        assert gq.IQ1_S.grid is not None
        t = torch.from_numpy(gq.IQ1_S.grid.reshape(2048, 8).copy()).to(
            device=device, dtype=torch.float32
        )
    elif name == "shifts_0_4":
        t = torch.tensor([0, 4], device=device, dtype=torch.int32)
    elif name == "shifts_0_2_4_6":
        t = torch.tensor([0, 2, 4, 6], device=device, dtype=torch.int32)
    elif name == "shifts_0_3_6_9":
        t = torch.tensor([0, 3, 6, 9], device=device, dtype=torch.int32)
    elif name == "shifts_0_7_14_21":
        t = torch.tensor([0, 7, 14, 21], device=device, dtype=torch.int64)
    elif name == "shifts_arange_8":
        t = torch.arange(8, device=device, dtype=torch.int32)
    elif name == "shifts_even_16":
        t = torch.tensor([2 * i for i in range(8)], device=device, dtype=torch.int32)
    elif name == "shifts_12_8_4_0":
        t = torch.tensor([12, 8, 4, 0], device=device, dtype=torch.int32)
    else:
        raise ValueError(f"Unknown LUT: {name}")

    _LUT_CACHE[key] = t
    return t


def _u8_to_fp16_fp32(pair: torch.Tensor) -> torch.Tensor:
    """View contiguous `(..., 2)` uint8 little-endian bytes as float32 via float16."""
    return pair.contiguous().view(torch.float16).squeeze(-1).float()


def _u8_to_u16_i32(raw: torch.Tensor) -> torch.Tensor:
    """Decode little-endian uint16 pairs `(..., 2*k)` uint8 into int32 `(..., k)`."""
    lo = raw[..., 0::2].to(torch.int32)
    hi = raw[..., 1::2].to(torch.int32)
    return lo | (hi << 8)


def _u8_to_u32_i64(raw: torch.Tensor) -> torch.Tensor:
    """Decode little-endian uint32 quads `(..., 4*k)` uint8 into int64 `(..., k)`."""
    b0 = raw[..., 0::4].to(torch.int64)
    b1 = raw[..., 1::4].to(torch.int64)
    b2 = raw[..., 2::4].to(torch.int64)
    b3 = raw[..., 3::4].to(torch.int64)
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)


def _fp32_to_ue4m3_np(x: np.ndarray) -> np.ndarray:
    """Exact float32 -> unsigned E4M3 (FP8 E4M3fn positive range `0x00..0x7E`, max 448.0).

    Unlike `gguf.quants.NVFP4.fp32_to_ue4m3` (which mistakenly clamps all `exp == 15`
    values `256..448` to `0x7E`), this preserves `0x78..0x7E` exactly.
    """
    arr = np.clip(np.asarray(x, dtype=np.float32), 0.0, 448.0)
    bits = arr.view(np.uint32)
    fp32_exp = ((bits >> 23) & 0xFF).astype(np.int32) - 127
    fp32_man = ((bits >> 20) & 0x7).astype(np.int32)
    ue4m3_exp = fp32_exp + 7

    sub_man = np.clip((arr * 512.0 + 0.5).astype(np.int32), 0, 7)
    sub_result = np.where(sub_man >= 1, sub_man, 0).astype(np.uint8)

    round_bit = ((bits >> 19) & 1).astype(np.int32)
    man = fp32_man + round_bit
    exp = ue4m3_exp.copy()
    overflow = man > 7
    man = np.where(overflow, 0, man)
    exp = np.where(overflow, exp + 1, exp)
    saturated = (exp > 15) | ((exp == 15) & (man >= 7))
    normal_result = np.where(saturated, np.uint8(0x7E), ((exp << 3) | man).astype(np.uint8))

    return np.where(
        arr <= 0.0,
        np.uint8(0),
        np.where(ue4m3_exp <= 0, sub_result, normal_result),
    ).astype(np.uint8)


def _ue4m3_to_fp32_torch(x_u8: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch decode of NVFP4 unsigned E4M3 (with 0.5 factor for doubled kvalues)."""
    x = x_u8.to(torch.int32)
    exp = (x >> 3) & 0xF
    man = (x & 0x7).float()
    raw = torch.where(
        exp == 0,
        man * (2.0**-9),
        (1.0 + man / 8.0) * torch.pow(2.0, exp.float() - 7.0),
    )
    zero_mask = (x == 0) | (x == 0x7F)
    return torch.where(zero_mask, torch.zeros_like(raw), raw * 0.5)


def extract_scales(
    raw_blocks: np.ndarray,
    type_id: int,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Extract FP32 shadow copies of super-block scales `(d, dmin)` from packed blocks.

    Args:
        raw_blocks: uint8 array of shape `(n_blocks, type_size)`.
        type_id: GGML type id in `SUPPORTED_QUANT_TYPES`.

    Returns:
        `(d, dmin)` where `d` has shape `(n_blocks,)` (or `(n_blocks, 4)` for `NVFP4`)
        and `dmin` has shape `(n_blocks,)` for `Q2_K`/`Q4_K`/`Q5_K` or `None` otherwise.
    """
    if type_id not in SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported GGML type id {type_id} for scale extraction")
    _, _, type_size = GGML_TYPE_INFO[type_id]
    blocks = np.ascontiguousarray(raw_blocks, dtype=np.uint8).reshape(-1, type_size)
    n_blocks = blocks.shape[0]

    if type_id in (8, 16, 17, 18, 19, 20, 21, 22, 23, 42):
        # d is FP16 at bytes [0:2]
        d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), None
    if type_id == 11:  # Q3_K: d at [108:110]
        d = blocks[:, 108:110].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), None
    if type_id == 14:  # Q6_K: d at [208:210]
        d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), None
    if type_id == 10:  # Q2_K: d at [80:82], dmin at [82:84]
        d = blocks[:, 80:82].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        dmin = blocks[:, 82:84].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), torch.from_numpy(dmin)
    if type_id in (12, 13):  # Q4_K, Q5_K: d at [0:2], dmin at [2:4]
        d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), torch.from_numpy(dmin)
    if type_id == 29:  # IQ1_M: d packed across top 4 bits of 4 uint16s at [48:56]
        scales_u16 = blocks[:, 48:56].copy().view(np.uint16).reshape(n_blocks, 4)
        shifts = np.array([12, 8, 4, 0], dtype=np.uint16).reshape(1, 4)
        nibbles = (scales_u16 & np.uint16(0xF000)) >> shifts
        d_u16 = nibbles[:, 0] | nibbles[:, 1] | nibbles[:, 2] | nibbles[:, 3]
        d = d_u16.view(np.float16).astype(np.float32).reshape(n_blocks)
        return torch.from_numpy(d), None
    if (
        type_id == 40
    ):  # NVFP4: 4 ue4m3 scales at [0:4] (returned in doubled-kvalues units * 2 = raw ue4m3 float)
        d_raw = gq.NVFP4.ue4m3_to_fp32(blocks[:, 0:4]) * 2.0
        return torch.from_numpy(d_raw.astype(np.float32)), None

    raise AssertionError(f"Unhandled supported type id: {type_id}")


def write_scales_to_blocks(
    raw_blocks: np.ndarray,
    type_id: int,
    d: np.ndarray,
    dmin: np.ndarray | None = None,
) -> np.ndarray:
    """Return a copy of `raw_blocks` with ONLY the scale fields updated, leaving payloads untouched."""
    if type_id not in SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported GGML type id {type_id} for scale write-back")
    _, _, type_size = GGML_TYPE_INFO[type_id]
    out = np.ascontiguousarray(raw_blocks, dtype=np.uint8).copy().reshape(-1, type_size)
    n_blocks = out.shape[0]

    if type_id in (8, 16, 17, 18, 19, 20, 21, 22, 23, 42):
        d_u8 = np.asarray(d, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        out[:, 0:2] = d_u8
        return out
    if type_id == 11:  # Q3_K
        d_u8 = np.asarray(d, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        out[:, 108:110] = d_u8
        return out
    if type_id == 14:  # Q6_K
        d_u8 = np.asarray(d, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        out[:, 208:210] = d_u8
        return out
    if type_id == 10:  # Q2_K
        if dmin is None:
            raise ValueError("Q2_K requires both `d` and `dmin`")
        out[:, 80:82] = np.asarray(d, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        out[:, 82:84] = np.asarray(dmin, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        return out
    if type_id in (12, 13):  # Q4_K, Q5_K
        if dmin is None:
            raise ValueError(f"{GGML_TYPE_INFO[type_id][0]} requires both `d` and `dmin`")
        out[:, 0:2] = np.asarray(d, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        out[:, 2:4] = np.asarray(dmin, dtype=np.float16).reshape(n_blocks, 1).view(np.uint8)
        return out
    if type_id == 29:  # IQ1_M
        d_u16 = np.asarray(d, dtype=np.float16).reshape(n_blocks).view(np.uint16)
        scales_u16 = out[:, 48:56].copy().view(np.uint16).reshape(n_blocks, 4)
        scales_low = scales_u16 & np.uint16(0x0FFF)
        n0 = (d_u16 & np.uint16(0x000F)) << np.uint16(12)
        n1 = (d_u16 & np.uint16(0x00F0)) << np.uint16(8)
        n2 = (d_u16 & np.uint16(0x0F00)) << np.uint16(4)
        n3 = d_u16 & np.uint16(0xF000)
        packed = scales_low | np.stack([n0, n1, n2, n3], axis=-1)
        out[:, 48:56] = packed.view(np.uint8).reshape(n_blocks, 8)
        return out
    if type_id == 40:  # NVFP4: 4 ue4m3 bytes at [0:4]
        d_arr = np.asarray(d, dtype=np.float32).reshape(n_blocks, 4)
        out[:, 0:4] = _fp32_to_ue4m3_np(d_arr)
        return out

    raise AssertionError(f"Unhandled supported type id: {type_id}")


def _q4k_scale_min_torch(scales_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 8 6-bit scales and 8 6-bit mins from Q4_K/Q5_K 12-byte scale field."""
    n_blocks = scales_u8.shape[0]
    s = scales_u8.to(torch.int32).reshape(n_blocks, 3, 4)
    d_lo = s[:, 0, :]
    m_lo = s[:, 1, :]
    m_d = s[:, 2, :]
    sc = torch.cat([d_lo & 0x3F, (m_d & 0x0F) | ((d_lo >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m_lo & 0x3F, (m_d >> 4) | ((m_lo >> 2) & 0x30)], dim=-1)
    return sc.float(), mn.float()


def _unpack_ksigns_torch(sign_idx: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Map 7-bit sign indices `(..., 4)` through `ksigns` table into `(..., 4, 8)` in {+1, -1}."""
    ksigns = _get_lut("ksigns", device)
    bits = ksigns[sign_idx.long()]  # (..., 4)
    shifts = _get_lut("shifts_arange_8", device)
    b = (bits.unsqueeze(-1) >> shifts) & 1
    return torch.where(b == 0, 1.0, -1.0)


_ALL_LUT_NAMES: tuple[str, ...] = (
    "ksigns",
    "iq4nl_kvalues",
    "nvfp4_kvalues",
    "iq2xxs_grid",
    "iq2xs_grid",
    "iq2s_grid",
    "iq3xxs_grid",
    "iq3s_grid",
    "iq1s_grid",
    "shifts_0_4",
    "shifts_0_2_4_6",
    "shifts_0_3_6_9",
    "shifts_0_7_14_21",
    "shifts_arange_8",
    "shifts_even_16",
    "shifts_12_8_4_0",
)
_WARMED_LUT_DEVICES: set[torch.device] = set()


def _ensure_luts_on_device(device: torch.device) -> None:
    """Pre-populate all lookup tables on `device` outside torch.compile to prevent Dynamo numpy tracing."""
    if device in _WARMED_LUT_DEVICES:
        return
    for name in _ALL_LUT_NAMES:
        _get_lut(name, device)
    _WARMED_LUT_DEVICES.add(device)


def _get_compiled_dequantizer(
    type_id: int, has_d: bool, has_dmin: bool
) -> Callable[..., torch.Tensor]:
    key = (type_id, has_d, has_dmin)
    cached = _COMPILED_DEQ_CACHE.get(key)
    if cached is not None:
        return cached

    raw_fn: Callable[..., torch.Tensor]
    if not has_d and not has_dmin:

        def _fn0(blocks: torch.Tensor) -> torch.Tensor:
            return _dequantize_blocks_eager(blocks, type_id, d=None, dmin=None)

        raw_fn = _fn0
    elif has_d and not has_dmin:

        def _fn1(blocks: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
            return _dequantize_blocks_eager(blocks, type_id, d=d, dmin=None)

        raw_fn = _fn1
    else:

        def _fn2(blocks: torch.Tensor, d: torch.Tensor, dmin: torch.Tensor) -> torch.Tensor:
            return _dequantize_blocks_eager(blocks, type_id, d=d, dmin=dmin)

        raw_fn = _fn2

    compiled: Callable[..., torch.Tensor]
    try:
        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None and getattr(dynamo_cfg, "cache_size_limit", 8) < 64:
            dynamo_cfg.cache_size_limit = 64
        compiled = torch.compile(raw_fn, dynamic=True)
    except Exception:
        compiled = raw_fn
    _COMPILED_DEQ_CACHE[key] = compiled
    return compiled


def dequantize_blocks_torch(
    raw_blocks: torch.Tensor,
    type_id: int,
    *,
    d: torch.Tensor | None = None,
    dmin: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact differentiable PyTorch dequantization from packed GGML `uint8` blocks.

    When `d` (and `dmin` for `Q2_K`/`Q4_K`/`Q5_K`) are provided as PyTorch tensors with
    `requires_grad=True`, gradients flow cleanly and exactly into the scales with zero STE
    approximation on the super-block scale path. Automatically uses `torch.compile(..., dynamic=True)`
    Triton kernel fusion on CUDA (~40x faster than eager bit-unpacking) unless `LA_QUANT_COMPILE=0`.

    Args:
        raw_blocks: `uint8` tensor of shape `(n_blocks, type_size)` on CPU or CUDA.
        type_id: GGML type id in `SUPPORTED_QUANT_TYPES`.
        d: Optional override super-block scale tensor `(n_blocks,)` (or `(n_blocks, 4)` for NVFP4).
        dmin: Optional override super-block min scale tensor `(n_blocks,)` for `Q2_K`/`Q4_K`/`Q5_K`.

    Returns:
        `float32` tensor of shape `(n_blocks, block_size)`.
    """
    if type_id not in SUPPORTED_QUANT_TYPES:
        raise ValueError(f"Unsupported GGML type id {type_id}")
    if raw_blocks.dtype != torch.uint8:
        raise TypeError(f"raw_blocks must be uint8, got {raw_blocks.dtype}")
    if raw_blocks.is_cuda and os.environ.get("LA_QUANT_COMPILE", "1") != "0":
        _ensure_luts_on_device(raw_blocks.device)
        fn = _get_compiled_dequantizer(type_id, d is not None, dmin is not None)
        if d is None and dmin is None:
            return fn(raw_blocks)
        if d is not None and dmin is None:
            return fn(raw_blocks, d)
        assert d is not None
        assert dmin is not None
        return fn(raw_blocks, d, dmin)
    return _dequantize_blocks_eager(raw_blocks, type_id, d=d, dmin=dmin)


def _dequantize_blocks_eager(
    raw_blocks: torch.Tensor,
    type_id: int,
    *,
    d: torch.Tensor | None = None,
    dmin: torch.Tensor | None = None,
) -> torch.Tensor:
    block_size, type_size = GGML_TYPE_INFO[type_id][1], GGML_TYPE_INFO[type_id][2]
    blocks = raw_blocks.reshape(-1, type_size)
    n_blocks = blocks.shape[0]
    dev = blocks.device

    if type_id == 42:  # Q2_0: bs=64, ts=18 (d[2], qs[16])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs = blocks[:, 2:18].to(torch.int32)
        shifts = _get_lut("shifts_0_2_4_6", dev)
        q = (((qs.unsqueeze(-1) >> shifts) & 3) - 1).reshape(n_blocks, 64).float()
        return scale.unsqueeze(-1) * q

    if type_id == 8:  # Q8_0: bs=32, ts=34 (d[2], qs[32] int8)
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs = blocks[:, 2:34].contiguous().view(torch.int8).float()
        return scale.unsqueeze(-1) * qs

    if type_id == 40:  # NVFP4: bs=64, ts=36 (d_ue4m3[4], qs[32])
        if d is None:
            scale = _ue4m3_to_fp32_torch(blocks[:, 0:4]).reshape(n_blocks, 4, 1)
        else:
            # `d` follows extract_scales convention (raw ue4m3 value, so * 0.5 for doubled kvalues)
            scale = d.reshape(n_blocks, 4, 1) * 0.5
        qs = blocks[:, 4:36].reshape(n_blocks, 4, 8).to(torch.int32)
        lo = qs & 0x0F
        hi = (qs >> 4) & 0x0F
        idx = torch.cat([lo, hi], dim=-1)  # (n_blocks, 4, 16)
        kvals = _get_lut("nvfp4_kvalues", dev)
        vals = kvals[idx.long()]
        return (scale * vals).reshape(n_blocks, 64)

    if type_id == 10:  # Q2_K: bs=256, ts=84 (scales[16], qs[64], d[2], dmin[2])
        scales = blocks[:, 0:16].to(torch.int32)
        qs = blocks[:, 16:80].to(torch.int32)
        scale = _u8_to_fp16_fp32(blocks[:, 80:82]) if d is None else d.reshape(n_blocks)
        smin = _u8_to_fp16_fp32(blocks[:, 82:84]) if dmin is None else dmin.reshape(n_blocks)

        dl = (scale.unsqueeze(-1) * (scales & 0x0F).float()).unsqueeze(-1)
        ml = (smin.unsqueeze(-1) * (scales >> 4).float()).unsqueeze(-1)
        shifts = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).reshape(1, 1, 4, 1)
        q = ((qs.reshape(n_blocks, 2, 1, 32) >> shifts) & 3).reshape(n_blocks, 16, 16).float()
        return (dl * q - ml).reshape(n_blocks, 256)

    if type_id == 11:  # Q3_K: bs=256, ts=110 (hmask[32], qs[64], scales[12], d[2])
        hmask = blocks[:, 0:32].to(torch.int32)
        qs = blocks[:, 32:96].to(torch.int32)
        sc_raw = blocks[:, 96:108].to(torch.int32)
        scale = _u8_to_fp16_fp32(blocks[:, 108:110]) if d is None else d.reshape(n_blocks)

        lsc = (
            sc_raw[:, :8].reshape(n_blocks, 1, 8)
            >> torch.tensor([0, 4], device=dev, dtype=torch.int32).reshape(1, 2, 1)
        ).reshape(n_blocks, 16)
        hsc = (
            sc_raw[:, 8:12].reshape(n_blocks, 1, 4)
            >> torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).reshape(1, 4, 1)
        ).reshape(n_blocks, 16)
        sc = (((lsc & 0x0F) | ((hsc & 0x03) << 4)) - 32).float()
        dl = (scale.unsqueeze(-1) * sc).unsqueeze(-1)

        ql = (
            (
                qs.reshape(n_blocks, 2, 1, 32)
                >> torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).reshape(1, 1, 4, 1)
            )
            & 3
        ).reshape(n_blocks, 16, 16)
        qh = (
            (
                hmask.reshape(n_blocks, 1, 1, 32)
                >> torch.arange(8, device=dev, dtype=torch.int32).reshape(1, 1, 8, 1)
            )
            & 1
        ).reshape(n_blocks, 16, 16)
        q = (ql - ((qh ^ 1) << 2)).float()
        return (dl * q).reshape(n_blocks, 256)

    if type_id == 12:  # Q4_K: bs=256, ts=144 (d[2], dmin[2], scales[12], qs[128])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        smin = _u8_to_fp16_fp32(blocks[:, 2:4]) if dmin is None else dmin.reshape(n_blocks)
        sc, mn = _q4k_scale_min_torch(blocks[:, 4:16])
        qs = blocks[:, 16:144].to(torch.int32)

        dl = (scale.unsqueeze(-1) * sc).unsqueeze(-1)
        dm = (smin.unsqueeze(-1) * mn).unsqueeze(-1)
        shifts = torch.tensor([0, 4], device=dev, dtype=torch.int32).reshape(1, 1, 2, 1)
        q = ((qs.reshape(n_blocks, 4, 1, 32) >> shifts) & 0x0F).reshape(n_blocks, 8, 32).float()
        return (dl * q - dm).reshape(n_blocks, 256)

    if type_id == 13:  # Q5_K: bs=256, ts=176 (d[2], dmin[2], scales[12], qh[32], qs[128])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        smin = _u8_to_fp16_fp32(blocks[:, 2:4]) if dmin is None else dmin.reshape(n_blocks)
        sc, mn = _q4k_scale_min_torch(blocks[:, 4:16])
        qh = blocks[:, 16:48].to(torch.int32)
        qs = blocks[:, 48:176].to(torch.int32)

        dl = (scale.unsqueeze(-1) * sc).unsqueeze(-1)
        dm = (smin.unsqueeze(-1) * mn).unsqueeze(-1)
        ql = (
            (
                qs.reshape(n_blocks, 4, 1, 32)
                >> torch.tensor([0, 4], device=dev, dtype=torch.int32).reshape(1, 1, 2, 1)
            )
            & 0x0F
        ).reshape(n_blocks, 8, 32)
        qhi = (
            (
                qh.reshape(n_blocks, 1, 1, 32)
                >> torch.arange(8, device=dev, dtype=torch.int32).reshape(1, 1, 8, 1)
            )
            & 1
        ).reshape(n_blocks, 8, 32)
        q = (ql | (qhi << 4)).float()
        return (dl * q - dm).reshape(n_blocks, 256)

    if type_id == 14:  # Q6_K: bs=256, ts=210 (ql[128], qh[64], scales[16] int8, d[2])
        ql_b = blocks[:, 0:128].to(torch.int32)
        qh_b = blocks[:, 128:192].to(torch.int32)
        sc = blocks[:, 192:208].contiguous().view(torch.int8).float()
        scale = _u8_to_fp16_fp32(blocks[:, 208:210]) if d is None else d.reshape(n_blocks)
        dl = (scale.unsqueeze(-1) * sc).unsqueeze(-1)

        ql = (
            (
                ql_b.reshape(n_blocks, 2, 1, 64)
                >> torch.tensor([0, 4], device=dev, dtype=torch.int32).reshape(1, 1, 2, 1)
            )
            & 0x0F
        ).reshape(n_blocks, 8, 32)
        qh = (
            (
                qh_b.reshape(n_blocks, 2, 1, 32)
                >> torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).reshape(1, 1, 4, 1)
            )
            & 0x03
        ).reshape(n_blocks, 8, 32)
        q = ((ql | (qh << 4)) - 32).reshape(n_blocks, 16, 16).float()
        return (dl * q).reshape(n_blocks, 256)

    if type_id == 20:  # IQ4_NL: bs=32, ts=18 (d[2], qs[16])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs = blocks[:, 2:18].to(torch.int32)
        q_idx = ((qs.unsqueeze(1) >> _get_lut("shifts_0_4", dev).reshape(1, 2, 1)) & 0x0F).reshape(
            n_blocks, 32
        )
        kvals = _get_lut("iq4nl_kvalues", dev)
        return scale.unsqueeze(-1) * kvals[q_idx.long()]

    if type_id == 23:  # IQ4_XS: bs=256, ts=136 (d[2], scales_h[2], scales_l[4], qs[128])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        scales_h = _u8_to_u16_i32(blocks[:, 2:4]).reshape(n_blocks, 1)
        scales_l = blocks[:, 4:8].to(torch.int32)
        qs = blocks[:, 8:136].to(torch.int32)

        sl = ((scales_l.unsqueeze(-1) >> _get_lut("shifts_0_4", dev)) & 0x0F).reshape(n_blocks, 8)
        sh = ((scales_h >> _get_lut("shifts_even_16", dev)) & 0x03).reshape(n_blocks, 8)
        sc = ((sl | (sh << 4)) - 32).float()
        dl = (scale.unsqueeze(-1) * sc).unsqueeze(-1)  # (n_blocks, 8, 1)

        q_idx = (
            (qs.reshape(n_blocks, 8, 1, 16) >> _get_lut("shifts_0_4", dev).reshape(1, 1, 2, 1))
            & 0x0F
        ).reshape(n_blocks, 8, 32)
        kvals = _get_lut("iq4nl_kvalues", dev)
        vals = kvals[q_idx.long()]
        return (dl * vals).reshape(n_blocks, 256)

    if type_id == 16:  # IQ2_XXS: bs=256, ts=66 (d[2], qs[64])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_u32 = _u8_to_u32_i64(blocks[:, 2:66]).reshape(n_blocks, 8, 2)
        db = (scale.unsqueeze(-1) * (0.5 + ((qs_u32[..., 1] >> 28) & 0x0F).float()) * 0.25).reshape(
            n_blocks, 8, 1, 1
        )

        sign_shifts = _get_lut("shifts_0_7_14_21", dev)
        sign_idx = (qs_u32[..., 1].unsqueeze(-1) >> sign_shifts) & 0x7F  # (n_blocks, 8, 4)
        signs = _unpack_ksigns_torch(sign_idx, dev)  # (n_blocks, 8, 4, 8)

        grid_idx = (
            blocks[:, 2:66].reshape(n_blocks, 8, 8)[:, :, :4].long()
        )  # lower 4 bytes of each 8-byte group
        grid = _get_lut("iq2xxs_grid", dev)[grid_idx]  # (n_blocks, 8, 4, 8)
        return (db * grid * signs).reshape(n_blocks, 256)

    if type_id == 17:  # IQ2_XS: bs=256, ts=74 (d[2], qs[64], scales[8])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_u16 = _u8_to_u16_i32(blocks[:, 2:66])  # (n_blocks, 32)
        sc_u8 = blocks[:, 66:74].to(torch.int32)
        sc = ((sc_u8.unsqueeze(-1) >> _get_lut("shifts_0_4", dev)) & 0x0F).reshape(n_blocks, 16)
        db = (scale.unsqueeze(-1) * (0.5 + sc.float()) * 0.25).reshape(n_blocks, 16, 1, 1)

        signs = _unpack_ksigns_torch((qs_u16 >> 9) & 0x7F, dev).reshape(n_blocks, 16, 2, 8)
        grid = _get_lut("iq2xs_grid", dev)[(qs_u16 & 511).long()].reshape(n_blocks, 16, 2, 8)
        return (db * grid * signs).reshape(n_blocks, 256)

    if type_id == 22:  # IQ2_S: bs=256, ts=82 (d[2], qs[32], signs[32], qh[8], scales[8])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_b = blocks[:, 2:34].to(torch.int32)
        signs_b = blocks[:, 34:66].to(torch.int32)
        qh_b = blocks[:, 66:74].to(torch.int32)
        sc_b = blocks[:, 74:82].to(torch.int32)

        sc = ((sc_b.unsqueeze(-1) >> _get_lut("shifts_0_4", dev)) & 0x0F).reshape(n_blocks, 16)
        db = (scale.unsqueeze(-1) * (0.5 + sc.float()) * 0.25).reshape(n_blocks, 16, 1, 1)

        bit_shifts = _get_lut("shifts_arange_8", dev)
        sb = (signs_b.unsqueeze(-1) >> bit_shifts) & 1
        signs = torch.where(sb == 0, 1.0, -1.0).reshape(n_blocks, 16, 2, 8)

        qh_s = ((qh_b.unsqueeze(-1) >> _get_lut("shifts_0_2_4_6", dev)) & 3).reshape(n_blocks, 32)
        grid_idx = (qs_b | (qh_s << 8)).long()
        grid = _get_lut("iq2s_grid", dev)[grid_idx].reshape(n_blocks, 16, 2, 8)
        return (db * grid * signs).reshape(n_blocks, 256)

    if type_id == 18:  # IQ3_XXS: bs=256, ts=98 (d[2], qs[64], scales[32])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_b = blocks[:, 2:66].long()
        sc_u32 = _u8_to_u32_i64(blocks[:, 66:98])  # (n_blocks, 8)
        db = (scale.unsqueeze(-1) * (0.5 + ((sc_u32 >> 28) & 0x0F).float()) * 0.5).reshape(
            n_blocks, 8, 1, 1
        )

        sign_shifts = _get_lut("shifts_0_7_14_21", dev)
        sign_idx = (sc_u32.unsqueeze(-1) >> sign_shifts) & 0x7F  # (n_blocks, 8, 4)
        signs = _unpack_ksigns_torch(sign_idx, dev)  # (n_blocks, 8, 4, 8)

        grid = _get_lut("iq3xxs_grid", dev)[qs_b].reshape(n_blocks, 8, 4, 8)
        return (db * grid * signs).reshape(n_blocks, 256)

    if type_id == 21:  # IQ3_S: bs=256, ts=110 (d[2], qs[64], qh[8], signs[32], scales[4])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_b = blocks[:, 2:66].to(torch.int32)
        qh_b = blocks[:, 66:74].to(torch.int32)
        signs_b = blocks[:, 74:106].to(torch.int32)
        sc_b = blocks[:, 106:110].to(torch.int32)

        sc = ((sc_b.unsqueeze(-1) >> _get_lut("shifts_0_4", dev)) & 0x0F).reshape(n_blocks, 8)
        db = (scale.unsqueeze(-1) * (1.0 + 2.0 * sc.float())).reshape(n_blocks, 8, 1, 1)

        bit_shifts = _get_lut("shifts_arange_8", dev)
        sb = (signs_b.unsqueeze(-1) >> bit_shifts) & 1
        signs = torch.where(sb == 0, 1.0, -1.0).reshape(n_blocks, 8, 4, 8)

        qh_bits = ((qh_b.unsqueeze(-1) >> bit_shifts) & 1).reshape(n_blocks, 64)
        grid_idx = (qs_b | (qh_bits << 8)).long()
        grid = _get_lut("iq3s_grid", dev)[grid_idx].reshape(n_blocks, 8, 4, 8)
        return (db * grid * signs).reshape(n_blocks, 256)

    if type_id == 19:  # IQ1_S: bs=256, ts=50 (d[2], qs[32], qh[16])
        scale = _u8_to_fp16_fp32(blocks[:, 0:2]) if d is None else d.reshape(n_blocks)
        qs_b = blocks[:, 2:34].to(torch.int32)
        qh_u16 = _u8_to_u16_i32(blocks[:, 34:50])  # (n_blocks, 8)

        dl = (scale.unsqueeze(-1) * (2.0 * ((qh_u16 >> 12) & 7).float() + 1.0)).reshape(
            n_blocks, 8, 1, 1
        )
        delta = torch.where((qh_u16 & 0x8000) == 0, 0.125, -0.125).reshape(n_blocks, 8, 1, 1)

        qh_s = ((qh_u16.unsqueeze(-1) >> _get_lut("shifts_0_3_6_9", dev)) & 7).reshape(n_blocks, 32)
        grid_idx = (qs_b | (qh_s << 8)).long()
        grid = _get_lut("iq1s_grid", dev)[grid_idx].reshape(n_blocks, 8, 4, 8)
        return (dl * (grid + delta)).reshape(n_blocks, 256)

    if type_id == 29:  # IQ1_M: bs=256, ts=56 (qs[32], qh[16], scales[8])
        qs_b = blocks[:, 0:32].to(torch.int32)
        qh_b = blocks[:, 32:48].to(torch.int32)
        sc_u16 = _u8_to_u16_i32(blocks[:, 48:56])  # (n_blocks, 4)

        if d is None:
            shifts = _get_lut("shifts_12_8_4_0", dev)
            nib = (sc_u16 & 0xF000) >> shifts
            d_u16 = (nib[:, 0] | nib[:, 1] | nib[:, 2] | nib[:, 3]).to(torch.int16)
            scale = d_u16.contiguous().view(torch.float16).float()
        else:
            scale = d.reshape(n_blocks)

        sc_3bit = ((sc_u16.unsqueeze(-1) >> _get_lut("shifts_0_3_6_9", dev)) & 7).reshape(
            n_blocks, 16
        )
        dl = (scale.unsqueeze(-1) * (2.0 * sc_3bit.float() + 1.0)).reshape(n_blocks, 8, 2, 1, 1)

        qh_nib = qh_b.unsqueeze(-1) >> _get_lut("shifts_0_4", dev)  # (n_blocks, 16, 2)
        grid_idx = (qs_b | ((qh_nib & 7).reshape(n_blocks, 32) << 8)).long()
        delta = torch.where((qh_nib & 8) == 0, 0.125, -0.125).reshape(n_blocks, 8, 2, 2, 1)
        grid = _get_lut("iq1s_grid", dev)[grid_idx].reshape(n_blocks, 8, 2, 2, 8)
        return (dl * (grid + delta)).reshape(n_blocks, 256)

    raise AssertionError(f"Unhandled GGML type id {type_id} (block_size={block_size})")


def patch_gguf_scales(
    src_gguf: Path | str,
    dst_gguf: Path | str,
    updated_scales: dict[str, tuple[np.ndarray, np.ndarray | None]],
    *,
    updated_f32_tensors: dict[str, np.ndarray] | None = None,
    expected_match_count: int | None = None,
) -> dict[str, Any]:
    """Patch only the scale fields (and optional F32 tensors) inside a GGUF file.

    Copies `src_gguf -> dst_gguf` (unless identical), then seeks directly to each target
    tensor's byte offset and writes updated scale bytes while leaving headers, metadata,
    alignment, and integer payload codes 100% untouched.

    Raises `AssertionError` / `KeyError` if any requested tensor is missing or if
    `expected_match_count` is violated (never silently skips a mismatched tensor name).
    """
    src = Path(src_gguf)
    dst = Path(dst_gguf)
    idx = index_gguf_file(src)

    # Validate ALL requested tensor names BEFORE touching disk
    missing_q = [name for name in updated_scales if name not in idx.tensors]
    missing_f32 = [name for name in (updated_f32_tensors or {}) if name not in idx.tensors]
    if missing_q or missing_f32:
        raise KeyError(
            f"Requested tensor(s) not found in {src.name}: quant={missing_q}, f32={missing_f32}"
        )

    matched_count = len(updated_scales) + len(updated_f32_tensors or {})
    if expected_match_count is not None:
        assert matched_count == expected_match_count, (
            f"Scale patch matched {matched_count} tensors != expected {expected_match_count}"
        )

    if src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    patched_summary: dict[str, Any] = {}
    with dst.open("r+b") as f:
        for name, (d_new, dmin_new) in updated_scales.items():
            info = idx.tensors[name]
            _, _, type_size = GGML_TYPE_INFO[info.type_id]
            f.seek(info.abs_offset)
            raw = f.read(info.n_bytes)
            if len(raw) != info.n_bytes:
                raise OSError(f"Short read on {name}: {len(raw)} != {info.n_bytes}")
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, type_size)
            old_d, old_dmin = extract_scales(blocks, info.type_id)
            patched = write_scales_to_blocks(blocks, info.type_id, d_new, dmin_new)
            patched_bytes = patched.tobytes()
            assert len(patched_bytes) == info.n_bytes
            f.seek(info.abs_offset)
            f.write(patched_bytes)

            new_d_np = np.asarray(d_new, dtype=np.float32).reshape(-1)
            old_d_np = old_d.numpy().reshape(-1)
            rel_delta = float(np.mean(np.abs(new_d_np - old_d_np) / (np.abs(old_d_np) + 1e-8)))
            patched_summary[name] = {
                "type": info.type_name,
                "n_blocks": int(blocks.shape[0]),
                "mean_rel_d_delta": round(rel_delta, 6),
                "has_dmin": old_dmin is not None,
            }

        for name, arr in (updated_f32_tensors or {}).items():
            info = idx.tensors[name]
            if info.type_id != 0:
                raise ValueError(
                    f"Expected F32 tensor for {name}, found {info.type_name} (id={info.type_id})"
                )
            arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
            raw_bytes = arr_f32.tobytes()
            if len(raw_bytes) != info.n_bytes:
                raise ValueError(
                    f"Byte size mismatch for F32 tensor {name}: {len(raw_bytes)} != {info.n_bytes}"
                )
            f.seek(info.abs_offset)
            f.write(raw_bytes)
            patched_summary[name] = {
                "type": "F32",
                "n_elements": info.n_elements,
                "n_bytes": info.n_bytes,
            }

    return {
        "src": str(src),
        "dst": str(dst),
        "matched_count": matched_count,
        "tensors": patched_summary,
    }


@torch.no_grad()
def quantize_q2_0_signed_4level(
    w_fp32: torch.Tensor,
    *,
    importance: torch.Tensor | None = None,
    n_iters: int = 5,
    chunk_blocks: int = 65536,
    scale_boost: float = 1.0,
) -> np.ndarray:
    """Imatrix-weighted MSE-optimal signed 4-level `Q2_0` quantizer (`type_id=42`, 18 B/block).

    Mainline `llama-quantize b12818`'s `quantize_row_q2_0` forces unsigned `d > 0` and
    never emits `q = 3` (collapsing `Q2_0` into degenerate ternary with ~78% zeros and
    cosine ~0.685). `ggml`'s `Q2_0` dequantizer computes `w = d * (q - 1)` for
    `q in {0, 1, 2, 3}` with an arbitrary signed FP16 `d`, supporting both
    `{-d, 0, +d, +2d}` and `{+d, 0, -d, -2d}`. When `importance` is supplied (same shape
    as `w_fp32` or broadcastable along non-inner dims), solves exact importance-weighted
    alternating least-squares over both signs and 4 initial scale multipliers, then snaps
    `d` to exact IEEE-754 FP16 and re-projects `q`.
    """
    if w_fp32.numel() % 64 != 0:
        raise ValueError(f"Q2_0 requires numel divisible by 64, got {w_fp32.numel()}")
    orig_blocks = w_fp32.reshape(-1, 64)
    n_blocks = int(orig_blocks.shape[0])
    out = np.empty((n_blocks, 18), dtype=np.uint8)
    dev = orig_blocks.device

    imp_blocks: torch.Tensor | None = None
    if importance is not None:
        imp_t = importance.to(device=dev, dtype=torch.float32)
        if imp_t.shape != w_fp32.shape:
            imp_t = imp_t.expand_as(w_fp32)
        imp_blocks = imp_t.reshape(-1, 64)

    for start in range(0, n_blocks, chunk_blocks):
        x = orig_blocks[start : start + chunk_blocks].float()  # (C, 64)
        c_len = int(x.shape[0])
        best_err = torch.full((c_len,), float("inf"), device=dev, dtype=torch.float32)
        best_d = torch.zeros((c_len,), device=dev, dtype=torch.float32)
        best_q = torch.ones((c_len, 64), device=dev, dtype=torch.int32)

        if imp_blocks is not None:
            w = imp_blocks[start : start + chunk_blocks].float()
            w = w / w.mean(dim=-1, keepdim=True).clamp_min(1e-12)
            w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            rms = ((w * x.pow(2)).sum(dim=-1, keepdim=True) / w_sum).sqrt().clamp_min(1e-8)
        else:
            w = None
            rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)

        for sign in (1.0, -1.0):
            for mult in (0.75, 0.95, 1.15, 1.40):
                d = sign * mult * rms
                for _ in range(n_iters):
                    q = torch.round(x / d).clamp(-1.0, 2.0)
                    if w is not None:
                        denom = (w * q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        d_new = (w * x * q).sum(dim=-1, keepdim=True) / denom
                    else:
                        denom = (q * q).sum(dim=-1, keepdim=True).clamp_min(1.0)
                        d_new = (x * q).sum(dim=-1, keepdim=True) / denom
                    d = torch.where(d_new.abs() > 1e-8, d_new, d)
                d_f16 = d.half().float()
                safe_d = torch.where(d_f16.abs() > 1e-8, d_f16, torch.ones_like(d_f16))
                q_final = torch.where(
                    d_f16.abs() > 1e-8,
                    torch.round(x / safe_d).clamp(-1.0, 2.0),
                    torch.zeros_like(x),
                )
                sq_err = (x - d_f16 * q_final).pow(2)
                err = (w * sq_err).sum(dim=-1) if w is not None else sq_err.sum(dim=-1)
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_d = torch.where(better, d_f16.squeeze(-1), best_d)
                best_q = torch.where(better.unsqueeze(-1), (q_final + 1.0).to(torch.int32), best_q)

        if scale_boost != 1.0:
            d_boost = (best_d * scale_boost).half().float().unsqueeze(-1)
            safe_db = torch.where(d_boost.abs() > 1e-8, d_boost, torch.ones_like(d_boost))
            q_boost = torch.where(
                d_boost.abs() > 1e-8,
                torch.round(x / safe_db).clamp(-1.0, 2.0),
                torch.zeros_like(x),
            )
            best_d = d_boost.squeeze(-1)
            best_q = (q_boost + 1.0).to(torch.int32)

        # Pack (d_fp16[2], qs[16]) matching ggml block_q2_0 layout
        d_u8 = best_d.detach().cpu().numpy().astype(np.float16).reshape(-1, 1).view(np.uint8)
        q4 = best_q.reshape(-1, 16, 4).to(torch.uint8)
        qs = (q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)).cpu().numpy()
        out[start : start + c_len, 0:2] = d_u8
        out[start : start + c_len, 2:18] = qs

    return out


def _read_unscaled_tensor_fp32(
    idx: GGUFFileIndex,
    tensor_name: str,
    *,
    device: str = "cpu",
) -> torch.Tensor:
    """Read a GGUF tensor into float32 WITHOUT multiplying by any sibling `.scale` tensor."""
    info = idx.tensors[tensor_name]
    pt_shape = tuple(reversed(info.dims))
    if info.type_id in (0, 1, 30):
        with idx.path.open("rb") as f:
            f.seek(info.abs_offset)
            raw = f.read(info.n_bytes)
        if len(raw) != info.n_bytes:
            raise OSError(f"Short read on {tensor_name}: {len(raw)} != {info.n_bytes}")
        if info.type_id == 0:
            t = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(pt_shape))
        elif info.type_id == 1:
            t = torch.from_numpy(
                np.frombuffer(raw, dtype=np.float16).copy().reshape(pt_shape)
            ).float()
        else:
            t = (
                torch.from_numpy(np.frombuffer(raw, dtype=np.uint16).copy().reshape(pt_shape))
                .view(torch.bfloat16)
                .float()
            )
        return t.to(device=device, dtype=torch.float32)

    blocks_np, blk_info = read_tensor_blocks(idx, tensor_name)
    blocks_t = torch.from_numpy(blocks_np).to(device=device)
    return dequantize_blocks_torch(blocks_t, blk_info.type_id).reshape(pt_shape).float()


@torch.no_grad()
def upgrade_q2_0_tensors_in_gguf(
    target_gguf: Path | str,
    base_auto_gguf: Path | str,
    *,
    imatrix_path: Path | str | None = None,
    device: str | None = None,
    n_iters: int = 5,
    min_cosine: float = 0.88,
    imatrix_reg: float = 0.05,
    scale_boost: float = 1.0,
) -> dict[str, Any]:
    """Re-quantize every `Q2_0` tensor in `target_gguf` using imatrix-weighted signed 4-level `Q2_0`.

    Preserves exact `.scale` semantics: if `<base>.scale` exists in both `base_auto_gguf`
    and `target_gguf` (as on `blk.0..19.ffn_down_exps` from upstream `NVFP4`), quantizes
    the raw unscaled weights (adjusted by `base_scale / target_scale` if they differ) so
    the FP16 `Q2_0` block scale stays well-conditioned and is not double-scaled at runtime.
    When `imatrix_path` is provided, weights each channel by `in_sum2 / counts + reg * mean`
    for outlier-preserving activation-weighted quantization.
    """
    target_path = Path(target_gguf)
    base_path = Path(base_auto_gguf)
    idx_tgt = index_gguf_file(target_path)
    idx_base = index_gguf_file(base_path)
    idx_im = index_gguf_file(Path(imatrix_path)) if imatrix_path is not None else None
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    q2_names = [name for name, info in sorted(idx_tgt.tensors.items()) if info.type_id == 42]
    report: dict[str, Any] = {}
    if not q2_names:
        return {"upgraded_count": 0, "tensors": report}

    with target_path.open("r+b") as f:
        for name in q2_names:
            tgt_info = idx_tgt.tensors[name]
            w_raw = _read_unscaled_tensor_fp32(idx_base, name, device=dev)

            scale_name = f"{name[:-7]}.scale" if name.endswith(".weight") else ""
            has_base_scale = bool(scale_name and scale_name in idx_base.tensors)
            has_tgt_scale = bool(scale_name and scale_name in idx_tgt.tensors)
            if has_base_scale and not has_tgt_scale:
                s_base = _read_unscaled_tensor_fp32(idx_base, scale_name, device=dev)
                while s_base.ndim < w_raw.ndim:
                    s_base = s_base.unsqueeze(-1)
                w_raw = w_raw * s_base
            elif has_base_scale and has_tgt_scale:
                s_base = _read_unscaled_tensor_fp32(idx_base, scale_name, device=dev)
                s_tgt = _read_unscaled_tensor_fp32(idx_tgt, scale_name, device=dev)
                if not torch.allclose(s_base, s_tgt, rtol=1e-5, atol=1e-8):
                    ratio = s_base / s_tgt.clamp_min(1e-12)
                    while ratio.ndim < w_raw.ndim:
                        ratio = ratio.unsqueeze(-1)
                    w_raw = w_raw * ratio

            imp_t: torch.Tensor | None = None
            im_s2_key = f"{name}.in_sum2"
            im_cnt_key = f"{name}.counts"
            if idx_im is not None and im_s2_key in idx_im.tensors:
                s2 = _read_unscaled_tensor_fp32(idx_im, im_s2_key, device=dev)
                if im_cnt_key in idx_im.tensors:
                    cnt = _read_unscaled_tensor_fp32(idx_im, im_cnt_key, device=dev).clamp_min(1.0)
                    imp_in = s2 / cnt
                else:
                    imp_in = s2
                imp_in = imp_in + imatrix_reg * imp_in.mean(dim=-1, keepdim=True)
                if w_raw.ndim == 3 and imp_in.ndim == 2:
                    imp_t = imp_in.unsqueeze(1)
                elif w_raw.ndim == 2 and imp_in.ndim == 1:
                    imp_t = imp_in.unsqueeze(0)
                else:
                    imp_t = imp_in

            q_blocks = quantize_q2_0_signed_4level(
                w_raw, importance=imp_t, n_iters=n_iters, scale_boost=scale_boost
            )
            raw_bytes = q_blocks.tobytes()
            if len(raw_bytes) != tgt_info.n_bytes:
                raise ValueError(
                    f"Q2_0 byte size mismatch on {name}: {len(raw_bytes)} != {tgt_info.n_bytes}"
                )

            # Verify reconstruction quality on a strided sample before writing
            w_deq = dequantize_blocks_torch(torch.from_numpy(q_blocks).to(dev), 42).reshape_as(
                w_raw
            )
            step = max(1, w_raw.numel() // 131072)
            r_s = w_raw.reshape(-1)[::step]
            d_s = w_deq.reshape(-1)[::step]
            cos = float(
                torch.nn.functional.cosine_similarity(
                    d_s.unsqueeze(0), r_s.unsqueeze(0), dim=-1
                ).item()
            )
            if cos < min_cosine:
                raise AssertionError(
                    f"Signed 4-level Q2_0 cosine {cos:.4f} < {min_cosine:.2f} on {name}"
                )

            f.seek(tgt_info.abs_offset)
            f.write(raw_bytes)
            report[name] = {
                "n_blocks": int(q_blocks.shape[0]),
                "cosine": round(cos, 5),
                "has_shared_scale": bool(has_base_scale and has_tgt_scale),
                "imatrix_weighted": imp_t is not None,
            }
            del w_raw, w_deq, imp_t

    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"upgraded_count": len(q2_names), "tensors": report}


@torch.no_grad()
def regularize_imatrix_gguf(
    src_imatrix: Path | str,
    dst_imatrix: Path | str,
    *,
    prior_count: float = 2000.0,
    ffn_down_mad_cap: float = 5.0,
) -> dict[str, Any]:
    """Apply Empirical-Bayes shrinkage & outlier winsorization to 3D MoE entries in an imatrix GGUF.

    Rarely routed MoE experts (e.g., 40-500 tokens in a 618-chunk calibration pass) suffer from
    high-variance channel spikes in `in_sum2 / counts`, degrading `IQ1`/`IQ2`/`Q2_0` block scales.
    Shrinking each expert's per-channel second moment toward the pooled layer mean
    `h_pool = sum_e(in_sum2_e) / sum_e(counts_e)` with prior pseudo-count `prior_count`
    stabilizes rare experts without altering well-covered experts or 2D attention tensors.
    """
    src_path = Path(src_imatrix)
    dst_path = Path(dst_imatrix)
    if src_path.resolve() != dst_path.resolve():
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

    idx = index_gguf_file(dst_path)
    n_shrunk = 0
    n_capped = 0

    with dst_path.open("r+b") as f:
        for s2_name, s2_info in sorted(idx.tensors.items()):
            if not s2_name.endswith(".in_sum2") or s2_info.type_id != 0:
                continue
            # Only regularize 3D MoE expert imatrix tensors: dims=(n_in, n_experts) -> pt_shape=(E, n_in)
            if len(s2_info.dims) != 2 or s2_info.dims[1] <= 1:
                continue
            base = s2_name[: -len(".in_sum2")]
            cnt_name = f"{base}.counts"
            if cnt_name not in idx.tensors:
                continue

            s2 = _read_unscaled_tensor_fp32(idx, s2_name, device="cpu")
            cnt = _read_unscaled_tensor_fp32(idx, cnt_name, device="cpu")
            if s2.ndim != 2 or cnt.numel() != s2.shape[0]:
                continue
            cnt_col = cnt.reshape(s2.shape[0], 1).clamp_min(1.0)
            tot_cnt = float(cnt_col.sum().item())
            if tot_cnt <= 0.0:
                continue

            h_pool = s2.sum(dim=0, keepdim=True) / tot_cnt
            h_reg = (s2 + prior_count * h_pool) / (cnt_col + prior_count)

            if ffn_down_mad_cap > 0.0 and "ffn_down" in base:
                log_h = h_reg.clamp_min(1e-12).log()
                med = log_h.median(dim=-1, keepdim=True).values
                mad = (log_h - med).abs().median(dim=-1, keepdim=True).values.clamp_min(1e-4)
                cap = (med + ffn_down_mad_cap * 1.4826 * mad).exp()
                clipped = (h_reg > cap).any().item()
                h_reg = h_reg.minimum(cap)
                if clipped:
                    n_capped += 1

            new_s2 = (h_reg * cnt_col).numpy().astype(np.float32, copy=False)
            raw_bytes = np.ascontiguousarray(new_s2).tobytes()
            if len(raw_bytes) != s2_info.n_bytes:
                raise ValueError(
                    f"Imatrix byte size mismatch on {s2_name}: {len(raw_bytes)} != {s2_info.n_bytes}"
                )
            f.seek(s2_info.abs_offset)
            f.write(raw_bytes)
            n_shrunk += 1

    return {
        "src": str(src_path),
        "dst": str(dst_path),
        "prior_count": prior_count,
        "ffn_down_mad_cap": ffn_down_mad_cap,
        "regularized_moe_tensors": n_shrunk,
        "capped_ffn_down_tensors": n_capped,
    }
