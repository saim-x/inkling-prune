"""Phase 0 GGUF Forensics: compare per-tensor GGML quant types, byte sizes, and bpw.

Supports all GGML types up through llama.cpp b12818+ (including `NVFP4=40`, `Q1_0=41`,
`Q2_0=42`, `F8_E4M3=43` which newer GGUFs use before PyPI `gguf` adds their enum values).

Usage:
    python scripts/inspect_gguf_layout.py \
        --model unsloth_ud_iq2_xxs=D:/projects/inkling-prune/.cache/models/unsloth-Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf \
        --model ora_2.6bpw=D:/projects/inkling-prune/.cache/models/ora/Inkling-2-Mini-Ora-2.6bpw.gguf \
        --model ora_2.4bpw=D:/projects/inkling-prune/.cache/models/ora/Inkling-2-Mini-Ora-2.4bpw.gguf \
        --output results/v200/gguf_forensics.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gguf
import numpy as np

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

# Scalar GGUF metadata value byte widths (GGUFValueType)
_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,  # UINT8
    1: 1,  # INT8
    2: 2,  # UINT16
    3: 2,  # INT16
    4: 4,  # UINT32
    5: 4,  # INT32
    6: 4,  # FLOAT32
    7: 1,  # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")


@dataclass(frozen=True)
class TensorEntry:
    """Metadata for a single tensor in a GGUF file."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    n_elements: int
    n_bytes: int
    data_offset: int  # relative to tensor data section start
    abs_offset: int  # absolute file byte offset

    @property
    def bpw(self) -> float:
        return (self.n_bytes * 8.0 / self.n_elements) if self.n_elements else 0.0


@dataclass(frozen=True)
class GGUFHeaderSummary:
    """Parsed GGUF file header & tensor directory."""

    path: Path
    file_size: int
    version: int
    alignment: int
    data_start: int
    metadata: dict[str, Any]
    tensors: list[TensorEntry]


def _read_u64(buf: memoryview, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_u32(buf: memoryview, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_str(buf: memoryview, pos: int) -> tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    s = bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


def _read_scalar(buf: memoryview, pos: int, vtype: int) -> tuple[Any, int]:
    fmt_map = {
        0: "<B",
        1: "<b",
        2: "<H",
        3: "<h",
        4: "<I",
        5: "<i",
        6: "<f",
        7: "<?",
        10: "<Q",
        11: "<q",
        12: "<d",
    }
    fmt = fmt_map[vtype]
    return struct.unpack_from(fmt, buf, pos)[0], pos + _GGUF_SCALAR_SIZES[vtype]


def _skip_or_read_val(
    buf: memoryview, pos: int, vtype: int, *, read_small: bool
) -> tuple[Any, int]:
    if vtype == 8:  # STRING
        n, pos = _read_u64(buf, pos)
        val = (
            bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
            if (read_small and n <= 256)
            else f"<str len={n}>"
        )
        return val, pos + n
    if vtype == 9:  # ARRAY
        et, pos = _read_u32(buf, pos)
        n, pos = _read_u64(buf, pos)
        if et in _GGUF_SCALAR_SIZES:
            return f"<array type={et} len={n}>", pos + _GGUF_SCALAR_SIZES[et] * n
        for _ in range(n):
            _, pos = _skip_or_read_val(buf, pos, et, read_small=False)
        return f"<array type={et} len={n}>", pos
    return _read_scalar(buf, pos, vtype)


def read_gguf_header(path: Path) -> GGUFHeaderSummary:
    """Fast binary parser for GGUF v2/v3 headers that handles all llama.cpp b12818+ types."""
    file_size = path.stat().st_size
    # Read header progressively (tokenizer vocab is usually ~4-16 MiB)
    chunk_size = min(file_size, 32 * 1024 * 1024)
    with path.open("rb") as f:
        raw = f.read(chunk_size)

    buf = memoryview(raw)
    magic = bytes(buf[0:4])
    if magic != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    pos = 24

    metadata: dict[str, Any] = {}
    for _ in range(n_kv):
        if pos + 16 > len(buf):
            # Expand buffer if header exceeds 32 MiB
            with path.open("rb") as f:
                raw = f.read(min(file_size, len(raw) * 2))
            buf = memoryview(raw)
        key, pos = _read_str(buf, pos)
        vtype, pos = _read_u32(buf, pos)
        keep = not key.startswith("tokenizer.ggml.")
        val, pos = _skip_or_read_val(buf, pos, vtype, read_small=keep)
        if keep:
            metadata[key] = val

    alignment = int(metadata.get("general.alignment", gguf.GGUF_DEFAULT_ALIGNMENT))

    raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        if pos + 256 > len(buf) and len(buf) < file_size:
            with path.open("rb") as f:
                raw = f.read(min(file_size, len(raw) * 2))
            buf = memoryview(raw)
        name, pos = _read_str(buf, pos)
        n_dims, pos = _read_u32(buf, pos)
        dims = struct.unpack_from(f"<{n_dims}Q", buf, pos)
        pos += 8 * n_dims
        ttype, offset = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        raw_tensors.append((name, dims, ttype, offset))

    data_start = ((pos + alignment - 1) // alignment) * alignment

    tensors: list[TensorEntry] = []
    for name, dims, ttype, offset in raw_tensors:
        n_elem = math.prod(dims) if dims else 0
        if ttype in GGML_TYPE_INFO:
            tname, blck, tsize = GGML_TYPE_INFO[ttype]
            if n_elem % blck != 0:
                raise ValueError(
                    f"Tensor {name} has {n_elem} elements not divisible by block size {blck} for {tname}"
                )
            n_bytes = (n_elem // blck) * tsize
        else:
            tname = f"UNKNOWN_{ttype}"
            n_bytes = 0
        tensors.append(
            TensorEntry(
                name=name,
                dims=dims,
                type_id=ttype,
                type_name=tname,
                n_elements=n_elem,
                n_bytes=n_bytes,
                data_offset=offset,
                abs_offset=data_start + offset,
            )
        )

    return GGUFHeaderSummary(
        path=path,
        file_size=file_size,
        version=version,
        alignment=alignment,
        data_start=data_start,
        metadata=metadata,
        tensors=tensors,
    )


def classify_tensor(name: str) -> tuple[str, str, int | None]:
    """Classify a tensor into `(category, region, layer_idx)`.

    Regions for layer tensors:
    - `prelude`: blk.0..5
    - `loop_core`: blk.6..17
    - `coda`: blk.18..23
    - `global`: non-block tensors
    """
    m = _BLK_RE.match(name)
    if not m:
        if name == "token_embd.weight":
            return "non_moe.token_embd", "global", None
        if name == "output.weight":
            return "non_moe.output", "global", None
        return "non_moe.norms_and_res", "global", None

    layer = int(m.group(1))
    suffix = m.group(2)
    if layer <= 5:
        region = "prelude"
    elif layer <= 17:
        region = "loop_core"
    else:
        region = "coda"

    if suffix in ("ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"):
        return f"experts.{suffix.removesuffix('.weight')}", region, layer
    if suffix == "ffn_down_exps.weight":
        return "experts.ffn_down_exps", region, layer
    if suffix in ("ffn_gate_inp.weight", "ffn_gate_inp.bias", "exp_probs_b.bias"):
        return "non_moe.routers", region, layer
    if suffix.startswith("loop_"):
        return "non_moe.loop_controls", region, layer
    if suffix.startswith("attn_") and suffix not in ("attn_norm.weight", "attn_res_query.weight"):
        return "non_moe.attention", region, layer
    return "non_moe.norms_scales_res", region, layer


def summarize_model(header: GGUFHeaderSummary) -> dict[str, Any]:
    """Build structured forensics summary for a single GGUF file."""
    total_elements = sum(t.n_elements for t in header.tensors)
    total_tensor_bytes = sum(t.n_bytes for t in header.tensors)

    by_category: dict[str, dict[str, Any]] = {}
    by_region_experts: dict[str, dict[str, Any]] = {}
    quant_type_counts: dict[str, dict[str, Any]] = {}
    layers: dict[int, dict[str, Any]] = {}

    def _acc(bucket: dict[str, dict[str, Any]], key: str, t: TensorEntry) -> None:
        rec = bucket.setdefault(
            key,
            {"count": 0, "n_elements": 0, "n_bytes": 0, "types": defaultdict(int)},
        )
        rec["count"] += 1
        rec["n_elements"] += t.n_elements
        rec["n_bytes"] += t.n_bytes
        rec["types"][t.type_name] += 1

    for t in header.tensors:
        cat, region, layer = classify_tensor(t.name)
        _acc(by_category, cat, t)
        _acc(quant_type_counts, t.type_name, t)
        if cat.startswith("experts."):
            _acc(by_region_experts, f"{region}.{cat.split('.', 1)[1]}", t)
            _acc(by_region_experts, f"{region}.all_experts", t)
        if layer is not None:
            lrec = layers.setdefault(layer, {"region": region, "tensors": {}})
            suffix = t.name.split(".", 2)[2]
            if suffix in (
                "ffn_gate_up_exps.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_gate.weight",
                "attn_rel.weight",
                "ffn_gate_inp.weight",
            ):
                lrec["tensors"][suffix] = {
                    "type": t.type_name,
                    "dims": list(t.dims),
                    "n_bytes": t.n_bytes,
                    "bpw": round(t.bpw, 4),
                }

    def _finalize(bucket: dict[str, dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in sorted(bucket):
            rec = bucket[k]
            ne = rec["n_elements"]
            nb = rec["n_bytes"]
            out[k] = {
                "count": rec["count"],
                "n_elements": ne,
                "n_bytes": nb,
                "size_mb": round(nb / 1e6, 2),
                "bpw": round((nb * 8.0 / ne) if ne else 0.0, 4),
                "types": dict(sorted(rec["types"].items())),
            }
        return out

    return {
        "file": header.path.name,
        "path": str(header.path),
        "file_size_bytes": header.file_size,
        "file_size_gb": round(header.file_size / 1e9, 4),
        "tensor_data_bytes": total_tensor_bytes,
        "total_params": total_elements,
        "file_bpw": round(header.file_size * 8.0 / total_elements, 4) if total_elements else 0.0,
        "tensor_bpw": round(total_tensor_bytes * 8.0 / total_elements, 4)
        if total_elements
        else 0.0,
        "n_tensors": len(header.tensors),
        "metadata_subset": {
            k: header.metadata[k]
            for k in sorted(header.metadata)
            if k
            in (
                "general.architecture",
                "general.name",
                "general.file_type",
                "general.quantization_version",
                "inkling2.block_count",
                "inkling2.expert_count",
                "inkling2.expert_used_count",
                "inkling2.loop_core_start",
                "inkling2.loop_core_end",
                "inkling2.loop_num_passes",
            )
        },
        "by_category": _finalize(by_category),
        "by_region_experts": _finalize(by_region_experts),
        "by_quant_type": _finalize(quant_type_counts),
        "per_layer": {str(k): layers[k] for k in sorted(layers)},
    }


def compare_tensor_hashes(
    hdr_a: GGUFHeaderSummary, hdr_b: GGUFHeaderSummary, tensor_names: list[str]
) -> dict[str, Any]:
    """Compare raw byte SHA-256 of selected tensors between two GGUFs (e.g. token_embd, output)."""
    map_a = {t.name: t for t in hdr_a.tensors}
    map_b = {t.name: t for t in hdr_b.tensors}
    out: dict[str, Any] = {}

    def _hash_slice(path: Path, offset: int, n_bytes: int) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            f.seek(offset)
            rem = n_bytes
            while rem > 0:
                chunk = f.read(min(rem, 8 * 1024 * 1024))
                if not chunk:
                    break
                h.update(chunk)
                rem -= len(chunk)
        return h.hexdigest()

    for name in tensor_names:
        ta = map_a.get(name)
        tb = map_b.get(name)
        if ta is None or tb is None:
            out[name] = {"present_in_both": False}
            continue
        ha = _hash_slice(hdr_a.path, ta.abs_offset, ta.n_bytes)
        hb = _hash_slice(hdr_b.path, tb.abs_offset, tb.n_bytes)
        out[name] = {
            "type_a": ta.type_name,
            "type_b": tb.type_name,
            "n_bytes_a": ta.n_bytes,
            "n_bytes_b": tb.n_bytes,
            "byte_identical": ha == hb,
            "sha256_a": ha[:16],
            "sha256_b": hb[:16],
        }
        if name == "output.weight" and ta.type_name == "IQ4_XS" and tb.type_name == "IQ4_XS":
            sample_blocks = min(50000, ta.n_bytes // 136)
            with hdr_a.path.open("rb") as fa, hdr_b.path.open("rb") as fb:
                fa.seek(ta.abs_offset)
                fb.seek(tb.abs_offset)
                ra = np.frombuffer(fa.read(sample_blocks * 136), dtype=np.uint8).reshape(
                    sample_blocks, 136
                )
                rb = np.frombuffer(fb.read(sample_blocks * 136), dtype=np.uint8).reshape(
                    sample_blocks, 136
                )
            da = ra[:, 0:2].view(np.float16).astype(np.float32).ravel()
            db = rb[:, 0:2].view(np.float16).astype(np.float32).ravel()
            mask = np.abs(da) > 1e-7
            ratio = db[mask] / da[mask]
            out[name]["iq4_xs_field_audit"] = {
                "sample_blocks": int(sample_blocks),
                "d_bytes_identical": bool(np.array_equal(ra[:, 0:2], rb[:, 0:2])),
                "d_pct_blocks_changed": round(
                    100.0 * float(np.mean(np.any(ra[:, 0:2] != rb[:, 0:2], axis=1))), 2
                ),
                "scales_h_identical": bool(np.array_equal(ra[:, 2:4], rb[:, 2:4])),
                "scales_l_identical": bool(np.array_equal(ra[:, 4:8], rb[:, 4:8])),
                "qs_payload_identical": bool(np.array_equal(ra[:, 8:136], rb[:, 8:136])),
                "d_ratio_mean": round(float(np.mean(ratio)), 5),
                "d_ratio_std": round(float(np.std(ratio)), 5),
                "d_ratio_p1": round(float(np.percentile(ratio, 1)), 4),
                "d_ratio_p99": round(float(np.percentile(ratio, 99)), 4),
            }
    return out


def print_comparison_table(report: dict[str, Any]) -> None:
    """Print concise human-readable comparison of expert quant types across models."""
    models = list(report["models"].keys())
    print("\n=== GGUF Summary ===")
    for m in models:
        s = report["models"][m]
        print(
            f"  {m:22s} | {s['file_size_gb']:.3f} GB | {s['file_bpw']:.4f} file bpw "
            f"({s['tensor_bpw']:.4f} tensor bpw) | {s['n_tensors']} tensors"
        )

    print("\n=== Region Expert Breakdown (bpw & types) ===")
    regions = [
        "prelude.ffn_gate_up_exps",
        "prelude.ffn_down_exps",
        "loop_core.ffn_gate_up_exps",
        "loop_core.ffn_down_exps",
        "coda.ffn_gate_up_exps",
        "coda.ffn_down_exps",
    ]
    for reg in regions:
        print(f"  {reg}:")
        for m in models:
            rec = report["models"][m]["by_region_experts"].get(reg)
            if rec:
                print(
                    f"    {m:22s}: {rec['bpw']:.4f} bpw | {rec['size_mb']:7.1f} MB | {rec['types']}"
                )

    print("\n=== Per-Layer Expert Quant Types (gate_up / down) ===")
    hdr = f"{'Layer':>5s} {'Region':>9s} | " + " | ".join(f"{m:22s}" for m in models)
    print(hdr)
    print("-" * len(hdr))
    for layer in range(24):
        region = "prelude" if layer <= 5 else ("loop_core" if layer <= 17 else "coda")
        cells = []
        for m in models:
            linfo = report["models"][m]["per_layer"].get(str(layer), {}).get("tensors", {})
            gu = linfo.get("ffn_gate_up_exps.weight", {}).get("type", "-")
            dn = linfo.get("ffn_down_exps.weight", {}).get("type", "-")
            cells.append(f"{gu + ' / ' + dn:22s}")
        print(f"blk.{layer:<2d} {region:>9s} | " + " | ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and compare GGUF tensor layouts.")
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model specification as `label=path/to/model.gguf` (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/v200/gguf_forensics.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    headers: dict[str, GGUFHeaderSummary] = {}
    summaries: dict[str, Any] = {}
    for spec in args.model:
        if "=" not in spec:
            raise ValueError(f"--model must be label=path, got {spec!r}")
        label, raw_path = spec.split("=", 1)
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"GGUF file not found: {p}")
        hdr = read_gguf_header(p)
        headers[label] = hdr
        summaries[label] = summarize_model(hdr)

    pairwise: dict[str, Any] = {}
    if "unsloth_ud_iq2_xxs" in headers and "ora_2.6bpw" in headers:
        pairwise["unsloth_ud_iq2_xxs_vs_ora_2.6bpw"] = compare_tensor_hashes(
            headers["unsloth_ud_iq2_xxs"],
            headers["ora_2.6bpw"],
            ["token_embd.weight", "output.weight", "blk.0.ffn_down_exps.weight"],
        )

    report = {
        "models": summaries,
        "pairwise_tensor_checks": pairwise,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_comparison_table(report)
    print(f"\nSaved forensics report -> {args.output}")


if __name__ == "__main__":
    main()
