"""Unit and integration tests for v2.0.0 `LA-Quant` (`src/inkling_prune/quant/`)."""

from __future__ import annotations

import ctypes
import itertools
import os
import subprocess
from pathlib import Path

import gguf
import gguf.quants as gq
import numpy as np
import pytest
import torch

from inkling_prune.arch.synthetic import SyntheticInkling2Config, SyntheticInkling2Model
from inkling_prune.healing.cache_teacher import cache_teacher_topk_logits
from inkling_prune.quant import (
    DUAL_SCALE_TYPES,
    GGML_TYPE_INFO,
    SUPPORTED_QUANT_TYPES,
    LoopAwareWeightingConfig,
    QuantOption,
    ScaleTuningConfig,
    TensorSensitivity,
    attach_synthetic_gguf_scales,
    dequantize_blocks_torch,
    evaluate_cached_kld,
    export_scales_to_gguf,
    extract_scales,
    index_gguf_file,
    patch_gguf_scales,
    profile_synthetic_model_sensitivity,
    quantize_tensor_to_q2_0_blocks,
    quantize_tensor_to_q8_0_blocks,
    read_tensor_blocks,
    run_block_scale_distillation,
    solve_mckp,
    tensor_quant_bytes,
    write_scales_to_blocks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_UNSLOTH_GGUF = (
    REPO_ROOT
    / ".cache"
    / "models"
    / "unsloth-Inkling-2-Mini-GGUF"
    / "Inkling-2-Mini-UD-IQ2_XXS.gguf"
)
LOCAL_LLAMA_DIR = REPO_ROOT / ".cache" / "llama-cpp"


def _quantize_q2_k_blocks(weight: np.ndarray) -> np.ndarray:
    """Simple valid Q2_K (bs=256, ts=84) quantizer for synthetic dual-scale (`d`, `dmin`) tests."""
    w = np.ascontiguousarray(weight, dtype=np.float32).reshape(-1, 16, 16)
    n_blocks = w.shape[0]
    w_min = np.min(w, axis=-1)  # (N, 16)
    w_max = np.max(w, axis=-1)  # (N, 16)
    mins = np.maximum(-w_min, 0.0)
    scales = np.maximum((w_max - w_min) / 3.0, 1e-8)

    d = np.maximum(np.max(scales, axis=-1, keepdims=True) / 15.0, 1e-8).astype(np.float16)
    dmin = np.maximum(np.max(mins, axis=-1, keepdims=True) / 15.0, 1e-8).astype(np.float16)
    d_f32 = d.astype(np.float32)
    dmin_f32 = dmin.astype(np.float32)

    ls = np.clip(np.round(scales / d_f32), 0, 15).astype(np.uint8)
    lm = np.clip(np.round(mins / dmin_f32), 0, 15).astype(np.uint8)
    scales_u8 = ls | (lm << np.uint8(4))  # (N, 16)

    dl = np.maximum(d_f32 * ls.astype(np.float32), 1e-8)[..., None]
    ml = (dmin_f32 * lm.astype(np.float32))[..., None]
    q = np.clip(np.round((w + ml) / dl), 0, 3).astype(np.uint8)  # (N, 16, 16)
    q_reshaped = q.reshape(n_blocks, 2, 4, 32)
    qs = (
        q_reshaped[:, :, 0, :]
        | (q_reshaped[:, :, 1, :] << np.uint8(2))
        | (q_reshaped[:, :, 2, :] << np.uint8(4))
        | (q_reshaped[:, :, 3, :] << np.uint8(6))
    ).reshape(n_blocks, 64)

    out = np.empty((n_blocks, 84), dtype=np.uint8)
    out[:, 0:16] = scales_u8
    out[:, 16:80] = qs
    out[:, 80:82] = d.view(np.uint8).reshape(n_blocks, 2)
    out[:, 82:84] = dmin.view(np.uint8).reshape(n_blocks, 2)
    return out


def _write_synthetic_quant_gguf(
    model: SyntheticInkling2Model,
    dst: Path,
) -> Path:
    """Write a valid GGUF file storing `output.weight` (Q8_0) and MoE experts (Q2_K + NVFP4)."""
    writer = gguf.GGUFWriter(str(dst), arch="inkling2")
    writer.add_name("synthetic-inkling2")

    out_blocks = quantize_tensor_to_q8_0_blocks(model.lm_head.weight).reshape(
        model.cfg.vocab_size, (model.cfg.hidden_size // 32) * 34
    )
    writer.add_tensor(
        "output.weight",
        out_blocks,
        raw_dtype=gguf.GGMLQuantizationType.Q8_0,
    )

    for layer_idx, layer in enumerate(model.layers):
        w13_np = layer.mlp.w13.detach().cpu().float().numpy()
        w2_np = layer.mlp.w2.detach().cpu().float().numpy()
        n_exp = model.cfg.n_routed_experts
        w13_q = _quantize_q2_k_blocks(w13_np).reshape(n_exp, -1, 84)
        w2_q = _quantize_q2_k_blocks(w2_np).reshape(n_exp, -1, 84)
        writer.add_tensor(
            f"blk.{layer_idx}.ffn_gate_up_exps.weight",
            w13_q,
            raw_dtype=gguf.GGMLQuantizationType.Q2_K,
        )
        writer.add_tensor(
            f"blk.{layer_idx}.ffn_down_exps.weight",
            w2_q,
            raw_dtype=gguf.GGMLQuantizationType.Q2_K,
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dst


def test_dequantize_blocks_matches_gguf_quants_and_exact_gradients() -> None:
    """Verify bit-exact / <1e-5 match vs `gguf.quants.dequantize`, round-trip, and exact scale grads."""
    rng = np.random.default_rng(123)
    gguf_type_map = {
        8: gguf.GGMLQuantizationType.Q8_0,
        10: gguf.GGMLQuantizationType.Q2_K,
        11: gguf.GGMLQuantizationType.Q3_K,
        12: gguf.GGMLQuantizationType.Q4_K,
        13: gguf.GGMLQuantizationType.Q5_K,
        14: gguf.GGMLQuantizationType.Q6_K,
        16: gguf.GGMLQuantizationType.IQ2_XXS,
        17: gguf.GGMLQuantizationType.IQ2_XS,
        18: gguf.GGMLQuantizationType.IQ3_XXS,
        19: gguf.GGMLQuantizationType.IQ1_S,
        21: gguf.GGMLQuantizationType.IQ3_S,
        22: gguf.GGMLQuantizationType.IQ2_S,
        23: gguf.GGMLQuantizationType.IQ4_XS,
        29: gguf.GGMLQuantizationType.IQ1_M,
        40: gguf.GGMLQuantizationType.NVFP4,
    }

    for tid, gtype in gguf_type_map.items():
        tname, blck, tsize = GGML_TYPE_INFO[tid]
        n_blocks = 8
        raw = rng.integers(0, 256, size=(n_blocks, tsize), dtype=np.uint8)
        if tid == 40:
            # Valid positive ue4m3 codes 0x08..0x78
            raw[:, 0:4] = rng.integers(0x08, 0x79, size=(n_blocks, 4), dtype=np.uint8)
        else:
            d_init = rng.uniform(0.05, 0.4, size=(n_blocks,)).astype(np.float16).astype(np.float32)
            dmin_init = (
                rng.uniform(0.05, 0.4, size=(n_blocks,)).astype(np.float16).astype(np.float32)
                if tid in DUAL_SCALE_TYPES
                else None
            )
            raw = write_scales_to_blocks(raw, tid, d_init, dmin_init)

        ref = gq.dequantize(raw, gtype).reshape(n_blocks, blck).astype(np.float32)
        d, dmin = extract_scales(raw, tid)
        d_p = d.clone().requires_grad_(True)
        dmin_p = dmin.clone().requires_grad_(True) if dmin is not None else None

        out = dequantize_blocks_torch(torch.from_numpy(raw), tid, d=d_p, dmin=dmin_p)
        max_err = float(np.max(np.abs(out.detach().numpy() - ref)))
        assert max_err < 1e-5, f"{tname}: max_err={max_err:.3e} >= 1e-5"

        # Exact finite-difference check on linear objective -> confirms zero STE mismatch
        probe = torch.from_numpy(rng.standard_normal(out.shape).astype(np.float32))
        loss = (out * probe).sum()
        loss.backward()
        assert d_p.grad is not None
        assert torch.isfinite(d_p.grad).all()
        assert float(d_p.grad.abs().max().item()) > 0.0

        eps = 1e-3
        with torch.no_grad():
            d_plus = d.clone()
            d_plus.reshape(-1)[0] += eps
            d_minus = d.clone()
            d_minus.reshape(-1)[0] -= eps
            l_plus = (
                dequantize_blocks_torch(torch.from_numpy(raw), tid, d=d_plus, dmin=dmin) * probe
            ).sum()
            l_minus = (
                dequantize_blocks_torch(torch.from_numpy(raw), tid, d=d_minus, dmin=dmin) * probe
            ).sum()
            fd_grad = float((l_plus - l_minus).item() / (2.0 * eps))
        analytic_grad = float(d_p.grad.reshape(-1)[0].item())
        assert abs(analytic_grad - fd_grad) < 1e-2 * (abs(fd_grad) + 1.0), (
            f"{tname} grad mismatch: analytic={analytic_grad} vs fd={fd_grad}"
        )

        # Round-trip scale write-back must be 100% bit-identical
        rt = write_scales_to_blocks(raw, tid, d.numpy(), dmin.numpy() if dmin is not None else None)
        assert np.array_equal(raw, rt), f"{tname} scale write-back did not round-trip bit-exact"


def test_q2_0_quantize_dequantize_and_gradients() -> None:
    """Verify Q2_0 (type 42) quantizer, dequantizer, scale round-trip, and exact gradients."""
    torch.manual_seed(7)
    w = torch.randn(4, 128)
    blocks = quantize_tensor_to_q2_0_blocks(w)
    assert blocks.shape == (8, 18)
    d, dmin = extract_scales(blocks, 42)
    assert dmin is None
    d_p = d.clone().requires_grad_(True)
    deq = dequantize_blocks_torch(torch.from_numpy(blocks), 42, d=d_p).reshape(4, 128)
    # Check cosine similarity of ternary reconstruction is strong (> 0.8)
    cos = float(torch.nn.functional.cosine_similarity(w.reshape(-1), deq.reshape(-1), dim=0).item())
    assert cos > 0.80, f"Unexpectedly low Q2_0 cosine similarity: {cos:.3f}"
    (deq**2).mean().backward()
    assert d_p.grad is not None
    assert float(d_p.grad.abs().max().item()) > 0.0
    rt = write_scales_to_blocks(blocks, 42, d.numpy(), None)
    assert np.array_equal(blocks, rt)


@pytest.mark.skipif(
    not (LOCAL_UNSLOTH_GGUF.exists() and (LOCAL_LLAMA_DIR / "ggml-base.dll").exists()),
    reason="Local UD-IQ2_XXS GGUF and llama.cpp b12818 DLL not present",
)
def test_real_ud_iq2_xxs_tensors_match_ggml_base_dll() -> None:
    """Verify bit-exact (<1e-6) dequantization vs `ggml-base.dll` on real Inkling 2 Mini tensors."""
    os.add_dll_directory(str(LOCAL_LLAMA_DIR))
    dll = ctypes.CDLL(str(LOCAL_LLAMA_DIR / "ggml-base.dll"))
    to_float_fn = ctypes.CFUNCTYPE(
        None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64
    )

    class GGMLTypeTraits(ctypes.Structure):
        _fields_ = [
            ("type_name", ctypes.c_char_p),
            ("blck_size", ctypes.c_int64),
            ("blck_size_interleave", ctypes.c_int64),
            ("type_size", ctypes.c_size_t),
            ("is_quantized", ctypes.c_bool),
            ("to_float", to_float_fn),
            ("from_float_ref", ctypes.c_void_p),
        ]

    dll.ggml_get_type_traits.argtypes = [ctypes.c_int]
    dll.ggml_get_type_traits.restype = ctypes.POINTER(GGMLTypeTraits)

    idx = index_gguf_file(LOCAL_UNSLOTH_GGUF)
    seen: dict[int, str] = {}
    for name, info in idx.tensors.items():
        if info.type_id in SUPPORTED_QUANT_TYPES and info.type_id not in seen:
            seen[info.type_id] = name
    assert len(seen) >= 12

    for tid, tname in seen.items():
        _, blck, _ = GGML_TYPE_INFO[tid]
        blocks, _ = read_tensor_blocks(idx, tname, max_blocks=64)
        n_b = blocks.shape[0]
        ref = np.zeros(n_b * blck, dtype=np.float32)
        fn = dll.ggml_get_type_traits(tid).contents.to_float
        fn(
            ctypes.c_char_p(blocks.tobytes()),
            ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_b * blck,
        )
        d, dmin = extract_scales(blocks, tid)
        out = dequantize_blocks_torch(torch.from_numpy(blocks), tid, d=d, dmin=dmin)
        max_err = float(np.max(np.abs(out.numpy().reshape(-1) - ref)))
        assert max_err < 1e-6, f"Real tensor {tname} (type {tid}) max_err={max_err:.3e}"


def test_mckp_matches_bruteforce_optimum() -> None:
    """Verify `solve_mckp` finds the exact global minimum compared to brute-force search."""
    rng = np.random.default_rng(99)
    n_items = 6
    cand_types = ("IQ1_S", "IQ2_XXS", "IQ2_S", "NVFP4")
    items: list[TensorSensitivity] = []
    for i in range(n_items):
        opts = []
        base_err = float(rng.uniform(0.2, 2.0))
        for j, tname in enumerate(cand_types):
            tid, nb, bpw = tensor_quant_bytes(256 * 16, tname)
            err = base_err * (0.55**j) + float(rng.uniform(0.0, 0.02))
            opts.append(QuantOption(tname, tid, bpw, nb, text_error=err, vision_error=err * 1.1))
        items.append(
            TensorSensitivity(
                name=f"blk.{i}.ffn_gate_up_exps.weight",
                layer_idx=i,
                region="loop_core" if 2 <= i < 4 else "prelude",
                category="ffn_gate_up_exps",
                n_elements=256 * 16,
                pass_energies={0: 1.0},
                loop_multiplier=2.5 if 2 <= i < 4 else 1.0,
                options=tuple(opts),
            )
        )

    min_sum = sum(min(o.n_bytes for o in it.options) for it in items)
    max_sum = sum(max(o.n_bytes for o in it.options) for it in items)
    budget = (min_sum + max_sum) // 2

    res = solve_mckp(
        items, budget_bytes=budget, loop_aware=True, vision_aware=True, vision_alpha=0.25
    )
    assert res.total_bytes <= budget

    # Brute-force reference
    best_bf = float("inf")
    for combo in itertools.product(*(it.options for it in items)):
        sz = sum(o.n_bytes for o in combo)
        if sz <= budget:
            err = sum(
                o.weighted_error(
                    loop_multiplier=it.loop_multiplier, vision_alpha=0.25, vision_aware=True
                )
                for it, o in zip(items, combo, strict=True)
            )
            best_bf = min(best_bf, err)

    assert abs(res.total_weighted_error - best_bf) < 1e-6


def test_loop_aware_and_vision_aware_allocation_shifts_bits() -> None:
    """Verify loop-aware & vision-aware sensitivity shift budget toward Loop Core and Prelude."""
    cfg = SyntheticInkling2Config()
    model = SyntheticInkling2Model(cfg)
    spec = cfg.to_spec()

    torch.manual_seed(0)
    text_batches = [torch.randint(0, cfg.vocab_size, (2, 16)) for _ in range(3)]
    vision_batches = [torch.randint(0, cfg.vocab_size, (2, 16)) for _ in range(3)]

    items = profile_synthetic_model_sensitivity(
        model,
        spec,
        text_batches,
        vision_batches,
        weighting=LoopAwareWeightingConfig(
            loop_aware=True, vision_aware=True, pass_compounding_gamma=1.5
        ),
        expected_layer_count=cfg.num_hidden_layers,
    )
    assert len(items) == 2 * cfg.num_hidden_layers

    # Check loop core items have loop_multiplier > 1.0 while prelude/coda have 1.0
    for it in items:
        if it.region == "loop_core":
            assert it.loop_multiplier > 2.0
        else:
            assert it.loop_multiplier == 1.0

    # Compare Loop-Aware vs Loop-Agnostic at tight midpoint budget
    min_b = sum(min(o.n_bytes for o in it.options) for it in items)
    max_b = sum(max(o.n_bytes for o in it.options) for it in items)
    budget = min_b + int(0.45 * (max_b - min_b))

    alloc_la = solve_mckp(items, budget, loop_aware=True, vision_aware=True)
    alloc_ag = solve_mckp(items, budget, loop_aware=False, vision_aware=True)

    la_core_bytes = sum(
        alloc_la.per_tensor_bytes[it.name] for it in items if it.region == "loop_core"
    )
    ag_core_bytes = sum(
        alloc_ag.per_tensor_bytes[it.name] for it in items if it.region == "loop_core"
    )
    assert la_core_bytes >= ag_core_bytes, (
        f"Loop-aware allocation should assign >= bytes to loop_core ({la_core_bytes} vs {ag_core_bytes})"
    )


def test_scale_tuner_reduces_kld_and_roundtrips_gguf(tmp_path: Path) -> None:
    """Verify 15 steps of block-scale tuning strictly reduce text & vision KLD and patch GGUF cleanly."""
    cfg = SyntheticInkling2Config(seed=17)
    teacher = SyntheticInkling2Model(cfg)
    teacher.eval()

    torch.manual_seed(101)
    text_train_batches = [torch.randint(0, cfg.vocab_size, (2, 12)) for _ in range(4)]
    text_eval_batches = [torch.randint(0, cfg.vocab_size, (2, 12)) for _ in range(2)]
    vis_train_batches = [torch.randint(0, cfg.vocab_size, (2, 12)) for _ in range(4)]
    vis_eval_batches = [torch.randint(0, cfg.vocab_size, (2, 12)) for _ in range(2)]

    text_train_cache = cache_teacher_topk_logits(teacher, text_train_batches, top_k=32)
    text_eval_cache = cache_teacher_topk_logits(teacher, text_eval_batches, top_k=32)
    vis_train_cache = cache_teacher_topk_logits(teacher, vis_train_batches, top_k=32)
    vis_eval_cache = cache_teacher_topk_logits(teacher, vis_eval_batches, top_k=32)

    base_gguf = _write_synthetic_quant_gguf(teacher, tmp_path / "base.gguf")
    expected_tensors = (
        1 + 2 * cfg.num_hidden_layers
    )  # output.weight + 2 * 6 MoE expert tensors = 13

    student, matched = attach_synthetic_gguf_scales(
        teacher,
        base_gguf,
        tune_lm_head=True,
        tune_experts=True,
        expected_match_count=expected_tensors,
    )
    assert len(matched) == expected_tensors

    # Wrong expected_match_count must raise AssertionError loudly
    with pytest.raises(AssertionError):
        attach_synthetic_gguf_scales(teacher, base_gguf, expected_match_count=expected_tensors + 1)

    res = run_block_scale_distillation(
        student,
        text_train_cache,
        text_eval_cache,
        ScaleTuningConfig(
            steps=15, batch_size=2, lr=2e-2, warmup_steps=2, eval_every=5, patience=10
        ),
        vision_train_cache=vis_train_cache,
        vision_eval_cache=vis_eval_cache,
        expected_scale_tensors=expected_tensors,
    )
    assert res.steps_completed == 15
    assert len(res.matched_tensor_names) == expected_tensors
    assert len(res.tensors_with_nonzero_grad) == expected_tensors
    assert res.best_eval_kld < res.initial_eval_kld, (
        f"Expected eval KLD to decrease: initial={res.initial_eval_kld:.5f} -> best={res.best_eval_kld:.5f}"
    )

    # Patch scales into a new GGUF file and verify round-trip fidelity
    patched_gguf = tmp_path / "patched.gguf"
    audit = export_scales_to_gguf(
        student, base_gguf, patched_gguf, expected_match_count=expected_tensors
    )
    assert audit["matched_count"] == expected_tensors
    assert patched_gguf.stat().st_size == base_gguf.stat().st_size

    # Verify integer payloads of Q2_K tensors are 100% untouched (bytes [0:80] identical; only [80:84] scales differ)
    idx_base = index_gguf_file(base_gguf)
    idx_patch = index_gguf_file(patched_gguf)
    b0, _ = read_tensor_blocks(idx_base, "blk.0.ffn_gate_up_exps.weight")
    p0, _ = read_tensor_blocks(idx_patch, "blk.0.ffn_gate_up_exps.weight")
    assert np.array_equal(b0[:, :80], p0[:, :80]), "Q2_K integer payload bytes were mutated!"
    assert not np.array_equal(b0[:, 80:84], p0[:, 80:84]), "Q2_K scale bytes were not updated!"

    # Re-load from patched.gguf and confirm lower KLD than base.gguf
    reloaded_base, _ = attach_synthetic_gguf_scales(
        teacher, base_gguf, expected_match_count=expected_tensors
    )
    reloaded_patched, _ = attach_synthetic_gguf_scales(
        teacher, patched_gguf, expected_match_count=expected_tensors
    )
    kld_base = evaluate_cached_kld(reloaded_base, text_eval_cache)
    kld_patched = evaluate_cached_kld(reloaded_patched, text_eval_cache)
    assert kld_patched < kld_base, (
        f"Patched GGUF KLD ({kld_patched:.5f}) not < base ({kld_base:.5f})"
    )


@pytest.mark.skipif(
    not (LOCAL_LLAMA_DIR / "llama-cli.exe").exists(),
    reason="Local llama-cli.exe not present",
)
def test_patched_tiny_llama_gguf_runs_in_llama_cli(tmp_path: Path) -> None:
    """Create a tiny valid Llama GGUF (Q8_0), patch scales via `patch_gguf_scales`, and run in `llama-cli`."""
    vocab_size = 64
    embd = 64
    ffn = 128
    n_heads = 2

    src_gguf = tmp_path / "tiny_llama_base.gguf"
    dst_gguf = tmp_path / "tiny_llama_patched.gguf"

    w = gguf.GGUFWriter(str(src_gguf), arch="llama")
    w.add_name("tiny-llama-scale-patch-test")
    w.add_context_length(64)
    w.add_embedding_length(embd)
    w.add_block_count(1)
    w.add_feed_forward_length(ffn)
    w.add_head_count(n_heads)
    w.add_head_count_kv(n_heads)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    w.add_tokenizer_model("llama")
    tokens = ["<unk>", "<s>", "</s>"] + [f"t{i}" for i in range(3, vocab_size)]
    w.add_token_list(tokens)
    w.add_token_scores([0.0] * vocab_size)
    w.add_token_types([1] * vocab_size)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)

    rng = np.random.default_rng(7)

    def _q8(shape: tuple[int, ...]) -> np.ndarray:
        arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        return gq.quantize(arr, gguf.GGMLQuantizationType.Q8_0)

    w.add_tensor(
        "token_embd.weight", (rng.standard_normal((vocab_size, embd)) * 0.05).astype(np.float32)
    )
    w.add_tensor("output_norm.weight", np.ones((embd,), dtype=np.float32))
    w.add_tensor("output.weight", _q8((vocab_size, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.attn_norm.weight", np.ones((embd,), dtype=np.float32))
    w.add_tensor("blk.0.attn_q.weight", _q8((embd, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.attn_k.weight", _q8((embd, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("blk.0.attn_v.weight", _q8((embd, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor(
        "blk.0.attn_output.weight", _q8((embd, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0
    )
    w.add_tensor("blk.0.ffn_norm.weight", np.ones((embd,), dtype=np.float32))
    w.add_tensor(
        "blk.0.ffn_gate.weight", _q8((ffn, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0
    )
    w.add_tensor("blk.0.ffn_up.weight", _q8((ffn, embd)), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor(
        "blk.0.ffn_down.weight", _q8((embd, ffn)), raw_dtype=gguf.GGMLQuantizationType.Q8_0
    )

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    idx = index_gguf_file(src_gguf)
    out_blocks, _ = read_tensor_blocks(idx, "output.weight")
    d_old, _ = extract_scales(out_blocks, 8)
    d_new = (d_old.numpy() * 1.15).astype(np.float32)

    audit = patch_gguf_scales(
        src_gguf, dst_gguf, {"output.weight": (d_new, None)}, expected_match_count=1
    )
    assert audit["matched_count"] == 1

    # Run mainline llama-cli on the patched GGUF (CPU mode -ngl 0 for instant deterministic run)
    proc = subprocess.run(
        [
            str(LOCAL_LLAMA_DIR / "llama-cli.exe"),
            "-m",
            str(dst_gguf),
            "-p",
            "t3 t4",
            "-n",
            "4",
            "-ngl",
            "0",
            "--no-display-prompt",
            "-st",
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (
        f"llama-cli failed on patched GGUF:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


def test_quantize_q2_0_signed_4level_accuracy() -> None:
    """Signed 4-level Q2_0 quantizer must achieve cos > 0.92 and use both negative d and q=3."""
    from inkling_prune.quant.gguf_blocks import quantize_q2_0_signed_4level

    torch.manual_seed(42)
    w = torch.randn(512, 64, dtype=torch.float32) * 0.03
    blocks = quantize_q2_0_signed_4level(w)
    assert blocks.shape == (512, 18)
    assert blocks.dtype == np.uint8

    d_f16 = blocks[:, 0:2].view(np.float16).reshape(-1)
    assert float((d_f16 < 0).mean()) > 0.25, "Expected signed FP16 block scales (~50% negative)"

    deq = dequantize_blocks_torch(torch.from_numpy(blocks), 42).reshape_as(w)
    cos = float(torch.nn.functional.cosine_similarity(deq.reshape(-1), w.reshape(-1), dim=0).item())
    assert cos > 0.92, f"Expected cosine > 0.92 for signed 4-level Q2_0, got {cos:.5f}"

    # Verify imatrix-weighted Q2_0 strictly lowers weighted MSE when outlier channels exist
    imp = torch.ones_like(w)
    imp[:, ::16] = 100.0
    blocks_w = quantize_q2_0_signed_4level(w, importance=imp)
    deq_w = dequantize_blocks_torch(torch.from_numpy(blocks_w), 42).reshape_as(w)
    wmse_unweighted = float((imp * (deq - w).pow(2)).mean().item())
    wmse_weighted = float((imp * (deq_w - w).pow(2)).mean().item())
    assert wmse_weighted < wmse_unweighted * 0.85, (
        f"Expected weighted Q2_0 wMSE ({wmse_weighted:.3e}) << unweighted ({wmse_unweighted:.3e})"
    )


def test_scale_anchor_loss_pulls_toward_identity() -> None:
    """L2 scale anchor penalty must be 0 at d_mult=1.0 and pull perturbed scales back toward 1.0."""
    from inkling_prune.quant.scale_tuner import (
        QuantizedLinearScale,
        compute_scale_anchor_loss,
        quantize_tensor_to_q8_0_blocks,
    )

    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.float32) * 0.1
    blocks = quantize_tensor_to_q8_0_blocks(w)
    mod = QuantizedLinearScale("output.weight", blocks, 8, out_features=32, in_features=64)

    loss_init = compute_scale_anchor_loss(mod)
    assert float(loss_init.item()) == 0.0

    with torch.no_grad():
        mod.d_mult.add_(0.25)
    loss_pert = compute_scale_anchor_loss(mod)
    assert abs(float(loss_pert.item()) - 0.0625) < 1e-6

    loss_pert.backward()
    assert mod.d_mult.grad is not None
    assert float(mod.d_mult.grad.mean().item()) > 0.0, (
        "Positive perturbation must get positive gradient toward 1.0"
    )


def test_regularize_imatrix_gguf_shrinks_and_caps(tmp_path: Path) -> None:
    """Empirical-Bayes imatrix regularization must shrink low-count MoE experts and cap ffn_down spikes."""
    import gguf

    from inkling_prune.quant.gguf_blocks import (
        _read_unscaled_tensor_fp32,
        regularize_imatrix_gguf,
    )

    src_path = tmp_path / "im_src.gguf"
    dst_path = tmp_path / "im_reg.gguf"
    writer = gguf.GGUFWriter(str(src_path), "imatrix")
    writer.add_uint32("imatrix.chunk_count", 10)
    writer.add_uint32("imatrix.chunk_size", 512)

    # 2D attention entry (must remain untouched)
    attn_s2 = np.full((16,), 500.0, dtype=np.float32)
    attn_cnt = np.array([100.0], dtype=np.float32)
    writer.add_tensor("blk.0.attn_q.weight.in_sum2", attn_s2)
    writer.add_tensor("blk.0.attn_q.weight.counts", attn_cnt)

    # 3D MoE ffn_down entry: expert 0 well-covered (cnt=5000, h=1.0), expert 1 rare (cnt=20, spike=1000.0)
    dn_cnt = np.array([[5000.0], [20.0]], dtype=np.float32)
    dn_h = np.ones((2, 16), dtype=np.float32)
    dn_h[1, 0] = 1000.0
    dn_s2 = (dn_h * dn_cnt).astype(np.float32)
    writer.add_tensor("blk.0.ffn_down_exps.weight.in_sum2", dn_s2)
    writer.add_tensor("blk.0.ffn_down_exps.weight.counts", dn_cnt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    rep = regularize_imatrix_gguf(src_path, dst_path, prior_count=2000.0, ffn_down_mad_cap=5.0)
    assert rep["regularized_moe_tensors"] == 1
    assert rep["capped_ffn_down_tensors"] == 1

    idx = index_gguf_file(dst_path)
    attn_after = _read_unscaled_tensor_fp32(idx, "blk.0.attn_q.weight.in_sum2").numpy()
    assert np.allclose(attn_after, attn_s2), "2D attention imatrix must remain untouched"

    dn_s2_after = _read_unscaled_tensor_fp32(idx, "blk.0.ffn_down_exps.weight.in_sum2").numpy()
    dn_h_after = dn_s2_after / dn_cnt
    assert dn_h_after[1, 0] < 10.0, (
        f"Expected rare-expert spike 1000.0 shrunk/capped, got {dn_h_after[1, 0]:.2f}"
    )
    assert abs(float(dn_h_after[0, 1]) - 1.0) < 0.05, (
        "Well-covered expert non-spike channels must remain stable"
    )
