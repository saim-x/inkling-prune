"""End-to-end synthetic profile -> slice -> validate -> Tier-1 heal integration tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from inkling_prune.arch.synthetic import (
    SyntheticInkling2Config,
    SyntheticInkling2Model,
    save_synthetic_checkpoint,
)
from inkling_prune.healing.cache_teacher import TeacherLogprobCache, cache_teacher_topk_logits
from inkling_prune.healing.router_distill import (
    Tier1HealingConfig,
    run_tier1_router_distillation,
)
from inkling_prune.pruning.manifest import verify_sha256sums
from inkling_prune.pruning.slicer import slice_checkpoint
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.saliency.hooks import PassStratifiedProfiler
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model


def test_end_to_end_profile_slice_validate_and_sha256(tmp_path: Path) -> None:
    cfg = SyntheticInkling2Config(n_routed_experts=16, num_experts_per_tok=4)
    src_dir = save_synthetic_checkpoint(tmp_path / "src_ckpt", cfg)

    # 1. Profile synthetic looped-MoE
    model = SyntheticInkling2Model(cfg)
    model.eval()
    spec = cfg.to_spec()
    with PassStratifiedProfiler(model, spec) as profiler:
        gen = torch.Generator().manual_seed(7)
        for _ in range(3):
            profiler.reset_pass_tracker()
            ids = torch.randint(0, cfg.vocab_size, (2, 16), generator=gen)
            vmask = torch.zeros(32, dtype=torch.bool)
            vmask[:6] = True
            profiler.set_vision_token_mask(vmask)
            with torch.no_grad():
                _ = model(ids)

    # 2. Compute LA-REAP 50% pruning plan (16 -> 8 experts)
    plan = select_experts_for_model(
        profiler.accumulator,
        SaliencyConfig(
            target_experts=8,
            method="la_reap",
            saliency_variant="hybrid",
            alpha=0.5,
            vision_floor_ratio=0.15,
            vision_floor_layers=(0, 1),
        ),
    )

    # 3. Surgical slice directly in native NVFP4/MXFP8/BF16/FP32 dtypes
    dst_dir = tmp_path / "pruned_8e"
    result = slice_checkpoint(src_dir, dst_dir, plan)
    assert result.validation.passed
    assert result.sliced_tensor_count == 44

    # 4. Verify exact tensor-value parity for gate.bias (fp32), NVFP4 uint8, NVFP4 fp8 scale,
    #    scalar outer_scale_denominator ([1] untouched), and MXFP8 float8_e4m3fn
    src_shard = src_dir / "model-00001-of-00001.safetensors"
    dst_shard = dst_dir / "model-00001-of-00001.safetensors"
    keep_l0 = plan.layers[0].keep_indices
    keep_l5 = plan.layers[5].keep_indices

    with (
        safe_open(str(src_shard), framework="pt", device="cpu") as sf,
        safe_open(str(dst_shard), framework="pt", device="cpu") as df,
    ):
        # gate.bias (fp32) must match exact kept indices
        torch.testing.assert_close(
            df.get_tensor("model.llm.layers.0.mlp.gate.bias"),
            sf.get_tensor("model.llm.layers.0.mlp.gate.bias")[keep_l0],
        )
        # NVFP4 uint8 weights match byte-for-byte
        assert torch.equal(
            df.get_tensor("model.llm.layers.0.mlp.experts.w13_weight"),
            sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight")[keep_l0],
        )
        # NVFP4 fp8 scale matches byte-for-byte
        assert torch.equal(
            df.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale").view(torch.uint8),
            sf.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale").view(torch.uint8)[
                keep_l0
            ],
        )
        # Scalar outer_scale_denominator [1] must remain untouched
        assert df.get_tensor(
            "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"
        ).shape == (1,)
        # MXFP8 float8_e4m3fn weights on layer 5 match byte-for-byte
        assert torch.equal(
            df.get_tensor("model.llm.layers.5.mlp.experts.w13_weight").view(torch.uint8),
            sf.get_tensor("model.llm.layers.5.mlp.experts.w13_weight").view(torch.uint8)[keep_l5],
        )

    # 5. Verify config.json, verbatim mtp.safetensors, pruning_manifest.json, and SHA256SUMS
    pruned_cfg = json.loads((dst_dir / "config.json").read_text(encoding="utf-8"))
    assert pruned_cfg["text_config"]["n_routed_experts"] == 8
    assert (dst_dir / "mtp.safetensors").exists()
    assert (dst_dir / "tiktoken" / "tokenizer.model").exists()
    manifest = json.loads((dst_dir / "pruning_manifest.json").read_text(encoding="utf-8"))
    assert manifest["pruning"]["target_experts"] == 8
    assert manifest["layers"]["0"]["keep_indices"] == keep_l0

    ok, errs = verify_sha256sums(dst_dir)
    assert ok, f"SHA256SUMS failed: {errs}"

    reval = validate_pruned_checkpoint(dst_dir, expected_experts=8)
    assert reval.passed


def test_tier1_router_and_cross_pass_kl_healing(tmp_path: Path) -> None:
    """Verify Tier-1 healing freezes all experts/embeddings and strictly reduces KL loss."""
    teacher_cfg = SyntheticInkling2Config(n_routed_experts=16, num_experts_per_tok=4, seed=10)
    student_cfg = SyntheticInkling2Config(n_routed_experts=8, num_experts_per_tok=4, seed=11)

    teacher = SyntheticInkling2Model(teacher_cfg)
    student = SyntheticInkling2Model(student_cfg)

    gen = torch.Generator().manual_seed(99)
    batches = [torch.randint(0, teacher_cfg.vocab_size, (2, 12), generator=gen) for _ in range(3)]
    cache = cache_teacher_topk_logits(teacher, batches, top_k=16)

    cache_path = cache.save(tmp_path / "teacher_cache.safetensors")
    reloaded = TeacherLogprobCache.load(cache_path)
    assert reloaded.topk_indices.shape == (6, 12, 16)

    # Snapshot an expert weight tensor before healing to guarantee it remains 100% frozen
    w13_before = student.layers[2].mlp.w13.detach().clone()

    res = run_tier1_router_distillation(
        student,
        reloaded,
        Tier1HealingConfig(steps=20, batch_size=2, lr=5e-3),
    )

    assert res.trainable_param_count > 0
    assert res.trainable_param_count < res.total_param_count
    assert all(
        any(p in name for p in ("mlp.gate.", "middle_cycle_cross_pass", "attn_res"))
        for name in res.trainable_param_names
    )
    assert torch.equal(student.layers[2].mlp.w13.detach(), w13_before)
    assert res.final_loss < res.initial_loss
