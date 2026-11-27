"""Unit and integration tests for pass-stratified LA-REAP saliency & vision-floor protection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from inkling_prune.arch.inkling2 import Inkling2Spec
from inkling_prune.arch.synthetic import SyntheticInkling2Config, SyntheticInkling2Model
from inkling_prune.saliency.hooks import PassStratifiedProfiler, SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model
from inkling_prune.saliency.visualize import compute_cross_pass_similarity


def _make_tiny_spec() -> Inkling2Spec:
    return Inkling2Spec(
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=3,
        n_routed_experts=8,
        num_experts_per_tok=2,
        core_start=1,
        core_end=2,
        num_passes=3,
    )


def test_la_reap_protects_pass2_specialist_that_pooled_and_freq_prune() -> None:
    """Prove mathematically that LA-REAP preserves Pass-2-critical experts lost by Pooled/Freq."""
    spec = _make_tiny_spec()
    acc = SaliencyAccumulator(spec)

    # Layer 1 is the loop core (3 passes, 8 experts). We prune 8 -> 4 experts.
    # Experts 0,1,2 are steady workhorses across all passes (norm=1.0).
    # Expert 3 is high-frequency on pass 0 & 1 with small norm (0.4), zero on pass 2.
    # Expert 4 is dormant on pass 0 & 1, but DOMINANT on pass 2 (norm=6.0) -> critical Pass-2 expert!
    # Experts 5,6,7 are weak noise.
    for p in range(3):
        if p in (0, 1):
            # 10 tokens routed to [0,1], [2,3] with high count on 3
            idx = np.array([[0, 1], [2, 3]] * 5, dtype=np.int64)
            w = np.full((10, 2), 4.0, dtype=np.float64)
            norms = np.array([[1.0, 1.0], [1.0, 0.9]] * 5, dtype=np.float64)
        else:
            # Pass 2: expert 4 fires with huge magnitude while 0,1,2 fire mildly
            idx = np.array([[0, 4], [1, 4], [2, 4]], dtype=np.int64)
            w = np.full((3, 2), 4.0, dtype=np.float64)
            norms = np.array([[0.2, 8.0], [0.2, 8.0], [0.2, 8.0]], dtype=np.float64)
        acc.update(
            layer_idx=1, pass_idx=p, topk_indices=idx, topk_weights=w, expert_output_norms=norms
        )

    # Populate prelude/coda layers cleanly
    for l_idx in (0, 2):
        idx = np.array([[0, 1], [2, 3]], dtype=np.int64)
        w = np.full((2, 2), 4.0, dtype=np.float64)
        norms = np.ones((2, 2), dtype=np.float64)
        acc.update(
            layer_idx=l_idx, pass_idx=0, topk_indices=idx, topk_weights=w, expert_output_norms=norms
        )

    freq_plan = select_experts_for_model(
        acc,
        SaliencyConfig(
            target_experts=4,
            method="freq_only",
            saliency_variant="frequency",
            vision_floor_ratio=0.0,
        ),
    )
    la_plan = select_experts_for_model(
        acc,
        SaliencyConfig(
            target_experts=4,
            method="la_reap",
            saliency_variant="hybrid",
            alpha=0.6,
            vision_floor_ratio=0.0,
        ),
    )

    assert 4 not in freq_plan.layers[1].keep_indices
    assert 4 in la_plan.layers[1].keep_indices


def test_vision_floor_protects_prelude_vision_experts() -> None:
    """Ensure Prelude vision-critical experts survive even when text outnumbers vision 20:1."""
    spec = _make_tiny_spec()
    acc = SaliencyAccumulator(spec)

    # Layer 0 (Prelude): 40 text tokens route strictly to experts 0..3
    text_idx = np.array([[0, 1], [2, 3]] * 20, dtype=np.int64)
    text_w = np.full((40, 2), 4.0, dtype=np.float64)
    text_norms = np.full((40, 2), 2.0, dtype=np.float64)
    acc.update(0, 0, text_idx, text_w, text_norms, vision_token_mask=np.zeros(40, dtype=bool))

    # Only 2 vision tokens route to expert 7
    vis_idx = np.array([[7, 6], [7, 6]], dtype=np.int64)
    vis_w = np.full((2, 2), 4.0, dtype=np.float64)
    vis_norms = np.array([[3.0, 1.0], [3.0, 1.0]], dtype=np.float64)
    acc.update(0, 0, vis_idx, vis_w, vis_norms, vision_token_mask=np.ones(2, dtype=bool))

    # Without vision floor, expert 7 loses to 0..3 when keeping 4 experts
    no_floor = select_experts_for_model(
        acc,
        SaliencyConfig(
            target_experts=4,
            method="la_reap",
            saliency_variant="total_mass",
            vision_floor_ratio=0.0,
        ),
    )
    assert 7 not in no_floor.layers[0].keep_indices

    # With vision_floor_ratio=0.25 (quota=1 on layer 0), expert 7 is guaranteed retention
    with_floor = select_experts_for_model(
        acc,
        SaliencyConfig(
            target_experts=4,
            method="la_reap",
            saliency_variant="total_mass",
            vision_floor_ratio=0.25,
            vision_floor_layers=(0,),
        ),
    )
    assert 7 in with_floor.layers[0].keep_indices
    assert with_floor.layers[0].vision_protected_indices == [7]


def test_profiler_hooks_and_npz_roundtrip_on_synthetic_model(tmp_path: Path) -> None:
    cfg = SyntheticInkling2Config()
    model = SyntheticInkling2Model(cfg)
    model.eval()
    spec = cfg.to_spec()

    with PassStratifiedProfiler(model, spec) as profiler:
        gen = torch.Generator().manual_seed(123)
        for _ in range(3):
            profiler.reset_pass_tracker()
            ids = torch.randint(0, cfg.vocab_size, (2, 16), generator=gen)
            vmask = torch.zeros(32, dtype=torch.bool)
            vmask[:8] = True
            profiler.set_vision_token_mask(vmask)
            with torch.no_grad():
                logits = model(ids)
            assert logits.shape == (2, 16, cfg.vocab_size)
            assert torch.isfinite(logits).all()

    acc = profiler.accumulator
    # Prelude layer 0 runs once per forward (3 * 32 = 96 tokens)
    assert int(acc.layers[0].total_tokens_per_pass[0]) == 96
    assert int(acc.layers[0].vision_total_tokens_per_pass[0]) == 24
    # Loop core layer 2 runs 3 passes per forward -> 96 tokens on EACH pass 0, 1, 2
    assert acc.layers[2].total_tokens_per_pass.tolist() == [96, 96, 96]

    # Save & reload roundtrip
    npz_path = acc.save(tmp_path / "stats.npz")
    reloaded = SaliencyAccumulator.load(npz_path)
    np.testing.assert_allclose(
        reloaded.layers[2].weighted_norm_sum,
        acc.layers[2].weighted_norm_sum,
    )
    np.testing.assert_array_equal(
        reloaded.layers[2].token_counts,
        acc.layers[2].token_counts,
    )

    sim = compute_cross_pass_similarity(reloaded, top_k=4)
    assert 2 in sim
    assert 3 in sim
    assert "cos_p0_p2" in sim[2]
