"""Tests for YAML configs, Inkling 2 Mini spec parsing, and real/synthetic checkpoint inspection."""

from __future__ import annotations

from pathlib import Path

import yaml

from inkling_prune.arch.inkling2 import (
    LayerRole,
    LoopPassTracker,
    QuantPrecision,
    estimate_model_params,
    inspect_checkpoint,
    load_inkling2_spec,
)
from inkling_prune.arch.synthetic import SyntheticInkling2Config, save_synthetic_checkpoint
from inkling_prune.calibration.loader import load_calibration_recipe

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_model_yaml_matches_verified_constants() -> None:
    cfg = yaml.safe_load(
        (REPO_ROOT / "configs/models/inkling2_mini.yaml").read_text(encoding="utf-8")
    )
    arch = cfg["architecture"]
    assert cfg["upstream_repo"] == "thinkingmachines/Inkling-2-Mini"
    assert arch["hidden_size"] == 2304
    assert arch["intermediate_size"] == 1152
    assert arch["num_hidden_layers"] == 24
    assert arch["n_routed_experts"] == 128
    assert arch["num_experts_per_tok"] == 8
    assert arch["route_scale"] == 8.0
    assert arch["use_gate_bias"] is True
    assert arch["loop_config"]["core_start"] == 6
    assert arch["loop_config"]["core_end"] == 18
    assert arch["loop_config"]["num_passes"] == 3


def test_all_calibration_and_pruning_yamls_valid() -> None:
    for cal_file in sorted((REPO_ROOT / "configs/calibration").glob("*.yaml")):
        recipe = load_calibration_recipe(cal_file)
        assert recipe.num_samples > 0
        assert recipe.ngram_size == 13
        assert any(s.modality == "vision" for s in recipe.sources)

    for prune_file in sorted((REPO_ROOT / "configs/pruning").glob("*.yaml")):
        data = yaml.safe_load(prune_file.read_text(encoding="utf-8"))
        assert "name" in data
        assert data["target_experts"] in (48, 64, 80)


def test_synthetic_checkpoint_inspection(tmp_path: Path) -> None:
    cfg = SyntheticInkling2Config()
    ckpt_dir = save_synthetic_checkpoint(tmp_path / "synth", cfg)

    spec = load_inkling2_spec(ckpt_dir)
    assert spec.num_hidden_layers == 6
    assert spec.logical_layer_count == 10  # 2 prelude + 2*3 core + 2 coda
    assert spec.layer_role(0) == LayerRole.PRELUDE
    assert spec.layer_role(2) == LayerRole.LOOP_CORE
    assert spec.layer_role(5) == LayerRole.CODA

    report = inspect_checkpoint(ckpt_dir)
    assert report.is_valid, f"Errors: {report.errors}"
    assert report.quant_config_present is True
    assert report.quant_config_consistent is True
    # 4 NVFP4 layers * 8 sliced + 2 MXFP8 layers * 6 sliced = 44 sliced tensors
    assert len(report.sliced_tensors) == 44
    # 4 NVFP4 layers * 2 scalar outer_scale_denominator tensors = 8 verbatim MLP tensors
    assert len(report.verbatim_mlp_tensors) == 8
    assert report.layer_precisions[0] == QuantPrecision.NVFP4
    assert report.layer_precisions[5] == QuantPrecision.MXFP8


def test_loop_pass_tracker_and_param_estimates() -> None:
    cfg = SyntheticInkling2Config()
    spec = cfg.to_spec()
    tracker = LoopPassTracker(spec)

    assert tracker.next_pass(0) == 0
    assert tracker.next_pass(0) == 0
    assert [tracker.next_pass(2) for _ in range(6)] == [0, 1, 2, 0, 1, 2]
    assert tracker.calls_seen(2) == 6
    tracker.reset()
    assert tracker.calls_seen(2) == 0

    # Real Inkling 2 Mini param math check
    full_spec = (
        load_inkling2_spec(REPO_ROOT / ".cache/config.json")
        if (REPO_ROOT / ".cache/config.json").exists()
        else None
    )
    if full_spec is not None:
        est64 = estimate_model_params(full_spec, target_experts=64)
        assert abs(est64["expert_sparsity"] - 0.5) < 1e-6
        assert 14.0 <= est64["total_params_b"] <= 14.3

        # Verify against real cached upstream header if present locally
        hdr = REPO_ROOT / ".cache/safetensors_header.json"
        if hdr.exists():
            real_report = inspect_checkpoint(REPO_ROOT / ".cache", header_json=hdr)
            assert real_report.is_valid, f"Real upstream errors: {real_report.errors}"
            assert len(real_report.sliced_tensors) == 184
            assert len(real_report.verbatim_mlp_tensors) == 40
            assert real_report.layer_precisions[0] == QuantPrecision.NVFP4
            assert real_report.layer_precisions[19] == QuantPrecision.NVFP4
            assert real_report.layer_precisions[20] == QuantPrecision.MXFP8
            assert real_report.layer_precisions[23] == QuantPrecision.MXFP8
