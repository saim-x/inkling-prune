"""End-to-end Typer CLI tests and edge-case coverage for core LA-REAP & pruning modules."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from inkling_prune.arch.inkling2 import (
    Inkling2Spec,
    inspect_checkpoint,
    read_safetensors_header,
)
from inkling_prune.arch.synthetic import SyntheticInkling2Config, save_synthetic_checkpoint
from inkling_prune.cli import app
from inkling_prune.pruning.manifest import verify_sha256sums
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.saliency.hooks import SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cli_end_to_end_synthetic_workflow(tmp_path: Path) -> None:
    """Exercise version -> make-synthetic -> inspect -> profile -> prune -> validate -> build-calib -> export-gguf."""
    r_ver = runner.invoke(app, ["version"])
    assert r_ver.exit_code == 0
    assert "inkling-prune" in r_ver.stdout

    synth_dir = tmp_path / "synth_ckpt"
    r_make = runner.invoke(app, ["make-synthetic", str(synth_dir)])
    assert r_make.exit_code == 0

    r_insp = runner.invoke(app, ["inspect", str(synth_dir), "--json"])
    assert r_insp.exit_code == 0
    insp_data = json.loads(r_insp.stdout)
    assert insp_data["is_valid"] is True
    assert insp_data["sliced_tensor_count"] == 44

    stats_path = tmp_path / "stats.npz"
    r_prof = runner.invoke(
        app,
        ["profile", "--synthetic", "--num-batches", "2", "--seq-len", "16", "-o", str(stats_path)],
    )
    assert r_prof.exit_code == 0
    assert stats_path.exists()

    pruned_dir = tmp_path / "pruned_8e"
    r_prune = runner.invoke(
        app,
        [
            "prune",
            "--source",
            str(synth_dir),
            "--stats",
            str(stats_path),
            "--output",
            str(pruned_dir),
            "--target-experts",
            "8",
            "--method",
            "la_reap",
        ],
    )
    assert r_prune.exit_code == 0, r_prune.stdout

    r_val = runner.invoke(app, ["validate", str(pruned_dir), "--expected-experts", "8"])
    assert r_val.exit_code == 0
    assert json.loads(r_val.stdout)["passed"] is True

    calib_out = tmp_path / "calib.jsonl"
    r_cal = runner.invoke(
        app,
        [
            "build-calib",
            str(REPO_ROOT / "configs/calibration/general_multimodal.yaml"),
            "-o",
            str(calib_out),
            "--offline-synthetic",
            "--max-samples",
            "10",
        ],
    )
    assert r_cal.exit_code == 0
    assert calib_out.exists()

    r_gguf = runner.invoke(
        app,
        [
            "export-gguf",
            "--recipes",
            str(REPO_ROOT / "configs/quant/la_gguf_recipes.yaml"),
            "--recipe",
            "LA-Q4_Mix",
            "--dry-run",
        ],
    )
    assert r_gguf.exit_code == 0
    assert "llama-quantize" in r_gguf.stdout

    r_srv = runner.invoke(
        app,
        [
            "serve-cmd",
            "--llama-server",
            "llama-server",
            "--model",
            "model.gguf",
            "--mmproj",
            "mmproj.gguf",
            "--draft",
            "dspark.gguf",
        ],
    )
    assert r_srv.exit_code == 0
    assert "--spec-type draft-dspark" in r_srv.stdout


def test_pooled_reap_variants_and_saliency_validation_errors() -> None:
    spec = Inkling2Spec(
        hidden_size=16,
        intermediate_size=8,
        num_hidden_layers=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        core_start=1,
        core_end=2,
        num_passes=3,
    )
    acc = SaliencyAccumulator(spec)
    idx = np.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=np.int64)
    w = np.full((4, 2), 4.0, dtype=np.float64)
    norms = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, 0.5], [0.1, 0.1]], dtype=np.float64)
    acc.update(0, 0, idx, w, norms)
    for p in range(3):
        acc.update(1, p, idx, w, norms)

    for variant in ("mean", "total_mass", "hybrid"):
        plan = select_experts_for_model(
            acc,
            SaliencyConfig(
                target_experts=4,
                method="pooled_reap",
                saliency_variant=variant,  # type: ignore[arg-type]
                vision_floor_ratio=0.0,
            ),
        )
        assert len(plan.layers[1].keep_indices) == 4

    with pytest.raises(ValueError, match="pass_idx"):
        acc.update(0, 2, idx, w, norms)

    with pytest.raises(ValueError, match="target_experts"):
        select_experts_for_model(acc, SaliencyConfig(target_experts=1))


def test_validator_and_manifest_detect_corrupted_checkpoints(tmp_path: Path) -> None:
    cfg = SyntheticInkling2Config()
    ckpt = save_synthetic_checkpoint(tmp_path / "ckpt", cfg)

    # read_safetensors_header helper check
    hdr = read_safetensors_header(ckpt / "model-00001-of-00001.safetensors")
    assert "model.llm.layers.0.mlp.gate.bias" in hdr

    # Corrupt a tensor with NaN and verify validator catches it
    bad_dir = tmp_path / "nan_ckpt"
    save_synthetic_checkpoint(bad_dir, cfg)
    shard = bad_dir / "model-00001-of-00001.safetensors"
    save_file({"model.llm.layers.0.mlp.gate.bias": torch.tensor([float("nan")] * 16)}, str(shard))
    rep = validate_pruned_checkpoint(bad_dir, expected_experts=16)
    assert not rep.passed
    assert "model.llm.layers.0.mlp.gate.bias" in rep.nan_or_inf_tensors

    # Empty dir triggers inspection error cleanly
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "config.json").write_text(
        (ckpt / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    insp = inspect_checkpoint(empty)
    assert not insp.is_valid

    # Missing SHA256SUMS detected
    ok, errs = verify_sha256sums(empty)
    assert not ok
    assert errs
