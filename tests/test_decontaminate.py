"""Tests for 13-gram decontamination and deterministic multimodal calibration shard building."""

from __future__ import annotations

from pathlib import Path

from inkling_prune.calibration.decontaminate import NgramDecontaminator, normalize_text
from inkling_prune.calibration.loader import (
    load_calibration_recipe,
    load_calibration_samples,
    save_calibration_shard,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_decontaminator_catches_13gram_and_short_substring_leaks() -> None:
    decontam = NgramDecontaminator(ngram_size=13, min_substring_chars=40)
    eval_prompt = (
        "Write a Python function to compute the greatest common divisor of two positive integers "
        "using Euclid's iterative remainder algorithm cleanly."
    )
    short_prompt = "Find the exact sum of all prime numbers strictly less than forty two today"
    decontam.add_benchmark_texts("humaneval_plus", [eval_prompt])
    decontam.add_benchmark_texts("gsm8k", [short_prompt])

    candidates = [
        # Exact 13-gram leak with different casing and punctuation
        "Prefix text: WRITE A PYTHON FUNCTION, TO COMPUTE THE GREATEST COMMON DIVISOR OF TWO POSITIVE INTEGERS! Suffix.",
        # Short normalized substring leak
        "Question: Find the exact sum of all prime numbers strictly less than forty two today!",
        # Clean unrelated text
        "Looped mixture of experts models reuse core transformer weights across multiple reasoning passes.",
    ]

    kept, report = decontam.filter_texts(candidates)
    assert len(kept) == 1
    assert "Looped mixture" in kept[0]
    assert report.removed_samples == 2
    assert report.removed_by_benchmark["humaneval_plus"] == 1
    assert report.removed_by_benchmark["gsm8k"] == 1


def test_deterministic_offline_calibration_shard_with_vision_images(tmp_path: Path) -> None:
    recipe = load_calibration_recipe(REPO_ROOT / "configs/calibration/general_multimodal.yaml")
    decontam = NgramDecontaminator(ngram_size=13)
    decontam.add_benchmark_texts(
        "gsm8k",
        [
            "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins."
        ],
    )

    img_dir = tmp_path / "ui_imgs"
    samples, report = load_calibration_samples(
        recipe,
        offline_synthetic=True,
        image_dir=img_dir,
        max_samples=20,
        decontaminator=decontam,
    )
    assert len(samples) == 20
    assert report.removed_samples == 0
    vision_samples = [s for s in samples if s.modality == "vision"]
    assert len(vision_samples) >= 2
    assert all(s.image_path is not None and Path(s.image_path).exists() for s in vision_samples)

    meta1 = save_calibration_shard(samples, report, tmp_path / "shard1.jsonl")
    meta2 = save_calibration_shard(samples, report, tmp_path / "shard2.jsonl")
    assert meta1["sha256"] == meta2["sha256"]
    assert normalize_text("Hello,   WORLD!!") == "hello world"
