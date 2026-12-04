"""Zero-silent-gibberish smoke check for GGUF conversions and quantizations.

Detects broken Inkling 2 `.scale`/looped-layer builds immediately via:
- NaN / Inf / replacement-character checks
- Character Shannon entropy & degenerate repetition loop checks
- Expected factual anchor verification on deterministic greedy decode (`temp=0`)
"""

from __future__ import annotations

import math
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_GREEDY_PROMPTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Write a Python function `is_prime(n: int) -> bool` that returns True if n is prime.",
        ("def ", "is_prime", "return"),
    ),
    (
        "What is the capital of France? Answer in one short sentence.",
        ("paris",),
    ),
    (
        "Compute 17 * 23 step by step and give the final integer answer.",
        ("391",),
    ),
)


@dataclass
class SanityCheckResult:
    """Structured result of a GGUF greedy decode & entropy/gibberish check."""

    passed: bool
    char_entropy: float
    max_ngram_repeat_ratio: float
    contains_nan_or_replacement: bool
    missing_anchors: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    sample_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "char_entropy": self.char_entropy,
            "max_ngram_repeat_ratio": self.max_ngram_repeat_ratio,
            "contains_nan_or_replacement": self.contains_nan_or_replacement,
            "missing_anchors": list(self.missing_anchors),
            "reasons": list(self.reasons),
            "sample_output": self.sample_output[:500],
        }


def compute_char_entropy(text: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not text:
        return 0.0
    counts = Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def compute_max_ngram_repeat_ratio(text: str, n: int = 4) -> float:
    """Return fraction of n-grams occupied by the single most frequent word n-gram."""
    words = text.lower().split()
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    most_common = Counter(ngrams).most_common(1)[0][1]
    return most_common / len(ngrams)


def assess_generated_text(
    text: str,
    expected_anchors: tuple[str, ...] = (),
    *,
    min_chars: int = 12,
    min_entropy: float = 2.0,
    max_entropy: float = 6.2,
    max_repeat_ratio: float = 0.35,
) -> SanityCheckResult:
    """Inspect a generated string for silent gibberish, NaNs, or collapse."""
    stripped = text.strip()
    reasons: list[str] = []

    has_bad_markers = ("\ufffd" in stripped) or ("nan" in stripped.lower().split())
    if has_bad_markers:
        reasons.append("Output contains Unicode replacement char or literal NaN token")

    if len(stripped) < min_chars:
        reasons.append(f"Output too short ({len(stripped)} < {min_chars} chars)")

    entropy = compute_char_entropy(stripped)
    if len(stripped) >= min_chars and not (min_entropy <= entropy <= max_entropy):
        reasons.append(
            f"Abnormal char entropy {entropy:.2f} outside [{min_entropy}, {max_entropy}]"
        )

    repeat_ratio = compute_max_ngram_repeat_ratio(stripped, n=4)
    if repeat_ratio > max_repeat_ratio:
        reasons.append(
            f"Degenerate repetition detected (4-gram ratio {repeat_ratio:.2f} > {max_repeat_ratio})"
        )

    lowered = stripped.lower()
    missing = [a for a in expected_anchors if a.lower() not in lowered]
    if missing:
        reasons.append(f"Missing expected factual/code anchors: {missing}")

    return SanityCheckResult(
        passed=len(reasons) == 0,
        char_entropy=entropy,
        max_ngram_repeat_ratio=repeat_ratio,
        contains_nan_or_replacement=has_bad_markers,
        missing_anchors=missing,
        reasons=reasons,
        sample_output=stripped,
    )


def run_llama_cli_sanity(
    llama_bin: Path | str,
    model_gguf: Path | str,
    *,
    prompt: str = DEFAULT_GREEDY_PROMPTS[0][0],
    expected_anchors: tuple[str, ...] = DEFAULT_GREEDY_PROMPTS[0][1],
    n_predict: int = 384,
    n_gpu_layers: int = 99,
    timeout_sec: int = 300,
) -> SanityCheckResult:
    """Execute deterministic single-turn chat generation (`--temp 0 --jinja -st`) and check output."""
    cmd = [
        str(llama_bin),
        "-m",
        str(model_gguf),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        "4096",
        "-fa",
        "on",
        "--jinja",
        "-st",
        "--temp",
        "0",
        "-n",
        str(n_predict),
        "--no-display-prompt",
        "-p",
        prompt,
    ]
    proc = subprocess.run(
        cmd,
        check=True,
        text=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout_sec,
    )
    return assess_generated_text(proc.stdout, expected_anchors=expected_anchors)
