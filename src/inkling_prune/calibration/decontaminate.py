"""13-gram exact match + normalized substring decontamination gate for calibration data."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]+")


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for robust n-gram matching."""
    lowered = text.lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", no_punct).strip()


def extract_word_ngrams(normalized_text: str, n: int = 13) -> set[str]:
    """Return the set of contiguous word n-grams from normalized text."""
    words = normalized_text.split()
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


@dataclass
class DecontaminationReport:
    """Auditable summary of decontamination filtering logged in `pruning_manifest.json`."""

    ngram_size: int
    total_input_samples: int
    retained_samples: int
    removed_samples: int
    benchmark_reference_count: int
    indexed_ngrams: int
    removed_by_benchmark: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ngram_size": self.ngram_size,
            "total_input_samples": self.total_input_samples,
            "retained_samples": self.retained_samples,
            "removed_samples": self.removed_samples,
            "benchmark_reference_count": self.benchmark_reference_count,
            "indexed_ngrams": self.indexed_ngrams,
            "removed_by_benchmark": dict(sorted(self.removed_by_benchmark.items())),
        }


class NgramDecontaminator:
    """Fast 13-gram and normalized substring filter against evaluation benchmarks."""

    def __init__(
        self,
        ngram_size: int = 13,
        min_substring_chars: int = 64,
    ) -> None:
        if ngram_size < 3:
            raise ValueError(f"ngram_size must be >= 3, got {ngram_size}")
        self.ngram_size = ngram_size
        self.min_substring_chars = min_substring_chars
        self._ngram_to_bench: dict[str, str] = {}
        self._short_refs: list[tuple[str, str]] = []
        self._ref_count = 0

    def add_benchmark_texts(self, benchmark_name: str, texts: Iterable[str]) -> int:
        """Index reference prompts/solutions from an evaluation benchmark."""
        added = 0
        for raw in texts:
            norm = normalize_text(raw)
            if not norm:
                continue
            self._ref_count += 1
            added += 1
            ngrams = extract_word_ngrams(norm, self.ngram_size)
            if ngrams:
                for ng in ngrams:
                    self._ngram_to_bench.setdefault(ng, benchmark_name)
            elif len(norm) >= self.min_substring_chars:
                self._short_refs.append((norm, benchmark_name))
        return added

    def check_contamination(self, text: str) -> str | None:
        """Return the matching benchmark name if `text` is contaminated, else `None`."""
        norm = normalize_text(text)
        if not norm:
            return None

        for ng in extract_word_ngrams(norm, self.ngram_size):
            hit = self._ngram_to_bench.get(ng)
            if hit is not None:
                return hit

        for ref_norm, bench_name in self._short_refs:
            if ref_norm in norm:
                return bench_name

        return None

    def filter_texts(self, texts: Iterable[str]) -> tuple[list[str], DecontaminationReport]:
        """Filter an iterable of candidate calibration strings and return clean texts + report."""
        kept: list[str] = []
        removed_by_bench: dict[str, int] = {}
        total = 0

        for txt in texts:
            total += 1
            hit = self.check_contamination(txt)
            if hit is not None:
                removed_by_bench[hit] = removed_by_bench.get(hit, 0) + 1
            else:
                kept.append(txt)

        report = DecontaminationReport(
            ngram_size=self.ngram_size,
            total_input_samples=total,
            retained_samples=len(kept),
            removed_samples=total - len(kept),
            benchmark_reference_count=self._ref_count,
            indexed_ngrams=len(self._ngram_to_bench),
            removed_by_benchmark=removed_by_bench,
        )
        return kept, report
