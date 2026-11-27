"""Surgical direct-tensor slicing, post-slice validation, and deterministic manifests."""

from inkling_prune.pruning.manifest import (
    build_pruning_manifest,
    compute_file_sha256,
    verify_sha256sums,
    write_sha256sums,
)
from inkling_prune.pruning.slicer import SliceResult, slice_checkpoint
from inkling_prune.pruning.validator import ValidationReport, validate_pruned_checkpoint

__all__ = [
    "SliceResult",
    "ValidationReport",
    "build_pruning_manifest",
    "compute_file_sha256",
    "slice_checkpoint",
    "validate_pruned_checkpoint",
    "verify_sha256sums",
    "write_sha256sums",
]
