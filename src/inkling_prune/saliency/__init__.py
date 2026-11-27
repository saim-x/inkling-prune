"""Pass-stratified & modality-aware LA-REAP saliency profiling and scoring."""

from inkling_prune.saliency.hooks import (
    LayerPassStats,
    PassStratifiedProfiler,
    SaliencyAccumulator,
)
from inkling_prune.saliency.metrics import (
    ExpertSelectionPlan,
    LayerSelection,
    SaliencyConfig,
    compute_layer_scores,
    select_experts_for_model,
)

__all__ = [
    "ExpertSelectionPlan",
    "LayerPassStats",
    "LayerSelection",
    "PassStratifiedProfiler",
    "SaliencyAccumulator",
    "SaliencyConfig",
    "compute_layer_scores",
    "select_experts_for_model",
]
