"""Tier-1 post-pruning recovery via cached teacher top-K KL distillation."""

from inkling_prune.healing.cache_teacher import TeacherLogprobCache, cache_teacher_topk_logits
from inkling_prune.healing.router_distill import (
    DEFAULT_TIER1_TRAIN_PATTERNS,
    Tier1HealingConfig,
    Tier1HealingResult,
    freeze_all_except_tier1,
    run_tier1_router_distillation,
)

__all__ = [
    "DEFAULT_TIER1_TRAIN_PATTERNS",
    "TeacherLogprobCache",
    "Tier1HealingConfig",
    "Tier1HealingResult",
    "cache_teacher_topk_logits",
    "freeze_all_except_tier1",
    "run_tier1_router_distillation",
]
