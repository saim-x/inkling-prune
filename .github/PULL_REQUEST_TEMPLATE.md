## Summary
Describe what this PR changes and why.

## Checklist
- [ ] `uv run ruff check src tests` passes with 0 warnings
- [ ] `uv run ruff format --check src tests` passes
- [ ] `uv run mypy src` passes
- [ ] `uv run pytest` passes (including synthetic looped-MoE tests)
- [ ] Any updated benchmark tables were generated from raw JSON logs in `results/` (no hand-edited numbers)
- [ ] No tokens, secrets, or large weight binaries are tracked in git
