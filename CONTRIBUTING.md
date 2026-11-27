# Contributing to `inkling-prune`

Thank you for contributing to `inkling-prune`! We maintain a strict engineering and scientific
quality bar so that every pruning recipe, quantization preset, and benchmark number is
independently reproducible.

## Development Setup

```bash
uv sync --extra dev
uv run ruff check src tests
uv run mypy src
uv run pytest
```

> **Windows / Disk Note:** Set `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, and `PLAYWRIGHT_BROWSERS_PATH`
> to a drive with ample free space (e.g., `D:\projects\inkling-prune\.cache\...`).

## Code Quality Standards

- **Formatting & Linting:** `ruff check` and `ruff format --check` must pass with 0 warnings.
- **Static Typing:** `mypy src` must pass cleanly.
- **Tests:** Every algorithm change must include unit or synthetic-model integration tests in
  `tests/` that run cleanly on CPU without network access.
- **No Unverified Metrics:** Never hand-edit benchmark tables in `README.md` or
  `docs/TECHNICAL_REPORT.md`. Always commit raw JSON logs under `results/` and regenerate
  tables via `eval/summarize_tables.py`.

## Submitting Hardware Benchmarks

Use the **Hardware Benchmark** issue template to share RTX 3060 / 4060 / 4070 / Apple Silicon
telemetry generated with `inkling-prune bench`.
