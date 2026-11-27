"""Direct side-by-side comparison helper vs unpruned CPU-offloaded 12 GB baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def build_comparison_summary(
    la_reap_bench_json: Path,
    dspark_jsons: list[Path],
    output_json: Path,
) -> dict[str, Any]:
    """Combine verified local RTX 3060 12 GB telemetry JSONs into a clean comparison artifact."""
    bench = json.loads(la_reap_bench_json.read_text(encoding="utf-8"))
    dspark_runs = [json.loads(p.read_text(encoding="utf-8")) for p in dspark_jsons if p.exists()]

    summary: dict[str, Any] = {
        "la_reap_bench": bench,
        "dspark_runs": dspark_runs,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble verified 12 GB comparison JSON")
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--dspark", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=Path("results/comparison_12gb.json"))
    args = parser.parse_args()
    build_comparison_summary(args.bench, args.dspark, args.output)
    print(f"Wrote comparison summary to {args.output}")


if __name__ == "__main__":
    main()
