"""Pillar 5 — DSpark speculative decoding speedup & draft acceptance benchmark."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

WORKLOADS: dict[str, str] = {
    "prose": (
        "Explain clearly how looped mixture-of-experts transformers trade compute depth for "
        "parameter efficiency across recurrent core passes in 250 words."
    ),
    "new_code": (
        "Write a clean, fully typed Python implementation of an LRU cache with O(1) get/put "
        "using a doubly linked list and dictionary, including edge-case handling."
    ),
    "code_editing": (
        "Refactor the following Python function to eliminate quadratic string concatenation "
        "and add input validation:\n"
        "def join_csv(rows):\n"
        "    out = ''\n"
        "    for r in rows:\n"
        "        for i, v in enumerate(r):\n"
        "            if i > 0: out += ','\n"
        "            out += str(v)\n"
        "        out += '\\n'\n"
        "    return out\n"
    ),
    "json_agent": (
        "Emit a valid JSON array of 6 sequential browser agent actions (navigate, wait, click, "
        "type, click, extract) to search a documentation site and collect release notes."
    ),
}


def benchmark_server_workloads(
    server_url: str,
    label: str,
    *,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Benchmark decode tok/s and speculative stats across all 4 workloads against llama-server."""
    import httpx

    results: dict[str, Any] = {"label": label, "workloads": {}}
    for name, prompt in WORKLOADS.items():
        t0 = time.perf_counter()
        resp = httpx.post(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            json={
                "model": "inkling-2-mini",
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=180.0,
        )
        resp.raise_for_status()
        elapsed = time.perf_counter() - t0
        payload = resp.json()
        usage = payload.get("usage", {})
        timings = payload.get("timings", {})
        comp_tokens = int(usage.get("completion_tokens", timings.get("predicted_n", 0)))
        predicted_per_s = float(
            timings.get("predicted_per_second", comp_tokens / max(elapsed, 1e-6))
        )
        draft_n = int(timings.get("draft_n", 0))
        draft_accepted = int(timings.get("draft_n_accepted", 0))
        results["workloads"][name] = {
            "completion_tokens": comp_tokens,
            "wall_s": round(elapsed, 3),
            "decode_tok_s": round(predicted_per_s, 2),
            "draft_n": draft_n,
            "draft_n_accepted": draft_accepted,
            "acceptance_rate": round(draft_accepted / draft_n, 4) if draft_n > 0 else None,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark DSpark speculative decoding against llama-server"
    )
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--label", required=True, help="e.g. no_draft, draft_max_2, draft_max_3")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    res = benchmark_server_workloads(args.server_url, args.label, max_tokens=args.max_tokens)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
