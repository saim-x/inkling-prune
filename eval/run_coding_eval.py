"""Coding evaluation (`evalplus` HumanEval+/MBPP+) + 100-prompt JSON tool-call schema check."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {"name": "search_code", "required": ("query", "path")},
    {"name": "run_tests", "required": ("target", "verbose")},
    {"name": "edit_file", "required": ("file_path", "line_start", "replacement")},
    {"name": "fetch_metrics", "required": ("service", "window_minutes")},
)


@dataclass(frozen=True)
class ToolSchemaEvalResult:
    """Result of evaluating structured JSON function-calling adherence."""

    total_prompts: int
    valid_json_count: int
    valid_schema_count: int
    adherence_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_prompts": self.total_prompts,
            "valid_json_count": self.valid_json_count,
            "valid_schema_count": self.valid_schema_count,
            "adherence_rate": round(self.adherence_rate, 4),
        }


def validate_tool_call_response(raw_text: str, expected_tool: str, required_args: tuple[str, ...]) -> tuple[bool, bool]:
    """Check whether `raw_text` contains valid JSON matching `expected_tool` and `required_args`."""
    text = raw_text.strip()
    if "```" in text:
        parts = text.split("```")
        for chunk in parts:
            cleaned = chunk.removeprefix("json").strip()
            if cleaned.startswith("{"):
                text = cleaned
                break
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return False, False

    if not isinstance(parsed, dict):
        return True, False
    tool_name = parsed.get("tool") or parsed.get("name")
    arguments = parsed.get("arguments") or parsed.get("args")
    if tool_name != expected_tool or not isinstance(arguments, dict):
        return True, False
    return True, all(req in arguments for req in required_args)


def generate_tool_call_prompts(n: int = 100) -> list[dict[str, Any]]:
    """Build `n` deterministic multi-tool JSON schema prompts."""
    prompts: list[dict[str, Any]] = []
    for i in range(n):
        schema = TOOL_SCHEMAS[i % len(TOOL_SCHEMAS)]
        req_list = ", ".join(schema["required"])
        prompts.append(
            {
                "id": f"tool_{i:03d}",
                "expected_tool": schema["name"],
                "required_args": tuple(schema["required"]),
                "prompt": (
                    f"Output ONLY a single JSON object with keys 'tool' and 'arguments' calling "
                    f"'{schema['name']}' with required arguments ({req_list}) for task #{i}."
                ),
            }
        )
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or run coding & tool-call schema evals")
    parser.add_argument("--dump-tool-prompts", type=Path, default=None)
    args = parser.parse_args()
    if args.dump_tool_prompts is not None:
        prompts = generate_tool_call_prompts(100)
        args.dump_tool_prompts.parent.mkdir(parents=True, exist_ok=True)
        args.dump_tool_prompts.write_text(
            json.dumps(prompts, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Wrote {len(prompts)} tool-call schema prompts to {args.dump_tool_prompts}")


if __name__ == "__main__":
    main()
