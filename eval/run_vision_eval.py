"""Pillar 3 — Local Playwright 5-task pixel-grounding browser trial (`coords` + `som` modes)."""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TASKS: tuple[dict[str, str], ...] = (
    {
        "id": "task1_checkout_btn",
        "title": "Checkout Confirmation",
        "target_label": "Complete Purchase",
        "html": """
        <html><body style="font-family:sans-serif;background:#f8fafc;padding:40px;">
        <h2>Order Summary</h2>
        <div style="display:flex;gap:24px;margin-top:40px;">
          <button id="cancel" style="padding:14px 24px;background:#64748b;color:#fff;border:none;border-radius:8px;">Cancel</button>
          <button id="target" style="padding:14px 24px;background:#2563eb;color:#fff;border:none;border-radius:8px;">Complete Purchase</button>
        </div></body></html>
        """,
    },
    {
        "id": "task2_settings_toggle",
        "title": "Security Settings",
        "target_label": "Enable 2FA",
        "html": """
        <html><body style="font-family:sans-serif;background:#0f172a;color:#f8fafc;padding:40px;">
        <h2>Account Security</h2>
        <div style="margin-top:80px;margin-left:220px;">
          <button id="target" style="padding:12px 22px;background:#10b981;color:#fff;border:none;border-radius:6px;">Enable 2FA</button>
        </div></body></html>
        """,
    },
    {
        "id": "task3_export_report",
        "title": "Analytics Toolbar",
        "target_label": "Download CSV",
        "html": """
        <html><body style="font-family:sans-serif;background:#ffffff;padding:30px;">
        <div style="display:flex;justify-content:space-between;border-bottom:1px solid #e2e8f0;padding-bottom:16px;">
          <strong>Q4 Telemetry</strong>
          <div>
            <button style="padding:10px 16px;margin-right:10px;">Refresh</button>
            <button id="target" style="padding:10px 16px;background:#0284c7;color:#fff;border:none;border-radius:6px;">Download CSV</button>
          </div>
        </div></body></html>
        """,
    },
    {
        "id": "task4_modal_confirm",
        "title": "Archive Confirmation",
        "target_label": "Confirm Archive",
        "html": """
        <html><body style="font-family:sans-serif;background:#e2e8f0;padding:60px;">
        <div style="background:#fff;padding:28px;border-radius:12px;width:360px;margin:60px auto;">
          <h3>Archive Project?</h3>
          <p>This action can be reversed later.</p>
          <button style="padding:10px 18px;margin-right:12px;">Keep Active</button>
          <button id="target" style="padding:10px 18px;background:#dc2626;color:#fff;border:none;border-radius:6px;">Confirm Archive</button>
        </div></body></html>
        """,
    },
    {
        "id": "task5_nav_deploy",
        "title": "Release Console",
        "target_label": "Deploy Production",
        "html": """
        <html><body style="font-family:sans-serif;background:#f1f5f9;padding:40px;">
        <nav style="display:flex;gap:16px;margin-bottom:50px;">
          <button style="padding:10px 18px;">Overview</button>
          <button style="padding:10px 18px;">Logs</button>
          <button style="padding:10px 18px;">Metrics</button>
        </nav>
        <div style="margin-top:90px;margin-left:300px;">
          <button id="target" style="padding:14px 26px;background:#7c3aed;color:#fff;border:none;border-radius:8px;">Deploy Production</button>
        </div></body></html>
        """,
    },
)

_COORD_RE = re.compile(r"\"x\"\s*:\s*(\d+(?:\.\d+)?)\s*,\s*\"y\"\s*:\s*(\d+(?:\.\d+)?)")
_SOM_ID_RE = re.compile(r"\"id\"\s*:\s*(\d+)|\[(\d+)\]")


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    mode: str
    passed: bool
    pred_x: float | None
    pred_y: float | None
    target_box: tuple[float, float, float, float]
    elapsed_s: float
    raw_reply: str
    pred_id: int | None = None
    target_id: int | None = None


def parse_xy_coords(reply: str) -> tuple[float | None, float | None]:
    """Extract `(x, y)` coordinates from a JSON or `(x, y)` coordinate reply."""
    m = _COORD_RE.search(reply)
    if m:
        return float(m.group(1)), float(m.group(2))
    nums = re.findall(r"\b(\d{2,4})\b", reply)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None, None


def parse_som_id(reply: str) -> int | None:
    """Extract a 1-based Set-of-Marks tag ID from JSON `{"id": N}` or `[N]`."""
    m = _SOM_ID_RE.search(reply)
    if m:
        return int(m.group(1) or m.group(2))
    nums = re.findall(r"\b(\d{1,2})\b", reply)
    return int(nums[0]) if nums else None


def run_playwright_vision_suite(
    server_url: str,
    output_json: Path,
    *,
    mode: str = "coords",
    viewport_width: int = 1280,
    viewport_height: int = 800,
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Run the 5-task Playwright pixel-grounding benchmark against an OpenAI-compatible llama-server."""
    import httpx
    from playwright.sync_api import sync_playwright

    outcomes: list[TaskOutcome] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": viewport_width, "height": viewport_height})

        for task in TASKS:
            page.set_content(task["html"])
            target_idx: int | None = None
            if mode == "som":
                target_idx = int(
                    page.evaluate(
                        """() => {
                        let targetIdx = -1;
                        document.querySelectorAll('button').forEach((btn, idx) => {
                          if (btn.id === 'target') targetIdx = idx + 1;
                          const r = btn.getBoundingClientRect();
                          const tag = document.createElement('div');
                          tag.textContent = '[' + (idx + 1) + ']';
                          tag.style.position = 'fixed';
                          tag.style.left = r.left + 'px';
                          tag.style.top = Math.max(0, r.top - 18) + 'px';
                          tag.style.background = '#facc15';
                          tag.style.color = '#000';
                          tag.style.fontSize = '12px';
                          tag.style.fontWeight = 'bold';
                          tag.style.padding = '1px 4px';
                          document.body.appendChild(tag);
                        });
                        return targetIdx;
                        }"""
                    )
                )
            box = page.locator("#target").bounding_box()
            assert box is not None
            bbox = (
                float(box["x"]),
                float(box["y"]),
                float(box["x"] + box["width"]),
                float(box["y"] + box["height"]),
            )
            png_bytes = page.screenshot(type="png")
            b64 = base64.b64encode(png_bytes).decode("ascii")

            if mode == "som":
                prompt = (
                    f"This screenshot has numbered yellow [N] tags above each button. "
                    f"Which tag number corresponds to the '{task['target_label']}' button? "
                    f'Reply ONLY with JSON {{"id": <tag_int>}}.'
                )
            elif mode == "coords_norm1000":
                prompt = (
                    f"Locate the center of the '{task['target_label']}' button in normalized "
                    f"[0, 1000] image coordinates where (0, 0) is top-left and (1000, 1000) is "
                    f'bottom-right. Reply ONLY with JSON {{"x": <0..1000_int>, "y": <0..1000_int>}}.'
                )
            else:
                prompt = (
                    f"This screenshot is {viewport_width}x{viewport_height} pixels. "
                    f"Locate the exact center of the '{task['target_label']}' button and reply "
                    f'ONLY with JSON {{"x": <center_x_int>, "y": <center_y_int>}}.'
                )
            t0 = time.perf_counter()
            resp = httpx.post(
                f"{server_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": "inkling-2-mini",
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"reasoning_effort": "none"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                                },
                            ],
                        }
                    ],
                },
                timeout=180.0,
            )
            resp.raise_for_status()
            elapsed = time.perf_counter() - t0
            msg = resp.json()["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or "").strip()
            reply = content if content else reasoning
            px: float | None = None
            py: float | None = None
            pred_id: int | None = None
            if mode == "som":
                pred_id = parse_som_id(reply)
                hit = pred_id is not None and target_idx is not None and pred_id == target_idx
            else:
                rx, ry = parse_xy_coords(reply)
                if rx is not None and ry is not None:
                    if mode == "coords_norm1000":
                        px = round(rx * viewport_width / 1000.0, 2)
                        py = round(ry * viewport_height / 1000.0, 2)
                    else:
                        px, py = rx, ry
                hit = (
                    px is not None
                    and py is not None
                    and bbox[0] <= px <= bbox[2]
                    and bbox[1] <= py <= bbox[3]
                )
            outcomes.append(
                TaskOutcome(
                    task_id=task["id"],
                    mode=mode,
                    passed=hit,
                    pred_x=px,
                    pred_y=py,
                    target_box=bbox,
                    elapsed_s=elapsed,
                    raw_reply=reply,
                    pred_id=pred_id,
                    target_id=target_idx,
                )
            )
        browser.close()

    passed_count = sum(1 for o in outcomes if o.passed)
    mean_s = sum(o.elapsed_s for o in outcomes) / max(len(outcomes), 1)
    summary: dict[str, Any] = {
        "mode": mode,
        "viewport": [viewport_width, viewport_height],
        "tasks_total": len(outcomes),
        "tasks_passed": passed_count,
        "pass_rate": round(passed_count / max(len(outcomes), 1), 4),
        "mean_seconds_per_step": round(mean_s, 3),
        "outcomes": [
            {
                "task_id": o.task_id,
                "passed": o.passed,
                "pred_x": o.pred_x,
                "pred_y": o.pred_y,
                "pred_id": o.pred_id,
                "target_id": o.target_id,
                "target_box": list(o.target_box),
                "elapsed_s": round(o.elapsed_s, 3),
                "raw_reply": o.raw_reply[:240],
            }
            for o in outcomes
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-task Playwright pixel-grounding suite")
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--mode", choices=("coords", "coords_norm1000", "som"), default="coords")
    parser.add_argument("--viewport-width", type=int, default=1280)
    parser.add_argument("--viewport-height", type=int, default=800)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=Path("results/vision_playwright.json"))
    args = parser.parse_args()
    res = run_playwright_vision_suite(
        args.server_url,
        args.output,
        mode=args.mode,
        viewport_width=args.viewport_width,
        viewport_height=args.viewport_height,
        max_tokens=args.max_tokens,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
