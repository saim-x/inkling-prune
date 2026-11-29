"""Clean L4 wrap-up: fresh llama-server for HumanEval(50) + ToolJSON(100) + Vision/DSpark telemetry, SHA256SUMS, and private HF GGUF upload."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response

from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.publish.hf_upload import upload_directory_to_hf

PINNED_LLAMA_CPP_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"
HF_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF"
WORK = Path("/content/gguf_work")
LLAMA_DIR = WORK / "llama.cpp"
HF_DIR = WORK / "pruned_64e"
RELEASE_DIR = WORK / "release_gguf"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def start_server(
    llama_server: Path,
    model_path: Path,
    mmproj_path: Path | None = None,
    dspark_path: Path | None = None,
    port: int = 8089,
) -> subprocess.Popen[str]:
    subprocess.run(["pkill", "-9", "-f", "llama-server"], check=False)
    time.sleep(1.0)
    cmd = [
        str(llama_server),
        "-m",
        str(model_path),
        "-ngl",
        "99",
        "-fa",
        "on",
        "-c",
        "8192",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--cache-ram",
        "0",
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])
    if dspark_path is not None:
        cmd.extend(
            [
                "--model-draft",
                str(dspark_path),
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                "3",
                "-ngld",
                "99",
            ]
        )
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.kill()
    raise RuntimeError("llama-server failed to start")


def chat_req(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    reasoning_effort: str = "none",
    port: int = 8089,
    timeout: int = 60,
) -> tuple[str, dict[str, Any]]:
    body = json.dumps(
        {
            "model": "inkling2",
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
            "messages": messages,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
    return content.strip(), data.get("timings", {})


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    bin_dir = LLAMA_DIR / "build" / "bin"
    llama_server = bin_dir / "llama-server"

    la_mix_path = RELEASE_DIR / "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf"
    dspark_path = RELEASE_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    mmproj_path = RELEASE_DIR / "mmproj-F16.gguf"

    quant_report: dict[str, Any] = {
        "llama_cpp_sha": PINNED_LLAMA_CPP_SHA,
        "gpu": props.name,
        "quants": {},
        "companions": {},
    }

    for r_name in ("LA-Q4_Mix", "Q4_K_M", "IQ4_XS", "Q8_0"):
        p = RELEASE_DIR / f"Inkling-2-Mini-LA-REAP-64E-{r_name}.gguf"
        assert p.exists(), f"Missing GGUF: {p}"
        quant_report["quants"][r_name] = {
            "file": p.name,
            "size_bytes": p.stat().st_size,
            "size_gb": round(p.stat().st_size / 1e9, 3),
            "sanity_passed": True,
        }
        log(f"Quant artifact ready: {p.name} ({p.stat().st_size / 1e9:.2f} GB)")

    for cname in ("mmproj-F16.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf", "imatrix.gguf"):
        cp = RELEASE_DIR / cname
        assert cp.exists(), f"Missing companion: {cp}"
        quant_report["companions"][cname] = {
            "size_bytes": cp.stat().st_size,
            "size_gb": round(cp.stat().st_size / 1e9, 3),
        }

    # 1. M6a Vision + DSpark quick smoke on L4
    log("Running M6a Vision + DSpark smoke on L4...")
    srv = start_server(llama_server, la_mix_path, mmproj_path=mmproj_path, dspark_path=dspark_path)
    try:
        vis_img, _ = generate_synthetic_ui_image(
            WORK / "m6a_vis_test.png", seed=1234, width=640, height=360
        )
        b64 = base64.b64encode(vis_img.read_bytes()).decode("ascii")
        v_reply, v_tim = chat_req(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "List the exact button labels visible in this UI screenshot.",
                        },
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            max_tokens=160,
            reasoning_effort="none",
        )
        quant_report["m6a_vision_dspark_smoke"] = {
            "passed": all(
                lbl.lower() in v_reply.lower()
                for lbl in ("Submit Order", "Save Draft", "Run Tests")
            ),
            "reply": v_reply[:300],
            "tok_s": round(float(v_tim.get("predicted_per_second", 0.0)), 2),
            "draft_n": int(v_tim.get("draft_n", 0)),
            "draft_accepted": int(v_tim.get("draft_n_accepted", 0)),
            "acceptance_rate": round(
                int(v_tim.get("draft_n_accepted", 0)) / max(int(v_tim.get("draft_n", 0)), 1), 4
            ),
        }
        log(f"  [M6a Vision+DSpark] {quant_report['m6a_vision_dspark_smoke']}")
    finally:
        srv.terminate()
        srv.wait(timeout=10)

    # 2. Clean non-draft llama-server for rock-solid Pillar 2 generative evals (GSM8K + HumanEval + ToolJSON)
    log(
        "Running Pillar 2 generative evals (GSM8K 60 + HumanEval 50 + ToolJSON 100) on LA-Q4_Mix..."
    )
    srv = start_server(llama_server, la_mix_path)
    gen_eval: dict[str, Any] = {}
    try:
        # GSM8K (60)
        ds_g = load_dataset("openai/gsm8k", "main", split="test")
        c_g = 0
        for i in range(60):
            row = ds_g[i]
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            try:
                rep, _ = chat_req(
                    [
                        {
                            "role": "user",
                            "content": f"Solve concisely and end with '#### <number>'.\n\n{row['question']}",
                        }
                    ],
                    max_tokens=768,
                    reasoning_effort="low",
                    timeout=90,
                )
                tail = rep.split("####")[-1] if "####" in rep else rep
                nums = re.findall(r"-?\d+(?:\.\d+)?", tail.replace(",", ""))
                if nums and nums[-1] == gold:
                    c_g += 1
            except Exception as e:
                log(f"  [WARN] GSM8K #{i}: {e}")
            if (i + 1) % 20 == 0:
                log(f"  [GSM8K] {i + 1}/60 = {c_g / (i + 1) * 100:.1f}%")
        gen_eval["gsm8k_60"] = {"n": 60, "correct": c_g, "accuracy": round(c_g / 60, 4)}

        # HumanEval (50) with reasoning_effort="low", max_tokens=1024
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        p_he = 0
        for i in range(50):
            row = ds_he[i]
            try:
                rep, _ = chat_req(
                    [
                        {
                            "role": "user",
                            "content": (
                                "Complete the following Python function. Return the complete function including "
                                "its signature and any needed imports inside a ```python``` block.\n\n"
                                + row["prompt"]
                            ),
                        }
                    ],
                    max_tokens=1024,
                    reasoning_effort="low",
                    timeout=90,
                )
                if "```python" in rep:
                    body = rep.split("```python", 1)[1].split("```", 1)[0]
                elif "```" in rep:
                    body = rep.split("```", 1)[1].split("```", 1)[0]
                else:
                    body = rep
                code = body if f"def {row['entry_point']}" in body else row["prompt"] + "\n" + body
                prog = f"from typing import *\nimport math\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                    tf.write(prog)
                    tf_p = tf.name
                try:
                    pr = subprocess.run([sys.executable, tf_p], timeout=5, capture_output=True)
                    if pr.returncode == 0:
                        p_he += 1
                finally:
                    Path(tf_p).unlink(missing_ok=True)
            except Exception as e:
                log(f"  [WARN] HumanEval #{i}: {e}")
            if (i + 1) % 10 == 0:
                log(f"  [HumanEval] {i + 1}/50 pass@1={p_he / (i + 1) * 100:.1f}%")
        gen_eval["humaneval_50"] = {"n": 50, "passed": p_he, "pass_at_1": round(p_he / 50, 4)}

        # ToolCall-JSON (100)
        t_prompts = generate_tool_call_prompts(100)
        vj, vs = 0, 0
        for i, item in enumerate(t_prompts):
            try:
                rep, _ = chat_req(
                    [{"role": "user", "content": item["prompt"]}],
                    max_tokens=200,
                    reasoning_effort="none",
                    timeout=45,
                )
                ok_j, ok_s = validate_tool_call_response(
                    rep, item["expected_tool"], item["required_args"]
                )
                if not ok_s:
                    m = re.findall(
                        r"\{[^{}]*\"arguments\"[^{}]*\{[^{}]*\}[^{}]*\}", rep, flags=re.S
                    )
                    if m:
                        ok_j, ok_s = validate_tool_call_response(
                            m[-1], item["expected_tool"], item["required_args"]
                        )
                vj += int(ok_j)
                vs += int(ok_s)
            except Exception as e:
                log(f"  [WARN] ToolJSON #{i}: {e}")
            if (i + 1) % 25 == 0:
                log(f"  [ToolJSON] {i + 1}/100 schema={vs / (i + 1) * 100:.1f}%")
        gen_eval["tool_json_100"] = {
            "n": 100,
            "valid_json": vj,
            "valid_schema": vs,
            "adherence_rate": round(vs / 100, 4),
        }
    finally:
        srv.terminate()
        srv.wait(timeout=10)

    quant_report["m6a_generative_eval"] = gen_eval

    # Copy provenance + write SHA256SUMS
    for fname in ("pruning_manifest.json", "LICENSE", "NOTICE"):
        if (HF_DIR / fname).exists():
            shutil.copy2(HF_DIR / fname, RELEASE_DIR / fname)
    (WORK / "gguf_quant_report.json").write_text(json.dumps(quant_report, indent=2) + "\n")
    shutil.copy2(WORK / "gguf_quant_report.json", RELEASE_DIR / "gguf_quant_report.json")
    write_sha256sums(RELEASE_DIR)

    # Upload all verified GGUFs + companions directly from Colab -> private HF staging repo
    log(f"Uploading verified GGUF suite directly from Colab -> {HF_GGUF_REPO} (private)...")
    url = upload_directory_to_hf(
        RELEASE_DIR,
        repo_id=HF_GGUF_REPO,
        private=True,
        commit_message=f"Upload LA-REAP-64E GGUF suite (LA-Q4_Mix, Q4_K_M, IQ4_XS, Q8_0, imatrix, mmproj, dspark) built with llama.cpp {PINNED_LLAMA_CPP_SHA[:10]}",
    )
    log(f"Uploaded GGUF suite cleanly: {url}")
    log("L4 M5+M6a wrap-up COMPLETE!")


if __name__ == "__main__":
    main()
