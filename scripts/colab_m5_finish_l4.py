"""Resume-finish M5 + M6a on warm Colab L4: DSpark smoke (-c 8192), fast reasoning_effort-tuned evals, SHA256SUMS, and private HF GGUF upload."""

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
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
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


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    bin_dir = LLAMA_DIR / "build" / "bin"
    llama_cli = bin_dir / "llama-cli"
    llama_server = bin_dir / "llama-server"

    la_mix_path = RELEASE_DIR / "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf"
    dspark_path = RELEASE_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    mmproj_path = RELEASE_DIR / "mmproj-F16.gguf"

    quant_report: dict[str, Any] = {
        "llama_cpp_sha": PINNED_LLAMA_CPP_SHA,
        "gpu": props.name,
        "quants": {},
    }

    # Record verified sizes & quick sanity status of all 4 already-built GGUFs
    for r_name in ("LA-Q4_Mix", "Q4_K_M", "IQ4_XS", "Q8_0"):
        p = RELEASE_DIR / f"Inkling-2-Mini-LA-REAP-64E-{r_name}.gguf"
        assert p.exists(), f"Missing GGUF: {p}"
        size_gb = p.stat().st_size / 1e9
        res = run_llama_cli_sanity(
            llama_cli,
            p,
            prompt=DEFAULT_GREEDY_PROMPTS[2][0],
            expected_anchors=DEFAULT_GREEDY_PROMPTS[2][1],
            n_predict=384,
            n_gpu_layers=99,
        )
        quant_report["quants"][r_name] = {
            "file": p.name,
            "size_bytes": p.stat().st_size,
            "size_gb": round(size_gb, 3),
            "sanity_passed": res.passed,
            "sanity_check": res.to_dict(),
        }
        log(f"Verified {p.name}: {size_gb:.2f} GB | sanity_passed={res.passed}")
        assert res.passed, f"Sanity failed on {p.name}: {res.reasons}"

    # 1. Fixed M6a DSpark smoke test with explicit -c 8192
    log(
        "Running M6a DSpark smoke test on L4 (-c 8192 --spec-type draft-dspark --spec-draft-n-max 3)..."
    )
    dspark_cmd = [
        str(llama_cli),
        "-m",
        str(la_mix_path),
        "--model-draft",
        str(dspark_path),
        "--spec-type",
        "draft-dspark",
        "--spec-draft-n-max",
        "3",
        "-c",
        "8192",
        "-ngl",
        "99",
        "-ngld",
        "99",
        "-fa",
        "on",
        "--cache-type-k",
        "q8_0",
        "--cache-type-v",
        "q8_0",
        "--jinja",
        "-st",
        "--temp",
        "0",
        "-n",
        "256",
        "-p",
        "Write a clean Python implementation of binary search.",
    ]
    dspark_proc = subprocess.run(dspark_cmd, text=True, capture_output=True, timeout=180)
    quant_report["m6a_dspark_smoke"] = {
        "returncode": dspark_proc.returncode,
        "stdout_sample": dspark_proc.stdout[:400],
        "stderr_tail": dspark_proc.stderr[-1200:],
    }
    log(f"M6a DSpark CLI smoke rc={dspark_proc.returncode}")

    # 2. L4 llama-server on LA-Q4_Mix + mmproj + DSpark for Pillar 2 generative + M6a Vision/DSpark telemetry
    log("Starting L4 llama-server (LA-Q4_Mix + mmproj + DSpark, -c 8192)...")
    srv_proc = subprocess.Popen(
        [
            str(llama_server),
            "-m",
            str(la_mix_path),
            "--mmproj",
            str(mmproj_path),
            "--model-draft",
            str(dspark_path),
            "--spec-type",
            "draft-dspark",
            "--spec-draft-n-max",
            "3",
            "-ngl",
            "99",
            "-ngld",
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
            "8089",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        for _ in range(90):
            try:
                with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(1.0)
        if not ready:
            raise RuntimeError("L4 llama-server failed to become healthy within 90s")

        def _chat(
            messages: list[dict[str, Any]],
            max_tokens: int = 512,
            reasoning_effort: str = "none",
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
                "http://127.0.0.1:8089/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            return content.strip(), data.get("timings", {})

        gen_eval: dict[str, Any] = {}

        # A) Vision + DSpark telemetry
        vis_img, _ = generate_synthetic_ui_image(
            WORK / "m6a_vis_test.png", seed=1234, width=640, height=360
        )
        b64 = base64.b64encode(vis_img.read_bytes()).decode("ascii")
        v_reply, v_tim = _chat(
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
        gen_eval["m6a_vision_smoke"] = {
            "reply": v_reply[:300],
            "contains_expected_button": any(
                lbl.lower() in v_reply.lower()
                for lbl in ("Submit Order", "Save Draft", "Run Tests", "Export CSV")
            ),
            "timings": v_tim,
        }
        log(
            f"  [M6a Vision] ok={gen_eval['m6a_vision_smoke']['contains_expected_button']} | "
            f"tok/s={v_tim.get('predicted_per_second')} | draft_n={v_tim.get('draft_n')} "
            f"accepted={v_tim.get('draft_n_accepted')} | reply={v_reply[:100]!r}"
        )

        # B) GSM8K (60 items, reasoning_effort="low", max_tokens=768)
        ds_g = load_dataset("openai/gsm8k", "main", split="test")
        c_g = 0
        for i in range(60):
            row = ds_g[i]
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            try:
                rep, _ = _chat(
                    [
                        {
                            "role": "user",
                            "content": f"Solve concisely and end with '#### <number>'.\n\n{row['question']}",
                        }
                    ],
                    max_tokens=768,
                    reasoning_effort="low",
                )
                tail = rep.split("####")[-1] if "####" in rep else rep
                nums = re.findall(r"-?\d+(?:\.\d+)?", tail.replace(",", ""))
                if nums and nums[-1] == gold:
                    c_g += 1
            except Exception as e:
                log(f"    [WARN] GSM8K #{i} err: {e}")
            if (i + 1) % 20 == 0:
                log(f"  [L4 GGUF GSM8K] {i + 1}/60 = {c_g / (i + 1) * 100:.1f}%")
        gen_eval["gsm8k_60"] = {"n": 60, "correct": c_g, "accuracy": round(c_g / 60, 4)}

        # C) HumanEval (50 items, reasoning_effort="none" so full code emits cleanly!)
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        p_he = 0
        draft_n_tot = 0
        draft_acc_tot = 0
        tps_samples: list[float] = []
        for i in range(50):
            row = ds_he[i]
            try:
                rep, tim = _chat(
                    [
                        {
                            "role": "user",
                            "content": "Complete this Python function cleanly inside ```python```.\n\n"
                            + row["prompt"],
                        }
                    ],
                    max_tokens=512,
                    reasoning_effort="none",
                )
                draft_n_tot += int(tim.get("draft_n", 0))
                draft_acc_tot += int(tim.get("draft_n_accepted", 0))
                if tim.get("predicted_per_second"):
                    tps_samples.append(float(tim["predicted_per_second"]))
                if "```python" in rep:
                    body = rep.split("```python", 1)[1].split("```", 1)[0]
                elif "```" in rep:
                    body = rep.split("```", 1)[1].split("```", 1)[0]
                else:
                    body = rep
                code = body if "def " in body else row["prompt"] + "\n" + body
                prog = f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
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
                log(f"    [WARN] HumanEval #{i} err: {e}")
            if (i + 1) % 10 == 0:
                log(f"  [L4 GGUF HumanEval] {i + 1}/50 pass@1={p_he / (i + 1) * 100:.1f}%")
        gen_eval["humaneval_50"] = {
            "n": 50,
            "passed": p_he,
            "pass_at_1": round(p_he / 50, 4),
            "l4_dspark_mean_tok_s": round(sum(tps_samples) / max(len(tps_samples), 1), 2),
            "l4_dspark_draft_n": draft_n_tot,
            "l4_dspark_draft_accepted": draft_acc_tot,
            "l4_dspark_acceptance_rate": round(draft_acc_tot / draft_n_tot, 4)
            if draft_n_tot
            else None,
        }

        # D) Tool-Calling JSON Schema Adherence (100 prompts, reasoning_effort="none")
        t_prompts = generate_tool_call_prompts(100)
        vj, vs = 0, 0
        for i, item in enumerate(t_prompts):
            try:
                rep, _ = _chat(
                    [{"role": "user", "content": item["prompt"]}],
                    max_tokens=200,
                    reasoning_effort="none",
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
                log(f"    [WARN] ToolJSON #{i} err: {e}")
            if (i + 1) % 25 == 0:
                log(f"  [L4 GGUF ToolJSON] {i + 1}/100 schema={vs / (i + 1) * 100:.1f}%")
        gen_eval["tool_json_100"] = {
            "n": 100,
            "valid_json": vj,
            "valid_schema": vs,
            "adherence_rate": round(vs / 100, 4),
        }

        quant_report["m6a_generative_eval"] = gen_eval
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=10)
        except Exception:
            srv_proc.kill()

    # Copy provenance + write SHA256SUMS
    for fname in ("pruning_manifest.json", "LICENSE", "NOTICE"):
        if (HF_DIR / fname).exists():
            shutil.copy2(HF_DIR / fname, RELEASE_DIR / fname)
    (WORK / "gguf_quant_report.json").write_text(json.dumps(quant_report, indent=2) + "\n")
    shutil.copy2(WORK / "gguf_quant_report.json", RELEASE_DIR / "gguf_quant_report.json")
    write_sha256sums(RELEASE_DIR)

    # Upload all verified GGUF artifacts directly from L4 -> private HF staging repo
    log(f"Uploading verified GGUF suite -> {HF_GGUF_REPO} (private)...")
    url = upload_directory_to_hf(
        RELEASE_DIR,
        repo_id=HF_GGUF_REPO,
        private=True,
        commit_message=f"Upload LA-REAP-64E GGUF suite (LA-Q4_Mix, Q4_K_M, IQ4_XS, Q8_0, imatrix, mmproj, dspark) built with llama.cpp {PINNED_LLAMA_CPP_SHA[:10]}",
    )
    log(f"Uploaded GGUF suite cleanly: {url}")
    log("M5 + M6a L4 finish COMPLETE!")


if __name__ == "__main__":
    main()
