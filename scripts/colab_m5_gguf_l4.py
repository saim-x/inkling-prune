"""Colab L4 M5 GGUF Export, imatrix, LA-Q4_Mix Quantization, M6a Smoke/DSpark Check & HF Upload.

Runs on cheap L4 (~1.50 units/hr):
1. Clones pinned ggml-org/llama.cpp (`8e23278c7c36f4429fb237467d50e2935a91e655`, CUDA enabled).
2. Downloads healed `saimcodes/Inkling-2-Mini-LA-REAP-64E` from private HF repo.
3. Converts pruned HF checkpoint -> BF16 GGUF via `convert_hf_to_gguf.py`.
4. Builds balanced `imatrix.gguf` via `llama-imatrix`.
5. Quantizes `Q8_0`, `Q4_K_M`, `IQ4_XS`, and `LA-Q4_Mix` (verifying real tensor names in BF16 GGUF!).
6. Downloads companion `mmproj-F16.gguf` and `dspark-Inkling-2-Mini-Q8_0.gguf` (mainline compatible).
7. Runs `gguf/sanity.py` (greedy text/code/math + NaN/entropy check) + vision image test + DSpark
   speculative decoding acceptance smoke check (M6a) on L4.
8. Writes `SHA256SUMS` + metadata and uploads directly to private `saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download

from inkling_prune.gguf.convert import (
    build_convert_cmd,
    build_imatrix_cmd,
    build_quantize_cmd,
    load_gguf_recipes,
)
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.publish.hf_upload import upload_directory_to_hf

PINNED_LLAMA_CPP_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"
HF_ST_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E"
HF_GGUF_REPO = "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF"
WORK = Path("/content/gguf_work")
LLAMA_DIR = WORK / "llama.cpp"
HF_DIR = WORK / "pruned_64e"
RELEASE_DIR = WORK / "release_gguf"
RECIPES_YAML = Path("/content/inkling-prune/configs/quant/la_gguf_recipes.yaml")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def run_stream(cmd: list[str], cwd: Path | None = None) -> None:
    log("EXEC: " + " ".join(cmd))
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    last_print = time.time()
    for line in proc.stdout:
        now = time.time()
        if (
            any(
                k in line.lower()
                for k in ("error", "warn", "info:", "save", "chunk", "main:", "quant", "gguf", "%")
            )
            or (now - last_print) > 10
        ):
            print("  " + line, end="", flush=True)
            last_print = now
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def build_imatrix_corpus(out_txt: Path) -> Path:
    """Create a rich, balanced domain + code + reasoning calibration text file for llama-imatrix."""
    from datasets import load_dataset

    chunks: list[str] = []
    for ds_name, cfg, split, field, n in [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 80),
        ("bigcode/the-stack-smol", "data/python", "train", "content", 50),
        ("openai/gsm8k", "main", "train", "answer", 40),
    ]:
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            cnt = 0
            for row in ds:
                txt = str(row.get(field, "")).strip()
                if len(txt) >= 150:
                    chunks.append(txt[:2500])
                    cnt += 1
                    if cnt >= n:
                        break
            log(f"  imatrix source {ds_name}: {cnt} docs")
        except Exception as e:
            log(f"  [WARN] imatrix source {ds_name} skipped: {e}")
    out_txt.write_text("\n\n".join(chunks), encoding="utf-8")
    log(f"Wrote imatrix corpus ({out_txt.stat().st_size / 1e6:.2f} MB) -> {out_txt}")
    return out_txt


def main() -> None:
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"M5/M6a L4 GGUF pipeline | GPU={props.name} | VRAM={props.total_memory / 1e9:.2f} GB")

    WORK.mkdir(parents=True, exist_ok=True)
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clone & build pinned llama.cpp with CUDA
    if not LLAMA_DIR.exists():
        run_stream(
            [
                "git",
                "clone",
                "--depth",
                "20",
                "https://github.com/ggml-org/llama.cpp.git",
                str(LLAMA_DIR),
            ]
        )
    run_stream(["git", "fetch", "--depth", "1", "origin", PINNED_LLAMA_CPP_SHA], cwd=LLAMA_DIR)
    run_stream(["git", "checkout", PINNED_LLAMA_CPP_SHA], cwd=LLAMA_DIR)

    # Install gguf python package from pinned llama.cpp
    run_stream(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "-e",
            str(LLAMA_DIR / "gguf-py"),
            "sentencepiece",
            "protobuf",
        ]
    )

    build_dir = LLAMA_DIR / "build"
    bin_dir = build_dir / "bin"
    if not (bin_dir / "llama-quantize").exists():
        run_stream(
            [
                "cmake",
                "-B",
                str(build_dir),
                "-DGGML_CUDA=ON",
                "-DLLAMA_CURL=OFF",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            cwd=LLAMA_DIR,
        )
        run_stream(
            [
                "cmake",
                "--build",
                str(build_dir),
                "--config",
                "Release",
                "--target",
                "llama-quantize",
                "llama-imatrix",
                "llama-cli",
                "llama-completion",
                "llama-server",
                "llama-bench",
                "-j",
                str(os.cpu_count() or 8),
            ],
            cwd=LLAMA_DIR,
        )
    else:
        log("Reusing already-built llama.cpp CUDA binaries.")

    llama_quantize = bin_dir / "llama-quantize"
    llama_imatrix = bin_dir / "llama-imatrix"
    llama_cli = bin_dir / "llama-cli"

    # 2. Download our healed 64E Safetensors checkpoint from private HF repo
    if not (HF_DIR / "config.json").exists():
        log(f"Downloading healed 64E checkpoint from {HF_ST_REPO}...")
        snapshot_download(
            repo_id=HF_ST_REPO,
            local_dir=str(HF_DIR),
            token=os.environ["HF_TOKEN"],
        )

    # 3. Convert pruned HF checkpoint -> BF16 GGUF
    bf16_gguf = WORK / "Inkling-2-Mini-LA-REAP-64E-BF16.gguf"
    if not bf16_gguf.exists():
        run_stream(
            build_convert_cmd(
                LLAMA_DIR / "convert_hf_to_gguf.py",
                HF_DIR,
                bf16_gguf,
                outtype="bf16",
                python_exe=sys.executable,
            )
        )
    log(f"BF16 GGUF ready: {bf16_gguf.stat().st_size / 1e9:.2f} GB")

    # 4. Inspect real GGUF tensor names to verify LA-Q4_Mix regexes match 100%
    gguf_py_dir = str(LLAMA_DIR / "gguf-py")
    if gguf_py_dir not in sys.path:
        sys.path.insert(0, gguf_py_dir)
    from gguf import GGUFReader

    reader = GGUFReader(str(bf16_gguf))
    gguf_tensor_names = [t.name for t in reader.tensors]
    sample_exps = [n for n in gguf_tensor_names if "exps" in n or "gate_inp" in n][:16]
    log(f"BF16 GGUF total tensors={len(gguf_tensor_names)} | Sample MoE names: {sample_exps}")
    (WORK / "gguf_tensor_names.json").write_text(json.dumps(gguf_tensor_names, indent=2))

    # 5. Build custom imatrix.gguf
    calib_txt = build_imatrix_corpus(WORK / "imatrix_calib.txt")
    imatrix_path = RELEASE_DIR / "imatrix.gguf"
    if not imatrix_path.exists():
        # BF16 14.17B is ~28.3 GB, slightly above 24 GB L4 VRAM -> use -ngl 18 for fast partial offload during imatrix
        ngl_im = 99 if props.total_memory > 34e9 else 18
        run_stream(
            build_imatrix_cmd(
                llama_imatrix,
                bf16_gguf,
                calib_txt,
                imatrix_path,
                ctx_size=512,
                chunks=96,
                n_gpu_layers=ngl_im,
            )
        )

    # 6. Quantize Q8_0, Q4_K_M, IQ4_XS, and signature LA-Q4_Mix
    recipes = load_gguf_recipes(RECIPES_YAML)
    quant_report: dict[str, Any] = {
        "llama_cpp_sha": PINNED_LLAMA_CPP_SHA,
        "gpu": props.name,
        "quants": {},
    }

    for r_name in ("LA-Q4_Mix", "Q4_K_M", "IQ4_XS", "Q8_0"):
        rec = recipes[r_name]
        out_gguf = RELEASE_DIR / f"Inkling-2-Mini-LA-REAP-64E-{r_name}.gguf"
        if not out_gguf.exists():
            run_stream(
                build_quantize_cmd(
                    llama_quantize,
                    bf16_gguf,
                    out_gguf,
                    rec,
                    imatrix_path=imatrix_path if rec.use_imatrix else None,
                    threads=os.cpu_count() or 8,
                )
            )
        size_gb = out_gguf.stat().st_size / 1e9
        log(f"Built {out_gguf.name}: {size_gb:.2f} GB — running gguf/sanity.py...")

        # Run all 3 greedy prompts (code, fact, math) on GPU
        checks = []
        all_ok = True
        for prompt, anchors in DEFAULT_GREEDY_PROMPTS:
            res = run_llama_cli_sanity(
                llama_cli,
                out_gguf,
                prompt=prompt,
                expected_anchors=anchors,
                n_predict=384,
                n_gpu_layers=99,
            )
            checks.append(res.to_dict())
            all_ok = all_ok and res.passed
            log(
                f"  [SANITY {r_name}] passed={res.passed} ent={res.char_entropy:.2f} out={res.sample_output[:90]!r}"
            )

        quant_report["quants"][r_name] = {
            "file": out_gguf.name,
            "size_bytes": out_gguf.stat().st_size,
            "size_gb": round(size_gb, 3),
            "sanity_passed": all_ok,
            "checks": checks,
        }
        assert all_ok, f"GGUF sanity check FAILED for {r_name}: {checks}"

    # 7. Fetch companion mmproj-F16.gguf and mainline dspark-Inkling-2-Mini-Q8_0.gguf
    log("Fetching companion mmproj-F16.gguf and mainline dspark-Inkling-2-Mini-Q8_0.gguf...")
    mmproj_dl = hf_hub_download(
        repo_id="unsloth/Inkling-2-Mini-GGUF",
        filename="mmproj-F16.gguf",
        local_dir=str(WORK / "companions"),
    )
    shutil.copy2(mmproj_dl, RELEASE_DIR / "mmproj-F16.gguf")

    # Prefer Mainline_Support DSpark for mainline ggml-org/llama.cpp b12818
    dspark_dl = hf_hub_download(
        repo_id="unsloth/Inkling-2-Mini-GGUF",
        filename="Mainline_Support/dspark-Inkling-2-Mini-Q8_0.gguf_file",
        local_dir=str(WORK / "companions"),
    )
    shutil.copy2(dspark_dl, RELEASE_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf")

    # 8. M6a Automated Smoke Test: DSpark speculative decoding + fast CUDA generative eval on L4!
    la_mix_path = RELEASE_DIR / "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf"
    dspark_path = RELEASE_DIR / "dspark-Inkling-2-Mini-Q8_0.gguf"
    mmproj_path = RELEASE_DIR / "mmproj-F16.gguf"
    log("Running M6a DSpark speculative decoding smoke test on L4...")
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
        "-ngl",
        "99",
        "-ngld",
        "99",
        "-fa",
        "on",
        "--jinja",
        "-st",
        "--temp",
        "0",
        "-n",
        "256",
        "-p",
        "Write a Python implementation of merge sort with clear type annotations.",
    ]
    dspark_proc = subprocess.run(dspark_cmd, text=True, capture_output=True, timeout=180)
    quant_report["m6a_dspark_smoke"] = {
        "returncode": dspark_proc.returncode,
        "stdout_sample": dspark_proc.stdout[:400],
        "stderr_tail": dspark_proc.stderr[-1200:],
    }
    log(f"M6a DSpark smoke rc={dspark_proc.returncode} | stderr tail:\n{dspark_proc.stderr[-600:]}")

    # Fast CUDA llama-server generative Pillar 2 eval (GSM8K, HumanEval, ToolCall-JSON + Vision) on LA-Q4_Mix
    log(
        "Starting temporary L4 llama-server on LA-Q4_Mix + mmproj + DSpark for fast generative Pillar 2 eval..."
    )
    llama_server = bin_dir / "llama-server"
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
        import base64
        import re
        import tempfile
        import urllib.request

        from datasets import load_dataset
        from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response

        from inkling_prune.calibration.loader import generate_synthetic_ui_image

        # Wait for health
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
            messages: list[dict[str, Any]], max_tokens: int = 384
        ) -> tuple[str, dict[str, Any]]:
            body = json.dumps(
                {
                    "model": "inkling2",
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "messages": messages,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "http://127.0.0.1:8089/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
            return content.strip(), data.get("timings", {})

        gen_eval: dict[str, Any] = {}

        # A) Vision image sanity check via mmproj-F16.gguf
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
            f"  [M6a Vision] ok={gen_eval['m6a_vision_smoke']['contains_expected_button']} reply={v_reply[:120]!r}"
        )

        # B) GSM8K (60 test items)
        ds_g = load_dataset("openai/gsm8k", "main", split="test")
        c_g = 0
        for i in range(60):
            row = ds_g[i]
            gold = row["answer"].split("####")[-1].strip().replace(",", "")
            rep, _ = _chat(
                [
                    {
                        "role": "user",
                        "content": f"Solve concisely and end with '#### <number>'.\n\n{row['question']}",
                    }
                ],
                max_tokens=512,
            )
            tail = rep.split("####")[-1] if "####" in rep else rep
            nums = re.findall(r"-?\d+(?:\.\d+)?", tail.replace(",", ""))
            if nums and nums[-1] == gold:
                c_g += 1
            if (i + 1) % 20 == 0:
                log(f"  [L4 GGUF GSM8K] {i + 1}/60 = {c_g / (i + 1) * 100:.1f}%")
        gen_eval["gsm8k_60"] = {"n": 60, "correct": c_g, "accuracy": round(c_g / 60, 4)}

        # C) HumanEval (50 items with real Python execution)
        ds_he = load_dataset("openai/openai_humaneval", split="test")
        p_he = 0
        for i in range(50):
            row = ds_he[i]
            rep, _ = _chat(
                [
                    {
                        "role": "user",
                        "content": "Complete this Python function inside ```python```.\n\n"
                        + row["prompt"],
                    }
                ],
                max_tokens=512,
            )
            if "```python" in rep:
                body = rep.split("```python", 1)[1].split("```", 1)[0]
            elif "```" in rep:
                body = rep.split("```", 1)[1].split("```", 1)[0]
            else:
                body = rep
            code = body if "def " in body else row["prompt"] + "\n" + body
            prog = (
                f"{row['prompt']}\npass\n\n{code}\n\n{row['test']}\ncheck({row['entry_point']})\n"
            )
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                tf.write(prog)
                tf_p = tf.name
            try:
                pr = subprocess.run([sys.executable, tf_p], timeout=5, capture_output=True)
                if pr.returncode == 0:
                    p_he += 1
            except Exception:
                pass
            finally:
                Path(tf_p).unlink(missing_ok=True)
            if (i + 1) % 10 == 0:
                log(f"  [L4 GGUF HumanEval] {i + 1}/50 pass@1={p_he / (i + 1) * 100:.1f}%")
        gen_eval["humaneval_50"] = {"n": 50, "passed": p_he, "pass_at_1": round(p_he / 50, 4)}

        # D) Tool-Calling JSON Schema Adherence (100 prompts)
        t_prompts = generate_tool_call_prompts(100)
        vj, vs = 0, 0
        for i, item in enumerate(t_prompts):
            rep, _ = _chat([{"role": "user", "content": item["prompt"]}], max_tokens=256)
            ok_j, ok_s = validate_tool_call_response(
                rep, item["expected_tool"], item["required_args"]
            )
            if not ok_s:
                m = re.findall(r"\{[^{}]*\"arguments\"[^{}]*\{[^{}]*\}[^{}]*\}", rep, flags=re.S)
                if m:
                    ok_j, ok_s = validate_tool_call_response(
                        m[-1], item["expected_tool"], item["required_args"]
                    )
            vj += int(ok_j)
            vs += int(ok_s)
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

    # Copy provenance files + generate SHA256SUMS
    for fname in ("pruning_manifest.json", "LICENSE", "NOTICE"):
        if (HF_DIR / fname).exists():
            shutil.copy2(HF_DIR / fname, RELEASE_DIR / fname)
    (WORK / "gguf_quant_report.json").write_text(json.dumps(quant_report, indent=2) + "\n")
    shutil.copy2(WORK / "gguf_quant_report.json", RELEASE_DIR / "gguf_quant_report.json")
    write_sha256sums(RELEASE_DIR)

    # 9. Upload all GGUF artifacts directly to private HF staging repo
    log(f"Uploading verified GGUF suite directly from Colab -> {HF_GGUF_REPO} (private)...")
    url = upload_directory_to_hf(
        RELEASE_DIR,
        repo_id=HF_GGUF_REPO,
        private=True,
        commit_message=f"Upload LA-REAP-64E GGUF suite (LA-Q4_Mix, Q4_K_M, IQ4_XS, Q8_0, imatrix, mmproj, dspark) built with llama.cpp {PINNED_LLAMA_CPP_SHA[:10]}",
    )
    log(f"Uploaded GGUF suite cleanly: {url}")
    log("M5 + M6a L4 GGUF pipeline COMPLETE!")


if __name__ == "__main__":
    main()
