"""Wave 2 Unified Colab L4 GGUF Export & Generative Eval (`--variant 80e` or `--variant 64e_coder`).

Uses prebuilt pinned `llama.cpp b12818` Ubuntu CUDA binaries (zero compile time!) plus
pinned `convert_hf_to_gguf.py` from `ggml-org/llama.cpp@8e23278c7c` to:
1. Convert native NVFP4/MXFP8 safetensors -> BF16 GGUF -> custom `imatrix.gguf`
2. Quantize full GGUF ladder:
   - `80e`: `LA-IQ4_Mix` (~9.3 GB 12 GB-native), `IQ4_XS`, `LA-Q4_Mix`, `Q4_K_M`, `Q8_0`
   - `64e_coder`: `LA-Q4_Mix` (8.86 GB), `IQ4_XS` (7.74 GB), `Q4_K_M`, `Q8_0`
3. Verify greedy sanity on every quant + bundle `mmproj-F16.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`
4. Run full generative benchmarks on the 12 GB flagship quant:
   - `80e`: GSM8K (60), HumanEval (50), Vision + DSpark smoke
   - `64e_coder`: FULL HumanEval (164!), MBPP (100!), GSM8K (60), Tool-Calling JSON (unconstrained + GBNF/json_schema), Vision + DSpark smoke
5. Generate `SHA256SUMS` and upload directly to private HF GGUF repo.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from eval.run_coding_eval import generate_tool_call_prompts, validate_tool_call_response
from huggingface_hub import hf_hub_download, snapshot_download

from inkling_prune.calibration.loader import generate_synthetic_ui_image
from inkling_prune.gguf.convert import build_quantize_cmd, load_quant_recipes
from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.pruning.manifest import write_sha256sums
from inkling_prune.publish.hf_upload import upload_directory_to_hf

PINNED_LLAMA_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"
LLAMA_TAG = "b12818"
LLAMA_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
CUDART_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)

VARIANT_GGUF_SPECS: dict[str, dict[str, Any]] = {
    "80e": {
        "st_repo": "saimcodes/Inkling-2-Mini-LA-REAP-80E",
        "gguf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-80E-GGUF",
        "prefix": "Inkling-2-Mini-LA-REAP-80E",
        "recipes": ("LA-IQ4_Mix", "IQ4_XS", "LA-Q4_Mix", "Q4_K_M", "Q8_0"),
        "eval_quant": "LA-IQ4_Mix",
        "humaneval_n": 50,
        "mbpp_n": 0,
        "tool_eval": False,
    },
    "64e_coder": {
        "st_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder",
        "gguf_repo": "saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder-GGUF",
        "prefix": "Inkling-2-Mini-LA-REAP-64E-Coder",
        "recipes": ("LA-Q4_Mix", "IQ4_XS", "Q4_K_M", "Q8_0"),
        "eval_quant": "LA-Q4_Mix",
        "humaneval_n": 164,  # Full HumanEval benchmark!
        "mbpp_n": 100,
        "tool_eval": True,
    },
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [Wave2-GGUF] {msg}", flush=True)


def setup_llama_toolchain(work_dir: Path) -> tuple[Path, Path]:
    """Download prebuilt llama.cpp b12818 CUDA binaries + shallow checkout for convert_hf_to_gguf.py."""
    bin_dir = work_dir / "llama_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for url in (LLAMA_TAR_URL, CUDART_TAR_URL):
        dst = work_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            log(f"Downloading {dst.name} ...")
            urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(bin_dir)

    srv = next(bin_dir.rglob("llama-server"))
    exe_dir = srv.parent
    for so_file in bin_dir.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    for name in ("llama-server", "llama-cli", "llama-quantize", "llama-imatrix"):
        p = exe_dir / name
        if p.exists():
            p.chmod(0o755)

    src_dir = work_dir / "llama_src"
    if not (src_dir / "convert_hf_to_gguf.py").exists():
        log(
            f"Fetching pinned convert_hf_to_gguf.py from ggml-org/llama.cpp@{PINNED_LLAMA_SHA[:10]}..."
        )
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/ggml-org/llama.cpp.git",
                str(src_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(src_dir), "fetch", "--depth", "1", "origin", PINNED_LLAMA_SHA],
            check=True,
        )
        subprocess.run(["git", "-C", str(src_dir), "checkout", PINNED_LLAMA_SHA], check=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "gguf",
                "sentencepiece",
                "mistral_common",
            ],
            check=True,
        )
    return exe_dir, src_dir / "convert_hf_to_gguf.py"


def build_imatrix_corpus(dst: Path, *, coder_bias: bool) -> Path:
    """Build decontaminated imatrix text corpus (~90 chunks)."""
    parts: list[str] = []
    sources = (
        [
            ("nvidia/OpenCodeInstruct", None, "train", "output", 400, 60),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                150,
                20,
            ),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 400, 15),
        ]
        if coder_bias
        else [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 400, 40),
            ("nvidia/OpenCodeInstruct", None, "train", "output", 400, 30),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 400, 25),
        ]
    )
    for ds_name, cfg, split, field, skip_n, take_n in sources:
        got = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for idx, row in enumerate(ds):
                if idx < skip_n:
                    continue
                val = row.get(field, "")
                txt = json.dumps(val) if isinstance(val, list) else str(val or "")
                txt = txt.strip()
                if len(txt) < 200:
                    continue
                parts.append(txt[:3000])
                got += 1
                if got >= take_n:
                    break
        except Exception as e:
            log(f"  [WARN] imatrix source {ds_name}: {e}")
    dst.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    log(f"Wrote imatrix corpus ({len(parts)} docs, {dst.stat().st_size / 1e3:.1f} KB) -> {dst}")
    return dst


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
        return data


def run_flagship_generative_evals(
    exe_dir: Path,
    model_gguf: Path,
    mmproj_gguf: Path,
    dspark_gguf: Path,
    work_dir: Path,
    *,
    humaneval_n: int,
    mbpp_n: int,
    tool_eval: bool,
) -> dict[str, Any]:
    """Run Vision + DSpark smoke, GSM8K(60), HumanEval(50 or 164), optional MBPP(100) & ToolJSON."""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{exe_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    port = 8093
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(exe_dir / "llama-server"),
        "-m",
        str(model_gguf),
        "--mmproj",
        str(mmproj_gguf),
        "--model-draft",
        str(dspark_gguf),
        "--spec-type",
        "draft-dspark",
        "--spec-draft-n-max",
        "2",
        "-ngl",
        "99",
        "-ngld",
        "99",
        "-np",
        "1",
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
    gen_eval: dict[str, Any] = {}
    srv_log = work_dir / "flagship_server.log"
    with srv_log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            ready = False
            for _ in range(120):
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1.0)
            if not ready:
                raise RuntimeError("Flagship llama-server failed to become healthy")

            def _chat(
                messages: list[dict[str, Any]],
                *,
                max_tokens: int,
                reasoning_effort: str = "none",
                response_format: dict[str, Any] | None = None,
            ) -> tuple[str, dict[str, Any]]:
                payload: dict[str, Any] = {
                    "model": "inkling2",
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                    "messages": messages,
                }
                if response_format is not None:
                    payload["response_format"] = response_format
                data = _post_json(f"{base_url}/v1/chat/completions", payload)
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip() or (
                    msg.get("reasoning_content") or ""
                ).strip()
                return content, data.get("timings", {})

            # 1. Vision + DSpark Smoke
            vis_img, _ = generate_synthetic_ui_image(
                work_dir / "vis_smoke.png", seed=1234, width=640, height=360
            )
            b64 = base64.b64encode(vis_img.read_bytes()).decode("ascii")
            v_rep, v_tim = _chat(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "List the exact button labels visible in this UI screenshot.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
                max_tokens=160,
            )
            gen_eval["vision_smoke"] = {
                "reply": v_rep[:300],
                "passed": any(
                    lbl.lower() in v_rep.lower()
                    for lbl in ("Submit Order", "Save Draft", "Run Tests", "Export CSV")
                ),
                "tok_s": v_tim.get("predicted_per_second"),
                "draft_n": v_tim.get("draft_n"),
                "draft_n_accepted": v_tim.get("draft_n_accepted"),
            }
            log(
                f"  [Vision Smoke] passed={gen_eval['vision_smoke']['passed']} | tok/s={v_tim.get('predicted_per_second')}"
            )

            # 2. GSM8K (n=60, reasoning_effort="low")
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
                    log(f"    [GSM8K #{i}] err: {e}")
                if (i + 1) % 20 == 0:
                    log(f"  [GSM8K] {i + 1}/60 = {c_g / (i + 1) * 100:.1f}%")
            gen_eval["gsm8k_60"] = {"n": 60, "correct": c_g, "accuracy": round(c_g / 60, 4)}

            # 3. HumanEval (n=50 or FULL n=164!)
            ds_he = load_dataset("openai/openai_humaneval", split="test")
            n_he = min(humaneval_n, len(ds_he))
            p_he = 0
            dn_tot = da_tot = 0
            tps_he: list[float] = []
            for i in range(n_he):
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
                    dn_tot += int(tim.get("draft_n", 0))
                    da_tot += int(tim.get("draft_n_accepted", 0))
                    if tim.get("predicted_per_second"):
                        tps_he.append(float(tim["predicted_per_second"]))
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
                    log(f"    [HumanEval #{i}] err: {e}")
                if (i + 1) % 20 == 0 or (i + 1) == n_he:
                    log(f"  [HumanEval] {i + 1}/{n_he} pass@1={p_he / (i + 1) * 100:.1f}%")
            gen_eval[f"humaneval_{n_he}"] = {
                "n": n_he,
                "passed": p_he,
                "pass_at_1": round(p_he / max(n_he, 1), 4),
                "l4_dspark_mean_tok_s": round(sum(tps_he) / max(len(tps_he), 1), 2),
                "l4_dspark_acceptance_rate": round(da_tot / dn_tot, 4) if dn_tot else None,
            }

            # 4. Optional MBPP Sanitized (n=100) for 64E-Coder
            if mbpp_n > 0:
                ds_mb = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
                n_mb = min(mbpp_n, len(ds_mb))
                p_mb = 0
                for i in range(n_mb):
                    row = ds_mb[i]
                    tests = "\n".join(row["test_list"])
                    prompt = (
                        f"Write a Python function to solve the following task. "
                        f"Your code must pass these assertions:\n{tests}\n\nTask: {row['prompt']}\n"
                        f"Reply with clean Python inside ```python```."
                    )
                    try:
                        rep, _ = _chat(
                            [{"role": "user", "content": prompt}],
                            max_tokens=512,
                            reasoning_effort="none",
                        )
                        if "```python" in rep:
                            code = rep.split("```python", 1)[1].split("```", 1)[0]
                        elif "```" in rep:
                            code = rep.split("```", 1)[1].split("```", 1)[0]
                        else:
                            code = rep
                        prog = f"{code}\n\n{tests}\n"
                        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                            tf.write(prog)
                            tf_p = tf.name
                        try:
                            pr = subprocess.run(
                                [sys.executable, tf_p], timeout=5, capture_output=True
                            )
                            if pr.returncode == 0:
                                p_mb += 1
                        finally:
                            Path(tf_p).unlink(missing_ok=True)
                    except Exception as e:
                        log(f"    [MBPP #{i}] err: {e}")
                    if (i + 1) % 25 == 0 or (i + 1) == n_mb:
                        log(f"  [MBPP] {i + 1}/{n_mb} pass@1={p_mb / (i + 1) * 100:.1f}%")
                gen_eval[f"mbpp_{n_mb}"] = {
                    "n": n_mb,
                    "passed": p_mb,
                    "pass_at_1": round(p_mb / max(n_mb, 1), 4),
                }

            # 5. Optional Tool-Calling JSON Adherence (Unconstrained vs JSON-Schema Grammar!)
            if tool_eval:
                t_prompts = generate_tool_call_prompts(50)
                u_json = u_schema = 0
                g_json = g_schema = 0
                tool_schema_rf = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "tool_call",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "tool": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "required": ["tool", "arguments"],
                        },
                    },
                }
                for item in t_prompts:
                    try:
                        rep_u, _ = _chat(
                            [{"role": "user", "content": item["prompt"]}], max_tokens=200
                        )
                        oj, os_ok = validate_tool_call_response(
                            rep_u, item["expected_tool"], item["required_args"]
                        )
                        u_json += int(oj)
                        u_schema += int(os_ok)
                    except Exception:
                        pass
                    try:
                        rep_g, _ = _chat(
                            [{"role": "user", "content": item["prompt"]}],
                            max_tokens=200,
                            response_format=tool_schema_rf,
                        )
                        oj, os_ok = validate_tool_call_response(
                            rep_g, item["expected_tool"], item["required_args"]
                        )
                        g_json += int(oj)
                        g_schema += int(os_ok)
                    except Exception:
                        pass
                gen_eval["tool_calling_50"] = {
                    "n": 50,
                    "unconstrained_valid_json_rate": round(u_json / 50, 4),
                    "unconstrained_schema_adherence": round(u_schema / 50, 4),
                    "grammar_valid_json_rate": round(g_json / 50, 4),
                    "grammar_schema_adherence": round(g_schema / 50, 4),
                }
                log(
                    f"  [ToolCall-50] unconstrained={u_schema}/50 ({u_schema * 2}%) | "
                    f"json_schema_grammar={g_schema}/50 ({g_schema * 2}%)"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            time.sleep(2.0)
    return gen_eval


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 2 L4 GGUF Export & Generative Eval")
    parser.add_argument("--variant", choices=("80e", "64e_coder"), required=True)
    args = parser.parse_args()

    spec = VARIANT_GGUF_SPECS[args.variant]
    os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"=== Wave 2 GGUF [{args.variant}] on {props.name} ===")

    work_dir = Path(f"/content/wave2_gguf_{args.variant}")
    st_dir = work_dir / "st_model"
    rel_dir = work_dir / "release_gguf"
    work_dir.mkdir(parents=True, exist_ok=True)
    rel_dir.mkdir(parents=True, exist_ok=True)

    exe_dir, convert_py = setup_llama_toolchain(work_dir)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{exe_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )
    os.environ["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH"]

    # 1. Pull native NVFP4/MXFP8 safetensors from our private HF staging repo
    log(f"Downloading native safetensors from {spec['st_repo']} ...")
    snapshot_download(repo_id=spec["st_repo"], local_dir=str(st_dir), token=os.environ["HF_TOKEN"])

    # 2. Convert to BF16 GGUF
    bf16_gguf = work_dir / f"{spec['prefix']}-BF16.gguf"
    log("Converting pruned safetensors -> BF16 GGUF ...")
    subprocess.run(
        [
            sys.executable,
            str(convert_py),
            str(st_dir),
            "--outfile",
            str(bf16_gguf),
            "--outtype",
            "bf16",
        ],
        check=True,
        env=env,
    )
    log(f"BF16 GGUF ready: {bf16_gguf.stat().st_size / 1e9:.2f} GB")

    # 3. Compute custom imatrix.gguf
    imatrix_txt = build_imatrix_corpus(
        work_dir / "imatrix_corpus.txt", coder_bias=(args.variant == "64e_coder")
    )
    imatrix_gguf = rel_dir / "imatrix.gguf"
    log("Computing custom imatrix.gguf on CUDA L4 ...")
    subprocess.run(
        [
            str(exe_dir / "llama-imatrix"),
            "-m",
            str(bf16_gguf),
            "-f",
            str(imatrix_txt),
            "-o",
            str(imatrix_gguf),
            "--chunks",
            "80",
            "-c",
            "512",
            "-ngl",
            "99",
        ],
        check=True,
        env=env,
    )
    log(f"imatrix.gguf ready: {imatrix_gguf.stat().st_size / 1e6:.2f} MB")

    # 4. Quantize full GGUF ladder & verify greedy sanity
    recipes = load_quant_recipes(Path("/content/inkling-prune/configs/quant/la_gguf_recipes.yaml"))
    quant_report: dict[str, Any] = {
        "variant": args.variant,
        "llama_cpp_sha": PINNED_LLAMA_SHA,
        "llama_cpp_tag": LLAMA_TAG,
        "gpu": props.name,
        "quants": {},
        "companions": {},
    }
    for r_name in spec["recipes"]:
        out_gguf = rel_dir / f"{spec['prefix']}-{r_name}.gguf"
        q_cmd = build_quantize_cmd(
            exe_dir / "llama-quantize",
            bf16_gguf,
            out_gguf,
            recipes[r_name],
            imatrix_path=imatrix_gguf,
        )
        log(f"Quantizing {r_name} -> {out_gguf.name} ...")
        subprocess.run(q_cmd, check=True, env=env)
        size_gb = out_gguf.stat().st_size / 1e9
        san = run_llama_cli_sanity(
            exe_dir / "llama-cli",
            out_gguf,
            prompt=DEFAULT_GREEDY_PROMPTS[2][0],
            expected_anchors=DEFAULT_GREEDY_PROMPTS[2][1],
            n_predict=384,
            n_gpu_layers=99,
        )
        quant_report["quants"][r_name] = {
            "file": out_gguf.name,
            "size_bytes": out_gguf.stat().st_size,
            "size_gb": round(size_gb, 3),
            "sanity_passed": san.passed,
            "sanity_check": san.to_dict(),
        }
        log(f"  Verified {out_gguf.name}: {size_gb:.2f} GB | sanity_passed={san.passed}")
        assert san.passed, f"Greedy sanity failed on {out_gguf.name}: {san.reasons}"

    # Remove huge BF16 intermediate before companion downloads/evals
    bf16_gguf.unlink(missing_ok=True)

    # 5. Bundle verified companions (mmproj-F16 + mainline DSpark Q8_0) from our Wave 1 GGUF repo
    for cname in ("mmproj-F16.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"):
        c_path = Path(
            hf_hub_download(
                repo_id="saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF",
                filename=cname,
                local_dir=str(rel_dir),
            )
        )
        quant_report["companions"][cname] = {
            "file": cname,
            "size_bytes": c_path.stat().st_size,
            "size_gb": round(c_path.stat().st_size / 1e9, 3),
        }
    quant_report["companions"]["imatrix.gguf"] = {
        "file": "imatrix.gguf",
        "size_bytes": imatrix_gguf.stat().st_size,
        "size_gb": round(imatrix_gguf.stat().st_size / 1e9, 3),
    }

    # 6. Run flagship generative evals on the 12 GB-native quant
    eval_gguf = rel_dir / f"{spec['prefix']}-{spec['eval_quant']}.gguf"
    quant_report["generative_eval"] = run_flagship_generative_evals(
        exe_dir,
        eval_gguf,
        rel_dir / "mmproj-F16.gguf",
        rel_dir / "dspark-Inkling-2-Mini-Q8_0.gguf",
        work_dir,
        humaneval_n=int(spec["humaneval_n"]),
        mbpp_n=int(spec["mbpp_n"]),
        tool_eval=bool(spec["tool_eval"]),
    )

    # 7. Copy metadata, write SHA256SUMS, and upload to private HF GGUF repo
    for meta_f in ("pruning_manifest.json", "LICENSE", "NOTICE"):
        src_m = st_dir / meta_f
        if src_m.exists():
            shutil.copy2(src_m, rel_dir / meta_f)
    (rel_dir / "gguf_quant_report.json").write_text(
        json.dumps(quant_report, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(rel_dir)

    log(f"Uploading complete Wave 2 {args.variant} GGUF suite -> {spec['gguf_repo']} (private)...")
    upload_directory_to_hf(
        rel_dir,
        spec["gguf_repo"],
        private=True,
        commit_message=f"Upload verified Wave 2 {spec['prefix']} GGUF + Vision + DSpark suite",
    )
    log(f"WAVE 2 GGUF [{args.variant}] COMPLETE!")


if __name__ == "__main__":
    main()
