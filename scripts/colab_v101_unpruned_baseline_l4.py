"""Phase A5 (v1.0.1) — Head-to-Head Colab L4 Benchmark:
Unpruned 128E (UD-Q4_K_XL 17.6 GB & UD-IQ2_XXS 8.49 GB) vs LA-REAP-64E (LA-Q4_Mix 8.86 GB & IQ4_XS 7.74 GB).

Runs IDENTICAL GSM8K (n=60), HumanEval (n=50), ARC-Challenge (n=250), HellaSwag (n=200),
and MMLU-Pro (n=200) harnesses on pinned llama.cpp b12818 CUDA binaries.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download

WORK = Path("/content/v101_eval")
BIN_DIR = WORK / "llama_bin"
MODELS_DIR = WORK / "models"
OUT_JSON = WORK / "l4_head_to_head.json"
PORT = 8091

LLAMA_TAG = "b12818"
LLAMA_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)
CUDART_TAR_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
    f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v1.0.1-L4] {msg}", flush=True)


def install_prebuilt_llama() -> Path:
    """Download prebuilt pinned llama.cpp b12818 Ubuntu CUDA binaries and colocate cudart .so files."""
    import shutil

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    for url in (LLAMA_TAR_URL, CUDART_TAR_URL):
        fname = url.rsplit("/", 1)[-1]
        dst = WORK / fname
        if not dst.exists():
            log(f"Downloading {fname} ...")
            urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(BIN_DIR)
    matches = list(BIN_DIR.rglob("llama-server"))
    if not matches:
        raise FileNotFoundError(f"llama-server not found under {BIN_DIR}")
    srv = matches[0]
    srv.chmod(0o755)
    exe_dir = srv.parent
    # Copy cudart/cublas .so files from sibling cudart directory right next to libggml-cuda.so
    for so_file in BIN_DIR.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    log(f"Installed prebuilt CUDA llama-server + colocated cudart libs: {srv}")
    return srv


def _post_json(url: str, payload: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
        return data


def wait_health(base_url: str, timeout_s: int = 120) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError(f"llama-server failed to become healthy within {timeout_s}s")


def score_mcqa_server(base_url: str, prompt: str, labels: list[str]) -> str:
    """Zero-shot next-token logprob MCQA scoring via llama-server `/completion`."""
    data = _post_json(
        f"{base_url}/completion",
        {
            "prompt": prompt,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": 64,
            "cache_prompt": False,
        },
        timeout=60.0,
    )
    probs = data.get("completion_probabilities") or []
    best_lbl = labels[0]
    best_logp = -1e18
    if probs and isinstance(probs[0], dict):
        top = probs[0].get("top_logprobs") or probs[0].get("probs") or []
        tok_map: dict[str, float] = {}
        for item in top:
            tok_s = str(item.get("token", item.get("tok_str", ""))).strip()
            lp = item.get("logprob")
            if lp is None and "prob" in item:
                import math

                lp = math.log(max(float(item["prob"]), 1e-12))
            if tok_s and lp is not None and tok_s not in tok_map:
                tok_map[tok_s] = float(lp)
        for lbl in labels:
            lp_val = tok_map.get(lbl.strip(), -1e9)
            if lp_val > best_logp:
                best_logp = lp_val
                best_lbl = lbl
    else:
        txt = str(data.get("content", "")).strip()
        for lbl in labels:
            if txt.startswith(lbl):
                return lbl
    return best_lbl


def eval_gguf_model(
    llama_server: Path,
    model_path: Path,
    label: str,
    *,
    run_mcqa: bool = True,
    ds_gsm8k: Any,
    ds_he: Any,
    ds_arc: Any,
    ds_hs: Any,
    ds_mp: Any,
) -> dict[str, Any]:
    """Evaluate one GGUF on GSM8K(60), HumanEval(50), and optionally ARC-C(250)/HellaSwag(200)/MMLU-Pro(200)."""
    base_url = f"http://127.0.0.1:{PORT}"
    lib_dir = str(llama_server.parent)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = (
        f"{lib_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{env.get('LD_LIBRARY_PATH', '')}"
    )

    size_gb = model_path.stat().st_size / 1e9
    n_slots = 8
    ctx_total = n_slots * 2048
    cmd = [
        str(llama_server),
        "-m",
        str(model_path),
        "-ngl",
        "99",
        "-np",
        str(n_slots),
        "-fa",
        "on",
        "-c",
        str(ctx_total),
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
        str(PORT),
    ]
    log_path = WORK / f"server_{label}.log"
    log(f"Launching llama-server for {label} ({size_gb:.2f} GB, -np {n_slots} -c {ctx_total})...")
    res: dict[str, Any] = {
        "label": label,
        "file": model_path.name,
        "size_gb": round(size_gb, 3),
    }
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        try:
            wait_health(base_url, timeout_s=180)
            vram_out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            vram_mib = int(vram_out.splitlines()[0].strip())
            log(f"  [{label}] Server ready ({n_slots} parallel slots, CUDA VRAM={vram_mib} MiB)!")
            if vram_mib < 3000:
                raise RuntimeError(f"CUDA offload FAILED (VRAM={vram_mib} MiB < 3000 MiB)!")

            def _chat(
                prompt_text: str, *, max_tokens: int, reasoning_effort: str
            ) -> tuple[str, dict[str, Any]]:
                data = _post_json(
                    f"{base_url}/v1/chat/completions",
                    {
                        "model": "inkling2",
                        "temperature": 0.0,
                        "max_tokens": max_tokens,
                        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
                        "messages": [{"role": "user", "content": prompt_text}],
                    },
                    timeout=300.0,
                )
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
                return content.strip(), data.get("timings", {})

            # 1. GSM8K (n=60, reasoning_effort="low", max_tokens=768) — concurrent batched!
            def _eval_gsm(i: int) -> tuple[bool, float]:
                row = ds_gsm8k[i]
                gold = row["answer"].split("####")[-1].strip().replace(",", "")
                try:
                    rep, tim = _chat(
                        f"Solve concisely and end with '#### <number>'.\n\n{row['question']}",
                        max_tokens=768,
                        reasoning_effort="low",
                    )
                    tail = rep.split("####")[-1] if "####" in rep else rep
                    nums = re.findall(r"-?\d+(?:\.\d+)?", tail.replace(",", ""))
                    ok = bool(nums and nums[-1] == gold)
                    return ok, float(tim.get("predicted_per_second", 0.0))
                except Exception as e:
                    log(f"    [{label}/GSM8K #{i}] err: {e}")
                    return False, 0.0

            c_g = 0
            done_g = 0
            tps_g: list[float] = []
            with ThreadPoolExecutor(max_workers=n_slots) as ex:
                for ok, tps in ex.map(_eval_gsm, range(60)):
                    done_g += 1
                    if ok:
                        c_g += 1
                    if tps > 0:
                        tps_g.append(tps)
                    if done_g % 20 == 0:
                        log(f"  [{label}/GSM8K] {done_g}/60 = {c_g / done_g * 100:.1f}%")
            res["gsm8k_60"] = {
                "n": 60,
                "correct": c_g,
                "accuracy": round(c_g / 60, 4),
                "l4_mean_tok_s": round(sum(tps_g) / max(len(tps_g), 1), 2),
            }

            # 2. HumanEval (n=50, reasoning_effort="none", max_tokens=512) — concurrent batched!
            def _eval_he(i: int) -> tuple[bool, float]:
                row = ds_he[i]
                try:
                    rep, tim = _chat(
                        "Complete this Python function cleanly inside ```python```.\n\n"
                        + row["prompt"],
                        max_tokens=512,
                        reasoning_effort="none",
                    )
                    tps = float(tim.get("predicted_per_second", 0.0))
                    if "```python" in rep:
                        body = rep.split("```python", 1)[1].split("```", 1)[0]
                    elif "```" in rep:
                        body = rep.split("```", 1)[1].split("```", 1)[0]
                    else:
                        body = rep
                    code = body if "def " in body else row["prompt"] + "\n" + body
                    prog = (
                        f"{row['prompt']}\npass\n\n{code}\n\n"
                        f"{row['test']}\ncheck({row['entry_point']})\n"
                    )
                    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
                        tf.write(prog)
                        tf_p = tf.name
                    try:
                        pr = subprocess.run([sys.executable, tf_p], timeout=5, capture_output=True)
                        return pr.returncode == 0, tps
                    finally:
                        Path(tf_p).unlink(missing_ok=True)
                except Exception as e:
                    log(f"    [{label}/HumanEval #{i}] err: {e}")
                    return False, 0.0

            p_he = 0
            done_he = 0
            tps_he: list[float] = []
            with ThreadPoolExecutor(max_workers=n_slots) as ex:
                for ok, tps in ex.map(_eval_he, range(50)):
                    done_he += 1
                    if ok:
                        p_he += 1
                    if tps > 0:
                        tps_he.append(tps)
                    if done_he % 10 == 0:
                        log(f"  [{label}/HumanEval] {done_he}/50 = {p_he / done_he * 100:.1f}%")
            res["humaneval_50"] = {
                "n": 50,
                "passed": p_he,
                "pass_at_1": round(p_he / 50, 4),
                "l4_mean_tok_s": round(sum(tps_he) / max(len(tps_he), 1), 2),
            }

            if run_mcqa:
                # 3. ARC-Challenge (250) — concurrent batched!
                def _eval_arc(i: int) -> bool:
                    r = ds_arc[i]
                    lbls = [str(x) for x in r["choices"]["label"]]
                    opts = "\n".join(
                        f"{lbl}. {t}" for lbl, t in zip(lbls, r["choices"]["text"], strict=True)
                    )
                    pred = score_mcqa_server(
                        base_url, f"Question: {r['question']}\n{opts}\nAnswer:", lbls
                    )
                    return pred == str(r["answerKey"])

                c_arc = 0
                with ThreadPoolExecutor(max_workers=n_slots) as ex:
                    for done_i, ok in enumerate(ex.map(_eval_arc, range(250)), 1):
                        if ok:
                            c_arc += 1
                        if done_i % 50 == 0:
                            log(f"  [{label}/ARC-C] {done_i}/250 = {c_arc / done_i * 100:.1f}%")
                res["arc_challenge_250"] = {
                    "n": 250,
                    "correct": c_arc,
                    "accuracy": round(c_arc / 250, 4),
                }

                # 4. HellaSwag (200) — concurrent batched!
                def _eval_hs(i: int) -> bool:
                    r = ds_hs[i]
                    endings = r["endings"]
                    lbls = ["A", "B", "C", "D"][: len(endings)]
                    opts = "\n".join(f"{lbl}. {e}" for lbl, e in zip(lbls, endings, strict=True))
                    pred = score_mcqa_server(
                        base_url,
                        f"Context: {r['ctx']}\nChoose the best continuation:\n{opts}\nAnswer:",
                        lbls,
                    )
                    return pred == lbls[int(r["label"])]

                c_hs = 0
                with ThreadPoolExecutor(max_workers=n_slots) as ex:
                    for done_i, ok in enumerate(ex.map(_eval_hs, range(200)), 1):
                        if ok:
                            c_hs += 1
                        if done_i % 50 == 0:
                            log(f"  [{label}/HellaSwag] {done_i}/200 = {c_hs / done_i * 100:.1f}%")
                res["hellaswag_200"] = {
                    "n": 200,
                    "correct": c_hs,
                    "accuracy": round(c_hs / 200, 4),
                }

                # 5. MMLU-Pro (200) — concurrent batched!
                letters = list("ABCDEFGHIJ")

                def _eval_mp(i: int) -> bool:
                    r = ds_mp[i]
                    lbls = letters[: len(r["options"])]
                    opts = "\n".join(
                        f"{lbl}. {t}" for lbl, t in zip(lbls, r["options"], strict=True)
                    )
                    pred = score_mcqa_server(
                        base_url,
                        f"Question: {r['question']}\n{opts}\nThe correct answer letter is:",
                        lbls,
                    )
                    return pred == str(r["answer"])

                c_mp = 0
                with ThreadPoolExecutor(max_workers=n_slots) as ex:
                    for done_i, ok in enumerate(ex.map(_eval_mp, range(200)), 1):
                        if ok:
                            c_mp += 1
                        if done_i % 50 == 0:
                            log(f"  [{label}/MMLU-Pro] {done_i}/200 = {c_mp / done_i * 100:.1f}%")
                res["mmlu_pro_200"] = {
                    "n": 200,
                    "correct": c_mp,
                    "accuracy": round(c_mp / 200, 4),
                }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
            time.sleep(2.0)
    return res


def main() -> None:
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB)")

    WORK.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    llama_server = install_prebuilt_llama()

    log("Loading evaluation datasets (GSM8K, HumanEval, ARC-C, HellaSwag, MMLU-Pro)...")
    ds_gsm8k = load_dataset("openai/gsm8k", "main", split="test")
    ds_he = load_dataset("openai/openai_humaneval", split="test")
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ds_hs = load_dataset("Rowan/hellaswag", split="validation")
    ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")

    targets = [
        (
            "unpruned_128e_UD_Q4_K_XL",
            "unsloth/Inkling-2-Mini-GGUF",
            "Inkling-2-Mini-UD-Q4_K_XL.gguf",
            False,  # BF16 MCQA already verified in M4; run GSM8K + HumanEval baseline
        ),
        (
            "unpruned_128e_UD_IQ2_XXS",
            "unsloth/Inkling-2-Mini-GGUF",
            "Inkling-2-Mini-UD-IQ2_XXS.gguf",
            True,  # Full head-to-head skeptic baseline at 8.49 GB!
        ),
        (
            "la_reap_64e_LA_Q4_Mix",
            "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF",
            "Inkling-2-Mini-LA-REAP-64E-LA-Q4_Mix.gguf",
            True,  # Same GGUF MCQA harness for 100% apples-to-apples comparison
        ),
        (
            "la_reap_64e_IQ4_XS",
            "saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF",
            "Inkling-2-Mini-LA-REAP-64E-IQ4_XS.gguf",
            True,  # Verify comfortable 7.74 GB quant quality
        ),
    ]

    all_results: dict[str, Any] = {
        "gpu": props.name,
        "llama_cpp_tag": LLAMA_TAG,
        "models": {},
    }
    for label, repo_id, fname, run_mcqa in targets:
        log(f"Downloading {repo_id}/{fname} ...")
        m_path = Path(hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(MODELS_DIR)))
        all_results["models"][label] = eval_gguf_model(
            llama_server,
            m_path,
            label,
            run_mcqa=run_mcqa,
            ds_gsm8k=ds_gsm8k,
            ds_he=ds_he,
            ds_arc=ds_arc,
            ds_hs=ds_hs,
            ds_mp=ds_mp,
        )
        # Save incrementally after each model so nothing is lost
        OUT_JSON.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
        # Free disk immediately on Colab VM
        m_path.unlink(missing_ok=True)
        log(f"Finished & saved {label}; removed temp GGUF to keep disk clean.")

    log(f"ALL v1.0.1 L4 HEAD-TO-HEAD BENCHMARKS COMPLETE -> {OUT_JSON}")


if __name__ == "__main__":
    main()
