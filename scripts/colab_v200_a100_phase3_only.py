"""Fast A100 Phase 3 Runner (`v2.0.0` `LA-Quant`) — Zero-Waste Pre-Quantized Entrypoint.

Assumes `Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf` (and optionally `2.4bpw-base.gguf`) were
already quantized locally with the 618-chunk rich imatrix + outlier-aware Loop-Jacobian MCKP +
signed 4-level `Q2_0` and staged in `saimcodes/Inkling-2-Mini-LA-Quant-GGUF/phase25_v3/`.

Executes ONLY GPU-bound work on Colab A100/G4 (~8-9 min total):
1. Downloads pre-staged `LA-Quant-2.6bpw-base.gguf`, `teacher_eval_cache_v25.pt`, and
   `teacher_train_cache_120000_k64.pt` from private HF.
2. Runs full 92-item Gate 2 eval on `LA-Quant-2.6bpw-base.gguf` and uploads `phase25_v3/phase25_ood_kld_report.json`.
3. Runs Phase 3 differentiable block-scale KL tuning (`--scale-anchor-wd 1e-2`), disk-verifies
   full 92-item OOD/Vision/Code KLD + `llama-cli` greedy sanity, and uploads `phase3_2.6bpw/`.
4. Optionally evaluates + tunes `LA-Quant-2.4bpw` ONLY if remaining wall-clock budget fits safely.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scripts.colab_v200_phase2_allocate import (
    DEFAULT_STAGING_REPO,
    evaluate_model_on_teacher_cache,
    paired_kld_comparison,
)
from scripts.colab_v200_phase25_and_3 import (
    UPSTREAM_DIR,
    WORK_ROOT,
    _load_gguf_student_skeleton,
    run_phase3_for_target,
)
from scripts.colab_wave2_a100 import UPSTREAM_REPO, UPSTREAM_SHA
from scripts.colab_wave2_gguf_l4 import CUDART_TAR_URL, LLAMA_TAR_URL

from inkling_prune.quant.inkling2_adapter import attach_gguf_scales_to_hf_inkling2


def _setup_llama_cli_fast(work_dir: Path) -> Path:
    """Download prebuilt llama.cpp b12818 CUDA binaries ONLY (skips git clone llama.cpp)."""
    bin_dir = work_dir / "llama_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    existing = list(bin_dir.rglob("llama-cli"))
    if existing:
        return existing[0].parent
    for url in (LLAMA_TAR_URL, CUDART_TAR_URL):
        dst = work_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            log(f"Downloading {dst.name}...")
            urllib.request.urlretrieve(url, dst)
        with tarfile.open(dst, "r:gz") as tf:
            tf.extractall(bin_dir)
    cli = next(bin_dir.rglob("llama-cli"))
    exe_dir = cli.parent
    for so_file in bin_dir.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    cli.chmod(0o755)
    return exe_dir


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-P3Fast] {msg}", flush=True)


def _eval_gguf_on_cache(
    gguf_path: Path, eval_cache: list[dict[str, Any]], label: str
) -> dict[str, Any]:
    model = _load_gguf_student_skeleton(UPSTREAM_DIR)
    attach_gguf_scales_to_hf_inkling2(
        model,
        gguf_path,
        tune_lm_head=True,
        tune_experts=True,
        tune_nvfp4_outer_scales=False,
        load_non_tuned_from_gguf=True,
        expected_match_count=49,
        device="cuda:0",
    )
    model.to("cuda:0").eval()
    res = evaluate_model_on_teacher_cache(model, eval_cache, label=label)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fast A100 Phase 3 tuning on pre-quantized v4 base GGUFs"
    )
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--v3-prefix", default="phase25_v4")
    parser.add_argument("--skeleton-prefix", default="phase25_v3")
    parser.add_argument("--tokens", type=int, default=120_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--scale-anchor-wd", type=float, default=1e-2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--smoke-steps", type=int, default=10)
    parser.add_argument("--max-train-minutes", type=float, default=None)
    parser.add_argument("--max-minutes-for-24", type=float, default=60.0)
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    eff_mbs = 1 if props.total_memory < 26_000_000_000 else args.micro_batch_size
    log(
        f"Running Fast Phase 3 on {props.name} ({props.total_memory / 1e9:.1f} GB VRAM, "
        f"micro_batch_size={eff_mbs})"
    )

    llama_bin_dir = _setup_llama_cli_fast(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )

    p2_dir = WORK_ROOT / "p2_cache"
    v3_dir = WORK_ROOT / "phase25_v3"
    p2_dir.mkdir(parents=True, exist_ok=True)
    v3_dir.mkdir(parents=True, exist_ok=True)
    UPSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    eval_cache_path = WORK_ROOT / "teacher_eval_cache_v25.pt"
    train_cache_path = WORK_ROOT / f"teacher_train_cache_{args.tokens}_k64.pt"
    prev_p25_json = WORK_ROOT / "phase25_ood_kld_report_prev.json"
    v3_g2_json = v3_dir / "phase25_ood_kld_report.json"
    non_exp_path = WORK_ROOT / "non_expert_state.pt"
    cfg_path = UPSTREAM_DIR / "config.json"
    la_26_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"

    for hf_rel, dst in (
        ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
        (f"phase25_staging/{train_cache_path.name}", train_cache_path),
        ("phase25_staging/phase25_ood_kld_report.json", prev_p25_json),
        (f"{args.v3_prefix}/Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf", la_26_base),
    ):
        if not dst.exists() or dst.stat().st_size == 0:
            log(f"Downloading {hf_rel}...")
            dl = hf_hub_download(repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir))
            if Path(dl).resolve() != dst.resolve():
                shutil.copy2(dl, dst)
        log(f"  Ready: {dst.name} ({dst.stat().st_size / 1e6:.1f} MB)")

    # Reuse pre-staged compact non_expert_state.pt (~3.2 GB) + config.json to avoid 19.5 GB download & 90s offload
    have_fast_skeleton = False
    try:
        for hf_rel, dst in (
            (f"{args.skeleton_prefix}/non_expert_state.pt", non_exp_path),
            (f"{args.skeleton_prefix}/config.json", cfg_path),
        ):
            if not dst.exists() or dst.stat().st_size == 0:
                log(f"Downloading fast skeleton {hf_rel}...")
                dl = hf_hub_download(
                    repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir)
                )
                if Path(dl).resolve() != dst.resolve():
                    shutil.copy2(dl, dst)
        have_fast_skeleton = (
            non_exp_path.exists()
            and non_exp_path.stat().st_size > 500_000_000
            and cfg_path.exists()
        )
        if have_fast_skeleton:
            log(
                f"  Fast skeleton ready ({non_exp_path.stat().st_size / 1e9:.2f} GB) — skipping 19.5 GB upstream download!"
            )
    except Exception as exc:
        log(f"  Fast skeleton not staged ({exc}); falling back to upstream snapshot_download...")

    if not have_fast_skeleton:
        snapshot_download(
            repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
        )

    eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)
    prev_p25 = json.loads(prev_p25_json.read_text(encoding="utf-8"))
    ref_evals = {
        k: prev_p25["per_model_results"][k]
        for k in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw")
    }

    # Reuse pre-computed v3 Gate 2 92-item eval if staged; otherwise evaluate on GPU
    eval_26_base: dict[str, Any] | None = None
    eval_24_base_cached: dict[str, Any] | None = None
    try:
        if not v3_g2_json.exists():
            dl_g2 = hf_hub_download(
                repo_id=args.staging_repo,
                filename=f"{args.v3_prefix}/phase25_ood_kld_report.json",
                local_dir=str(p2_dir),
            )
            shutil.copy2(dl_g2, v3_g2_json)
        v3_g2 = json.loads(v3_g2_json.read_text(encoding="utf-8"))
        eval_26_base = v3_g2["per_model_results"].get("la_quant_2.6bpw_base")
        eval_24_base_cached = v3_g2["per_model_results"].get("la_quant_2.4bpw_base")
        if eval_26_base is not None:
            log("Reused pre-verified 92-item Step C v3 Gate 2 eval from HF staging (saves ~45s)!")
    except Exception:
        pass

    if eval_26_base is None:
        eval_26_base = _eval_gguf_on_cache(la_26_base, eval_cache, label="la_quant_2.6bpw_base_v3")
    s26 = eval_26_base["summary"]
    log(
        f"[StepC Gate2 v3] LA-Quant-2.6bpw-base ({la_26_base.stat().st_size / 1e9:.3f} GB) | "
        f"OOD tw={s26['ood_perfectblend']['token_weighted_kld']:.5f} "
        f"med={s26['ood_perfectblend']['median_kld']:.5f} | "
        f"Vis tw={s26['vision_ui']['token_weighted_kld']:.5f} | "
        f"Code tw={s26['heldout_code']['token_weighted_kld']:.5f}"
    )

    eval_results: dict[str, Any] = {**ref_evals, "la_quant_2.6bpw_base": eval_26_base}
    if eval_24_base_cached is not None:
        eval_results["la_quant_2.4bpw_base"] = eval_24_base_cached
    paired_base = {
        "la_2.6_base_vs_unsloth_iq2_xxs": paired_kld_comparison(
            eval_26_base, ref_evals["unsloth_ud_iq2_xxs"]
        ),
        "la_2.6_base_vs_ora_2.6": paired_kld_comparison(eval_26_base, ref_evals["ora_2.6bpw"]),
        "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
            eval_26_base, ref_evals["ora_2.6bpw"], domain="vision_ui"
        ),
    }
    if not v3_g2_json.exists():
        v3_g2_json.write_text(
            json.dumps(
                {
                    "allocation_method": f"la_quant_{args.v3_prefix}",
                    "elapsed_s": round(time.monotonic() - t_start, 1),
                    "summary_by_model": {k: v["summary"] for k, v in eval_results.items()},
                    "paired_comparisons": paired_base,
                    "per_model_results": eval_results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if not args.skip_upload:
            api.upload_file(
                path_or_fileobj=str(v3_g2_json),
                path_in_repo=f"{args.v3_prefix}/phase25_ood_kld_report.json",
                repo_id=args.staging_repo,
                commit_message="feat(v200): upload v3 rich-imatrix outlier-aware Gate 2 KLD report",
            )

    # Step D: Phase 3 Block-Scale KL Tuning on LA-Quant-2.6bpw
    rep_26 = run_phase3_for_target(
        target="2.6bpw",
        base_gguf=la_26_base,
        eval_cache=eval_cache,
        train_cache=train_cache,
        llama_bin_dir=llama_bin_dir,
        staging_repo=args.staging_repo,
        init_eval_cached=eval_26_base,
        epochs=args.epochs,
        lr=args.lr,
        scale_anchor_wd=args.scale_anchor_wd,
        grad_accum=args.grad_accum,
        micro_batch_size=eff_mbs,
        eval_every=args.eval_every,
        smoke_steps=args.smoke_steps,
        patience=3,
        max_train_minutes=args.max_train_minutes,
        skip_upload=args.skip_upload,
    )

    elapsed_min = (time.monotonic() - t_start) / 60.0
    rep_24 = None
    if elapsed_min <= args.max_minutes_for_24:
        try:
            dl_24 = hf_hub_download(
                repo_id=args.staging_repo,
                filename=f"{args.v3_prefix}/Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf",
                local_dir=str(p2_dir),
            )
            shutil.copy2(dl_24, la_24_base)
            log(
                f"Budget allows LA-Quant-2.4bpw ({elapsed_min:.1f} min <= {args.max_minutes_for_24:.1f} min)..."
            )
            rep_24 = run_phase3_for_target(
                target="2.4bpw",
                base_gguf=la_24_base,
                eval_cache=eval_cache,
                train_cache=train_cache,
                llama_bin_dir=llama_bin_dir,
                staging_repo=args.staging_repo,
                init_eval_cached=eval_24_base_cached,
                epochs=args.epochs,
                lr=args.lr,
                scale_anchor_wd=args.scale_anchor_wd,
                grad_accum=args.grad_accum,
                micro_batch_size=eff_mbs,
                eval_every=args.eval_every,
                smoke_steps=args.smoke_steps,
                patience=3,
                max_train_minutes=args.max_train_minutes,
                skip_upload=args.skip_upload,
            )
        except Exception as exc:
            log(f"[Budget Guard] Skipping LA-Quant-2.4bpw: {exc}")
    else:
        log(
            f"[Budget Guard] Skipping LA-Quant-2.4bpw ({elapsed_min:.1f} min elapsed > {args.max_minutes_for_24:.1f} min)."
        )

    final_paired: dict[str, Any] = {
        "la_2.6_tuned_vs_unsloth_iq2_xxs": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            ref_evals["unsloth_ud_iq2_xxs"],
        ),
        "la_2.6_tuned_vs_ora_2.6": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            ref_evals["ora_2.6bpw"],
        ),
        "la_2.6_tuned_vs_ora_2.6_vision": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            ref_evals["ora_2.6bpw"],
            domain="vision_ui",
        ),
        "la_2.6_tuned_vs_unsloth_vision": paired_kld_comparison(
            {"summary": rep_26["disk_verified_eval"], "per_item": rep_26["disk_verified_per_item"]},
            ref_evals["unsloth_ud_iq2_xxs"],
            domain="vision_ui",
        ),
    }
    if rep_24 is not None:
        final_paired["la_2.4_tuned_vs_ora_2.4"] = paired_kld_comparison(
            {"summary": rep_24["disk_verified_eval"], "per_item": rep_24["disk_verified_per_item"]},
            ref_evals["ora_2.4bpw"],
        )

    summary_path = WORK_ROOT / "phase3_final_paired_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "gate2_v3_summary": {k: v["summary"] for k, v in eval_results.items()},
                "la_2.6_tuned_summary": rep_26["disk_verified_eval"],
                "la_2.4_tuned_summary": rep_24["disk_verified_eval"] if rep_24 else None,
                "final_paired_comparisons": final_paired,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if not args.skip_upload:
        api.upload_file(
            path_or_fileobj=str(summary_path),
            path_in_repo="phase3_final_paired_summary.json",
            repo_id=args.staging_repo,
            commit_message="feat(v200): upload final Phase 3 paired KLD summary vs Unsloth & Ora",
        )
    log("=== FAST PHASE 3 COMPLETE ===")
    log(json.dumps(final_paired, indent=2))


if __name__ == "__main__":
    main()
