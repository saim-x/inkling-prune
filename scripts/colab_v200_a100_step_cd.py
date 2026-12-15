"""Step C + Step D (`v2.0.0` `LA-Quant`) on Colab A100 80 GB.

Surgical root-cause fix for the `L00..17` base gap + Phase 3 L2-anchored Block-Scale KL Tuning:
1. Builds a rich 400-chunk (~205K-token) 13-gram-decontaminated balanced imatrix on A100 80 GB
   (`55%` FineWeb-Edu, `15%` Code, `15%` Math, `15%` Tool; fixing the 120-doc imatrix gap).
2. Computes exact outlier-aware `ffn_down` `Q2_0` sensitivity combined with the Autograd
   Loop-Jacobian profile (`J_L * E_L`), automatically protecting the highest-impact `ffn_down`
   outlier layers (`NVFP4`) and Coda exit (`IQ2_S / IQ4_NL`) inside `<= 8.45 GB` (`2.6bpw`) and
   `<= 7.75 GB` (`2.4bpw`).
3. Rebuilds base GGUFs with `BF16` attention control preservation + imatrix-weighted signed
   4-level optimal `Q2_0`, verifies Gate 2 paired OOD-64 / Vision-12 / Code-16 KLD, and runs
   Phase 3 differentiable block-scale KL tuning (`--scale-anchor-wd 1e-2`) with disk-verified
   final KLD, `llama-cli` sanity, and private HF upload.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scripts.colab_v200_phase2_allocate import (
    BUDGET_2_4BPW_BYTES,
    BUDGET_2_6BPW_BYTES,
    DEFAULT_STAGING_REPO,
    FIXED_NON_EXPERT_OVERHEAD_BYTES,
    _load_inkling2_model,
    build_non_moe_tensor_rules_from_reference,
    build_v200_decontaminator,
    evaluate_model_on_teacher_cache,
    paired_kld_comparison,
    quantize_allocation_to_gguf,
)
from scripts.colab_v200_phase3_scale_tune import (
    build_tuning_corpus,
    cache_training_teacher_logprobs,
)
from scripts.colab_v200_phase25_and_3 import (
    REF_GGUF_SPECS,
    UPSTREAM_DIR,
    WORK_ROOT,
    _load_gguf_student_skeleton,
    run_phase3_for_target,
)
from scripts.colab_wave2_a100 import UPSTREAM_REPO, UPSTREAM_SHA, _collect_streaming_texts
from scripts.colab_wave2_gguf_l4 import setup_llama_toolchain
from transformers import AutoProcessor

from inkling_prune.quant.allocator import QuantOption, TensorSensitivity, solve_mckp
from inkling_prune.quant.gguf_blocks import (
    _read_unscaled_tensor_fp32,
    dequantize_blocks_torch,
    index_gguf_file,
    quantize_q2_0_signed_4level,
)
from inkling_prune.quant.inkling2_adapter import attach_gguf_scales_to_hf_inkling2


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-StepCD] {msg}", flush=True)


def build_rich_decontaminated_imatrix(
    *,
    llama_bin_dir: Path,
    base_auto_gguf: Path,
    dec: Any,
    out_imatrix: Path,
    n_chunks: int = 400,
) -> Path:
    """Generate a rich 400-chunk (~205K-token) balanced general+code+math+tool imatrix on A100."""
    if out_imatrix.exists() and out_imatrix.stat().st_size > 50_000_000:
        log(
            f"Reusing existing rich imatrix: {out_imatrix} ({out_imatrix.stat().st_size / 1e6:.1f} MB)"
        )
        return out_imatrix

    corpus_path = WORK_ROOT / "imatrix_corpus_rich_v200.txt"
    if not corpus_path.exists() or corpus_path.stat().st_size < 500_000:
        parts: list[str] = []
        # Balanced 55% FineWeb-Edu general prose + 15% Code + 15% Math + 15% Tool (all 13-gram decontaminated)
        for ds_name, cfg, split, field, target, skip_n in (
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", 260, 1200),
            ("nvidia/OpenCodeInstruct", None, "train", "output", 75, 1200),
            ("nvidia/OpenMathReasoning", None, "cot", "generated_solution", 75, 1200),
            (
                "NousResearch/hermes-function-calling-v1",
                "func_calling_singleturn",
                "train",
                "conversations",
                70,
                800,
            ),
        ):
            texts, rem = _collect_streaming_texts(
                ds_name,
                cfg,
                split,
                field,
                target,
                dec,
                skip_n=skip_n,
                min_chars=300,
                max_chars=4500,
            )
            parts.extend(texts)
            log(f"  Rich imatrix source {ds_name}: {len(texts)} docs (decontam_removed={rem})")
        corpus_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        log(
            f"Built rich imatrix corpus -> {corpus_path} ({corpus_path.stat().st_size / 1e6:.2f} MB)"
        )

    t0 = time.monotonic()
    cmd = [
        str(llama_bin_dir / "llama-imatrix"),
        "-m",
        str(base_auto_gguf),
        "-f",
        str(corpus_path),
        "-o",
        str(out_imatrix),
        "-ngl",
        "99",
        "-fa",
        "on",
        "--chunks",
        str(n_chunks),
        "--chunk",
        "512",
        "-t",
        str(max(4, os.cpu_count() or 8)),
    ]
    log(f"Running llama-imatrix ({n_chunks} chunks x 512 tok = ~{n_chunks * 512:,} tok) on A100...")
    subprocess.run(cmd, check=True)
    log(
        f"Built rich imatrix in {time.monotonic() - t0:.1f}s -> {out_imatrix} ({out_imatrix.stat().st_size / 1e6:.1f} MB)"
    )
    return out_imatrix


@torch.no_grad()
def build_outlier_aware_jacobian_sensitivities(
    *,
    sens_items: list[TensorSensitivity],
    jac_profile: dict[str, Any],
    rich_imatrix: Path,
    base_auto_gguf: Path,
    swiglu_gain: float = 0.55,
    outlier_gamma: float = 0.35,
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    """Combine exact Autograd Loop-Jacobian (`J_L * E_L`) with TRUE GPU imatrix-weighted Q2_0 error
    and per-layer `ffn_down` outlier clipping amplification (`(max_h / med_h)^outlier_gamma`).
    """
    idx_im = index_gguf_file(rich_imatrix)
    idx_b = index_gguf_file(base_auto_gguf)
    grad2_sum = jac_profile["grad2_sum"]
    pass_counts = jac_profile["pass_counts"]

    dn_true_q2_rel: dict[int, float] = {}
    dn_outlier_ratio: dict[int, float] = {}
    dn_energy_rich: dict[int, float] = {}

    t0 = time.monotonic()
    for l_idx in range(24):
        dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
        s2 = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.in_sum2", device="cuda:0")
        cnt = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.counts", device="cuda:0").clamp_min(
            1.0
        )
        h_in = s2 / cnt  # (128, 1152)
        med_h = float(h_in.median().item())
        max_h = float(h_in.max().item())
        dn_outlier_ratio[l_idx] = max_h / max(med_h, 1e-8)

        w_raw = _read_unscaled_tensor_fp32(idx_b, dn_name, device="cuda:0")
        imp = h_in + 0.05 * h_in.mean(dim=-1, keepdim=True)
        q_blk = quantize_q2_0_signed_4level(w_raw, importance=imp.unsqueeze(1), n_iters=4)
        w_deq = dequantize_blocks_torch(torch.from_numpy(q_blk).cuda(), 42).reshape_as(w_raw)

        # True activation-weighted relative error of Q2_0 on this layer's real weights
        h3 = h_in.unsqueeze(1)
        num = float(((w_deq - w_raw).pow(2) * h3).sum().item())
        den = float((w_raw.pow(2) * h3).sum().item())
        dn_true_q2_rel[l_idx] = num / max(den, 1e-12)

        # True scaled energy (include .scale if present)
        sc_name = f"blk.{l_idx}.ffn_down_exps.scale"
        if sc_name in idx_b.tensors:
            sc = _read_unscaled_tensor_fp32(idx_b, sc_name, device="cuda:0").reshape(-1, 1, 1)
            dn_energy_rich[l_idx] = float(
                ((w_raw * sc).pow(2).sum(dim=1) * h_in).sum().item() / 128.0
            )
        else:
            dn_energy_rich[l_idx] = float((w_raw.pow(2).sum(dim=1) * h_in).sum().item() / 128.0)
        del w_raw, w_deq, s2, cnt, h_in, imp
    torch.cuda.empty_cache()
    log(
        f"Measured exact GPU imatrix-weighted Q2_0 relative errors on all 24 layers in {time.monotonic() - t0:.1f}s"
    )

    # Normalize outlier amplification around median ratio so average scale stays O(1)
    med_out_ratio = float(np.median(list(dn_outlier_ratio.values())))
    out_items: list[TensorSensitivity] = []
    for it in sens_items:
        l_idx = it.layer_idx
        n_passes = float(max(1, pass_counts[l_idx]))
        per_pass_je = (float(grad2_sum[l_idx]) / n_passes) * float(dn_energy_rich[l_idx])

        new_opts: list[QuantOption] = []
        if it.category == "ffn_down_exps":
            # Outlier clipping amplifier: 4-level Q2_0 degrades sharply on high-kurtosis layers
            out_amp = (dn_outlier_ratio[l_idx] / max(med_out_ratio, 1.0)) ** outlier_gamma
            for o in it.options:
                if o.type_name == "Q2_0":
                    r_eff = dn_true_q2_rel[l_idx] * out_amp
                    vis_ratio = o.vision_error / max(o.text_error, 1e-12)
                    t_err = r_eff * per_pass_je
                    v_err = r_eff * vis_ratio * per_pass_je
                else:
                    # NVFP4 (0.0 error on L00..19) or IQ4_NL (tiny ~0.008 error on L20..23)
                    t_err = o.text_error * per_pass_je
                    v_err = o.vision_error * per_pass_je
                new_opts.append(
                    QuantOption(
                        type_name=o.type_name,
                        type_id=o.type_id,
                        bpw=o.bpw,
                        n_bytes=o.n_bytes,
                        text_error=t_err,
                        vision_error=v_err,
                    )
                )
        else:
            scale = per_pass_je * swiglu_gain
            for o in it.options:
                new_opts.append(
                    QuantOption(
                        type_name=o.type_name,
                        type_id=o.type_id,
                        bpw=o.bpw,
                        n_bytes=o.n_bytes,
                        text_error=o.text_error * scale,
                        vision_error=o.vision_error * scale,
                    )
                )

        out_items.append(
            TensorSensitivity(
                name=it.name,
                layer_idx=l_idx,
                region=it.region,
                category=it.category,
                n_elements=it.n_elements,
                pass_energies=it.pass_energies,
                loop_multiplier=n_passes,
                options=tuple(new_opts),
            )
        )

    diag = {
        "swiglu_gain": swiglu_gain,
        "outlier_gamma": outlier_gamma,
        "dn_true_q2_rel": {str(k): round(v, 5) for k, v in dn_true_q2_rel.items()},
        "dn_outlier_ratio": {str(k): round(v, 1) for k, v in dn_outlier_ratio.items()},
        "dn_energy_rich": {str(k): round(v, 2) for k, v in dn_energy_rich.items()},
    }
    return out_items, diag


def main() -> None:
    parser = argparse.ArgumentParser(description="v2.0.0 Step C + Step D on A100 80 GB")
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--imatrix-chunks", type=int, default=400)
    parser.add_argument("--tokens", type=int, default=240_000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--scale-anchor-wd", type=float, default=1e-2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--max-a100-minutes", type=float, default=28.0)
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"Running Step C + D on {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")

    llama_bin_dir, convert_py = setup_llama_toolchain(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
    )

    p2_dir = WORK_ROOT / "p2_cache"
    p25_dir = WORK_ROOT / "phase25_staging"
    ref_dir = WORK_ROOT / "ref_ggufs"
    for d in (p2_dir, p25_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    eval_cache_path = WORK_ROOT / "teacher_eval_cache_v25.pt"
    prof_cache_path = WORK_ROOT / "sensitivity_profile_v25.pt"
    jac_cache_path = WORK_ROOT / "loop_jacobian_profile_v25.pt"
    ood_json = p2_dir / "phase2_staging/ood_eval_prompts_and_replies.json"
    prev_p25_json = p25_dir / "phase25_ood_kld_report.json"

    for hf_rel, dst in (
        ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
        ("phase25_staging/sensitivity_profile_v25.pt", prof_cache_path),
        ("phase25_staging/loop_jacobian_profile_v25.pt", jac_cache_path),
        ("phase25_staging/phase25_ood_kld_report.json", prev_p25_json),
        ("phase2_staging/ood_eval_prompts_and_replies.json", ood_json),
    ):
        if not dst.exists() or dst.stat().st_size == 0:
            dl = hf_hub_download(repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if Path(dl).resolve() != dst.resolve():
                shutil.copy2(dl, dst)

    ref_files: dict[str, Path] = {}
    for label in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw"):
        repo_id, fname = REF_GGUF_SPECS[label]
        ref_files[label] = Path(
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(ref_dir))
        )

    ood_replies = json.loads(ood_json.read_text(encoding="utf-8"))
    dec = build_v200_decontaminator([x["prompt"] for x in ood_replies])
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)
    eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    sens_items, prof_diag = torch.load(prof_cache_path, map_location="cpu", weights_only=False)
    jac_profile = torch.load(jac_cache_path, map_location="cpu", weights_only=False)
    prev_p25 = json.loads(prev_p25_json.read_text(encoding="utf-8"))
    ref_evals = {
        k: prev_p25["per_model_results"][k]
        for k in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw")
    }

    # Step C.1: Convert upstream -> base_auto.gguf + build rich 400-chunk balanced imatrix on A100
    base_auto_gguf = WORK_ROOT / "inkling2_base_auto.gguf"
    if not base_auto_gguf.exists() or base_auto_gguf.stat().st_size < 10_000_000_000:
        log("Converting upstream Inkling-2-Mini -> base_auto.gguf (--outtype auto)...")
        subprocess.run(
            [
                "python3",
                str(convert_py),
                str(UPSTREAM_DIR),
                "--outfile",
                str(base_auto_gguf),
                "--outtype",
                "auto",
            ],
            check=True,
        )

    rich_imatrix = WORK_ROOT / "imatrix_rich_v200.gguf"
    if not rich_imatrix.exists() or rich_imatrix.stat().st_size < 50_000_000:
        try:
            dl_im = hf_hub_download(
                repo_id=args.staging_repo,
                filename="phase25_staging/imatrix_rich_v200.gguf",
                local_dir=str(p2_dir),
            )
            shutil.copy2(dl_im, rich_imatrix)
            log(
                f"Reused HF-checkpointed rich imatrix -> {rich_imatrix} ({rich_imatrix.stat().st_size / 1e6:.1f} MB)"
            )
        except Exception:
            rich_imatrix = build_rich_decontaminated_imatrix(
                llama_bin_dir=llama_bin_dir,
                base_auto_gguf=base_auto_gguf,
                dec=dec,
                out_imatrix=rich_imatrix,
                n_chunks=args.imatrix_chunks,
            )
            if not args.skip_upload:
                api.upload_file(
                    path_or_fileobj=str(rich_imatrix),
                    path_in_repo="phase25_staging/imatrix_rich_v200.gguf",
                    repo_id=args.staging_repo,
                    commit_message="feat(v200): upload rich balanced decontaminated imatrix",
                )

    # Step C.2: Outlier-Aware True-Q2_0 + Autograd Loop-Jacobian MCKP
    oa_items, oa_diag = build_outlier_aware_jacobian_sensitivities(
        sens_items=sens_items,
        jac_profile=jac_profile,
        rich_imatrix=rich_imatrix,
        base_auto_gguf=base_auto_gguf,
        swiglu_gain=0.55,
        outlier_gamma=0.35,
    )
    total_params = 26_070_000_000
    alloc_26 = solve_mckp(
        oa_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=0.25,
    )
    alloc_24 = solve_mckp(
        oa_items,
        BUDGET_2_4BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=0.25,
    )
    alloc_agn = solve_mckp(
        oa_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=False,
        vision_aware=True,
        vision_alpha=0.25,
    )
    log("=== Step C Outlier-Aware Loop-Jacobian Layer Map (v3) ===")
    for l_idx in range(24):
        gu_k = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        dn_k = f"blk.{l_idx}.ffn_down_exps.weight"
        log(
            f"  blk.{l_idx:02d} | 2.6bpw: {alloc_26.assignments[gu_k]:7s} / {alloc_26.assignments[dn_k]:6s} | "
            f"2.4bpw: {alloc_24.assignments[gu_k]:7s} / {alloc_24.assignments[dn_k]:6s} | "
            f"out_ratio={oa_diag['dn_outlier_ratio'][str(l_idx)]:6.1f}x"
        )

    v3_dir = WORK_ROOT / "phase25_v3"
    v3_dir.mkdir(parents=True, exist_ok=True)
    alloc_report = {
        "method": "outlier_aware_loop_jacobian_v3_rich_imatrix_q2_0",
        "profiling_diagnostics": prof_diag,
        "outlier_aware_diagnostics": oa_diag,
        "loop_jacobian_profile": jac_profile,
        "la_quant_2.6bpw": alloc_26.__dict__,
        "la_quant_2.4bpw": alloc_24.__dict__,
        "ablation_loop_agnostic_2.6bpw": alloc_agn.__dict__,
        "loop_aware_vs_agnostic_diffs": {
            k: {"loop_aware": alloc_26.assignments[k], "loop_agnostic": alloc_agn.assignments[k]}
            for k in sorted(alloc_26.assignments)
            if alloc_26.assignments[k] != alloc_agn.assignments[k]
        },
    }
    (v3_dir / "phase25_allocations.json").write_text(
        json.dumps(alloc_report, indent=2) + "\n", encoding="utf-8"
    )

    non_moe_rules = build_non_moe_tensor_rules_from_reference(ref_files["unsloth_ud_iq2_xxs"])
    la_26_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"

    q_meta_26 = quantize_allocation_to_gguf(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=rich_imatrix,
        alloc=alloc_26,
        non_moe_rules=non_moe_rules,
        out_gguf=la_26_base,
        rules_file=WORK_ROOT / "tensor_types_v3_2.6bpw.txt",
    )
    assert q_meta_26["sanity_passed"], "v3 LA-Quant-2.6bpw-base failed sanity!"

    # Gate 2 full 92-item eval on new LA-Quant-2.6bpw-base
    eval_model = _load_gguf_student_skeleton(UPSTREAM_DIR)
    attach_gguf_scales_to_hf_inkling2(
        eval_model,
        la_26_base,
        tune_lm_head=True,
        tune_experts=True,
        tune_nvfp4_outer_scales=False,
        load_non_tuned_from_gguf=True,
        expected_match_count=49,
        device="cuda:0",
    )
    eval_model.to("cuda:0").eval()
    eval_26_base = evaluate_model_on_teacher_cache(
        eval_model, eval_cache, label="la_quant_2.6bpw_base_v3"
    )
    del eval_model
    gc.collect()
    torch.cuda.empty_cache()

    s26 = eval_26_base["summary"]
    log(
        f"[StepC Gate2 v3] LA-Quant-2.6bpw-base ({la_26_base.stat().st_size / 1e9:.3f} GB) | "
        f"OOD tw={s26['ood_perfectblend']['token_weighted_kld']:.5f} "
        f"med={s26['ood_perfectblend']['median_kld']:.5f} | "
        f"Vis tw={s26['vision_ui']['token_weighted_kld']:.5f} | "
        f"Code tw={s26['heldout_code']['token_weighted_kld']:.5f}"
    )

    eval_results: dict[str, Any] = {
        **ref_evals,
        "la_quant_2.6bpw_base": eval_26_base,
    }
    paired_base = {
        "la_2.6_base_vs_unsloth_iq2_xxs": paired_kld_comparison(
            eval_26_base, ref_evals["unsloth_ud_iq2_xxs"]
        ),
        "la_2.6_base_vs_ora_2.6": paired_kld_comparison(eval_26_base, ref_evals["ora_2.6bpw"]),
        "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
            eval_26_base, ref_evals["ora_2.6bpw"], domain="vision_ui"
        ),
    }
    (v3_dir / "phase25_ood_kld_report.json").write_text(
        json.dumps(
            {
                "allocation_method": "outlier_aware_loop_jacobian_v3_rich_imatrix_q2_0",
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "quantize_runs": {"la_quant_2.6bpw_base": q_meta_26},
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
        api.upload_folder(
            folder_path=str(v3_dir),
            repo_id=args.staging_repo,
            path_in_repo="phase25_v3",
            commit_message="feat(v200): upload v3 rich-imatrix outlier-aware LA-Quant-2.6bpw-base & Gate 2 report",
        )

    # Step D: Build/pull Phase 3 train_cache on A100 80 GB & tune LA-Quant-2.6bpw (with --scale-anchor-wd)
    train_cache_path = WORK_ROOT / f"teacher_train_cache_{args.tokens}_k64.pt"
    if not train_cache_path.exists():
        for hf_rel in (
            f"phase25_v3/{train_cache_path.name}",
            f"phase25_staging/{train_cache_path.name}",
        ):
            try:
                dl_tc = hf_hub_download(
                    repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir)
                )
                shutil.copy2(dl_tc, train_cache_path)
                log(
                    f"Reused HF-checkpointed train cache {hf_rel} -> {train_cache_path} ({train_cache_path.stat().st_size / 1e6:.1f} MB)"
                )
                break
            except Exception:
                pass
    if not train_cache_path.exists():
        # Cache fresh diverse balanced tokens on 100% GPU-resident A100 80 GB (~2.5 min!)
        log(
            f"Caching {args.tokens:,} balanced multimodal training tokens on 100% GPU-resident A100 80 GB..."
        )
        teacher = _load_inkling2_model(UPSTREAM_DIR)
        train_items = build_tuning_corpus(
            processor,
            dec,
            WORK_ROOT / "tune_images",
            target_tokens=args.tokens,
            seq_len=512,
            vision_ratio=0.06,
        )
        train_cache = cache_training_teacher_logprobs(teacher, train_items, top_k=64, batch_size=4)
        torch.save(train_cache, train_cache_path)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()
        if not args.skip_upload:
            api.upload_file(
                path_or_fileobj=str(train_cache_path),
                path_in_repo=f"phase25_v3/{train_cache_path.name}",
                repo_id=args.staging_repo,
                commit_message=f"chore(v200): checkpoint A100 Phase 3 teacher train cache ({args.tokens} tokens)",
            )
    else:
        train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)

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
        micro_batch_size=args.micro_batch_size,
        eval_every=10,
        smoke_steps=10,
        patience=3,
        skip_upload=args.skip_upload,
    )

    # Check A100 wall-clock budget before building & tuning LA-Quant-2.4bpw
    elapsed_min = (time.monotonic() - t_start) / 60.0
    rep_24 = None
    if elapsed_min <= args.max_a100_minutes - 8.5:
        log(
            f"Budget allows LA-Quant-2.4bpw ({elapsed_min:.1f} min elapsed <= {args.max_a100_minutes - 8.5:.1f} min)..."
        )
        q_meta_24 = quantize_allocation_to_gguf(
            llama_bin_dir=llama_bin_dir,
            base_auto_gguf=base_auto_gguf,
            imatrix_path=rich_imatrix,
            alloc=alloc_24,
            non_moe_rules=non_moe_rules,
            out_gguf=la_24_base,
            rules_file=WORK_ROOT / "tensor_types_v3_2.4bpw.txt",
        )
        assert q_meta_24["sanity_passed"], "v3 LA-Quant-2.4bpw-base failed sanity!"
        rep_24 = run_phase3_for_target(
            target="2.4bpw",
            base_gguf=la_24_base,
            eval_cache=eval_cache,
            train_cache=train_cache,
            llama_bin_dir=llama_bin_dir,
            staging_repo=args.staging_repo,
            epochs=args.epochs,
            lr=args.lr,
            scale_anchor_wd=args.scale_anchor_wd,
            grad_accum=args.grad_accum,
            micro_batch_size=args.micro_batch_size,
            eval_every=10,
            smoke_steps=10,
            patience=3,
            skip_upload=args.skip_upload,
        )
    else:
        log(
            f"[Budget Guard] Skipping LA-Quant-2.4bpw ({elapsed_min:.1f} min elapsed on A100; staying strictly under 10-unit cap)."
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
    log("=== STEP C + STEP D COMPLETE ===")
    log(json.dumps(final_paired, indent=2))


if __name__ == "__main__":
    main()
