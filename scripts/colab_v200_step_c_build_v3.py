"""Step C (`v2.0.0` `LA-Quant`) Standalone Base-GGUF Builder & Gate 2 Verifier (T4 High-RAM).

Builds the v3 outlier-aware Loop-Jacobian base GGUFs (`2.6bpw` and `2.4bpw`) using the already-staged
618-chunk balanced decontaminated `imatrix_rich_v200.gguf`, extracts and stages `non_expert_state.pt`
(`~3.2 GB`) so A100 Phase 3 skips the 19.5 GB upstream download and 90s disk offload, and runs exact
92-item Gate 2 paired KLD verification using 100% GPU-resident `_FrozenGGUFExperts` (`~10.8 GiB` VRAM).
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

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from scripts.colab_v200_a100_step_cd import build_outlier_aware_jacobian_sensitivities
from scripts.colab_v200_phase2_allocate import (
    BUDGET_2_4BPW_BYTES,
    BUDGET_2_6BPW_BYTES,
    DEFAULT_STAGING_REPO,
    FIXED_NON_EXPERT_OVERHEAD_BYTES,
    build_non_moe_tensor_rules_from_reference,
    evaluate_model_on_teacher_cache,
    paired_kld_comparison,
    quantize_allocation_to_gguf,
)
from scripts.colab_v200_phase25_and_3 import (
    REF_GGUF_SPECS,
    UPSTREAM_DIR,
    WORK_ROOT,
    _extract_non_expert_state_once,
    _FrozenGGUFExperts,
    _load_gguf_student_skeleton,
)
from scripts.colab_wave2_a100 import UPSTREAM_REPO, UPSTREAM_SHA
from scripts.colab_wave2_gguf_l4 import setup_llama_toolchain

from inkling_prune.quant.allocator import solve_mckp
from inkling_prune.quant.gguf_blocks import (
    _read_unscaled_tensor_fp32,
    index_gguf_file,
    read_tensor_blocks,
)
from inkling_prune.quant.inkling2_adapter import (
    dequantize_gguf_tensor_to_torch,
    get_hf_llm_layers,
    load_gguf_weights_into_hf_inkling2,
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-StepC-v3] {msg}", flush=True)


@torch.no_grad()
def eval_gguf_frozen_gpu(
    gguf_path: Path,
    eval_cache: list[dict[str, Any]],
    *,
    label: str,
) -> dict[str, Any]:
    """Exact 100% GPU-resident GGUF evaluation using `_FrozenGGUFExperts` (~10.8 GiB VRAM)."""
    t0 = time.monotonic()
    model = _load_gguf_student_skeleton(UPSTREAM_DIR)
    idx = index_gguf_file(gguf_path)

    # 1. Dequantize lm_head (`output.weight`) from GGUF onto GPU (handles vocab padding)
    w_lm = dequantize_gguf_tensor_to_torch(
        idx, "output.weight", device="cuda:0", dtype=torch.bfloat16
    )
    out_vocab = int(model.lm_head.weight.shape[0])
    model.lm_head.weight = torch.nn.Parameter(w_lm[:out_vocab].contiguous(), requires_grad=False)
    del w_lm

    # 2. Load quantized non-expert weights (token_embd + attention projections) into skeleton
    load_gguf_weights_into_hf_inkling2(
        model,
        gguf_path,
        skip_lm_head=True,
        skip_expert_layers=set(range(24)),
        device="cuda:0",
    )

    # 3. Attach frozen packed uint8 GGML expert blocks directly onto GPU (no FP32 scale shadow copies)
    layers = get_hf_llm_layers(model)
    for l_idx, layer in enumerate(layers):
        gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
        gu_sc_name = f"blk.{l_idx}.ffn_gate_up_exps.scale"
        dn_sc_name = f"blk.{l_idx}.ffn_down_exps.scale"

        gu_info = idx.tensors[gu_name]
        dn_info = idx.tensors[dn_name]
        gu_shape = tuple(reversed(gu_info.dims))
        dn_shape = tuple(reversed(dn_info.dims))

        gu_b_np, _ = read_tensor_blocks(idx, gu_name)
        gu_blocks = (
            torch.from_numpy(gu_b_np.copy()).reshape(gu_shape[0], -1, gu_b_np.shape[-1]).cuda()
        )
        dn_b_np, _ = read_tensor_blocks(idx, dn_name)
        dn_blocks = (
            torch.from_numpy(dn_b_np.copy()).reshape(dn_shape[0], -1, dn_b_np.shape[-1]).cuda()
        )

        gu_outer = (
            _read_unscaled_tensor_fp32(idx, gu_sc_name, device="cuda:0")
            if gu_sc_name in idx.tensors
            else None
        )
        dn_outer = (
            _read_unscaled_tensor_fp32(idx, dn_sc_name, device="cuda:0")
            if dn_sc_name in idx.tensors
            else None
        )

        layer.mlp.experts = _FrozenGGUFExperts(
            layer.mlp.experts,
            gu_blocks=gu_blocks,
            gu_type_id=gu_info.type_id,
            gu_shape=(int(gu_shape[0]), int(gu_shape[1]), int(gu_shape[2])),
            gu_outer=gu_outer,
            dn_blocks=dn_blocks,
            dn_type_id=dn_info.type_id,
            dn_shape=(int(dn_shape[0]), int(dn_shape[1]), int(dn_shape[2])),
            dn_outer=dn_outer,
        )

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert not meta_left, f"Unexpected meta params remaining: {meta_left[:5]}"
    for p in model.parameters():
        p.requires_grad_(False)
    model.to("cuda:0").eval()
    torch.cuda.empty_cache()
    vram_gib = torch.cuda.memory_allocated() / (1024**3)
    log(
        f"[{label}] Loaded GPU-resident frozen GGUF in {time.monotonic() - t0:.1f}s | VRAM={vram_gib:.2f} GiB"
    )

    res = evaluate_model_on_teacher_cache(model, eval_cache, label=label)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(
        description="v2.0.0 Step C standalone v3 base GGUF build & Gate 2 eval"
    )
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--v3-prefix", default="phase25_v3")
    parser.add_argument("--swiglu-gain", type=float, default=0.55)
    parser.add_argument("--outlier-gamma", type=float, default=0.35)
    parser.add_argument("--non-moe-rules-file", type=str, default="")
    parser.add_argument("--skip-24", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(f"Running Step C v3 builder on {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")

    llama_bin_dir, convert_py = setup_llama_toolchain(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )

    p2_dir = WORK_ROOT / "p2_cache"
    v3_dir = WORK_ROOT / "phase25_v3"
    p2_dir.mkdir(parents=True, exist_ok=True)
    v3_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    eval_cache_path = WORK_ROOT / "teacher_eval_cache_v25.pt"
    prof_cache_path = WORK_ROOT / "sensitivity_profile_v25.pt"
    jac_cache_path = WORK_ROOT / "loop_jacobian_profile_v25.pt"
    rich_imatrix = WORK_ROOT / "imatrix_rich_v200.gguf"
    prev_p25_json = WORK_ROOT / "phase25_ood_kld_report_prev.json"

    for hf_rel, dst in (
        ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
        ("phase25_staging/sensitivity_profile_v25.pt", prof_cache_path),
        ("phase25_staging/loop_jacobian_profile_v25.pt", jac_cache_path),
        ("phase25_staging/imatrix_rich_v200.gguf", rich_imatrix),
        ("phase25_staging/phase25_ood_kld_report.json", prev_p25_json),
    ):
        if not dst.exists() or dst.stat().st_size == 0:
            log(f"Downloading {hf_rel}...")
            dl = hf_hub_download(repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir))
            if Path(dl).resolve() != dst.resolve():
                shutil.copy2(dl, dst)
        log(f"  Ready: {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")

    log("Downloading upstream thinkingmachines/Inkling-2-Mini...")
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
    )

    # 1. Extract & upload compact non_expert_state.pt (~3.2 GB) + config.json for zero-overhead A100 Phase 3
    non_exp_path = _extract_non_expert_state_once(UPSTREAM_DIR, WORK_ROOT / "non_expert_state.pt")
    if not args.skip_upload:
        log(
            "Uploading non_expert_state.pt + config.json to HF staging for zero-overhead A100 Phase 3..."
        )
        api.upload_file(
            path_or_fileobj=str(non_exp_path),
            path_in_repo=f"{args.v3_prefix}/non_expert_state.pt",
            repo_id=args.staging_repo,
            commit_message="chore(v200): stage compact non_expert_state.pt skeleton for fast A100 Phase 3",
        )
        api.upload_file(
            path_or_fileobj=str(UPSTREAM_DIR / "config.json"),
            path_in_repo=f"{args.v3_prefix}/config.json",
            repo_id=args.staging_repo,
            commit_message="chore(v200): stage Inkling-2-Mini config.json for fast A100 Phase 3",
        )

    # 2. Convert upstream -> base_auto.gguf (--outtype auto)
    base_auto_gguf = WORK_ROOT / "inkling2_base_auto.gguf"
    if not base_auto_gguf.exists() or base_auto_gguf.stat().st_size < 10_000_000_000:
        t_conv = time.monotonic()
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
        log(
            f"Converted base_auto.gguf ({base_auto_gguf.stat().st_size / 1e9:.3f} GB) in {time.monotonic() - t_conv:.1f}s"
        )

    # 3. Load non-MoE quantization rules (prefer tiny uploaded rules file; fallback to Unsloth GGUF)
    if args.non_moe_rules_file and Path(args.non_moe_rules_file).exists():
        non_moe_rules = [
            ln.strip()
            for ln in Path(args.non_moe_rules_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        log(f"Loaded {len(non_moe_rules)} non-MoE rules from {args.non_moe_rules_file}")
    else:
        repo_id, fname = REF_GGUF_SPECS["unsloth_ud_iq2_xxs"]
        ref_unsloth = Path(
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(WORK_ROOT / "ref_ggufs"))
        )
        non_moe_rules = build_non_moe_tensor_rules_from_reference(ref_unsloth)

    # 4. Outlier-aware Loop-Jacobian MCKP allocation
    sens_items, prof_diag = torch.load(prof_cache_path, map_location="cpu", weights_only=False)
    jac_profile = torch.load(jac_cache_path, map_location="cpu", weights_only=False)
    oa_items, oa_diag = build_outlier_aware_jacobian_sensitivities(
        sens_items=sens_items,
        jac_profile=jac_profile,
        rich_imatrix=rich_imatrix,
        base_auto_gguf=base_auto_gguf,
        swiglu_gain=args.swiglu_gain,
        outlier_gamma=args.outlier_gamma,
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
    log("=== Step C v3 Outlier-Aware Loop-Jacobian Layer Map ===")
    for l_idx in range(24):
        gu_k = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        dn_k = f"blk.{l_idx}.ffn_down_exps.weight"
        log(
            f"  blk.{l_idx:02d} | 2.6bpw: {alloc_26.assignments[gu_k]:7s} / {alloc_26.assignments[dn_k]:6s} | "
            f"2.4bpw: {alloc_24.assignments[gu_k]:7s} / {alloc_24.assignments[dn_k]:6s} | "
            f"q2_rel={oa_diag['dn_true_q2_rel'][str(l_idx)]:.4f} out={oa_diag['dn_outlier_ratio'][str(l_idx)]:6.1f}x"
        )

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
    alloc_json_path = v3_dir / "phase25_allocations.json"
    alloc_json_path.write_text(json.dumps(alloc_report, indent=2) + "\n", encoding="utf-8")

    # 5. Quantize & GPU signed-4L Q2_0 upgrade + llama-cli sanity
    la_26_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"
    q_runs: dict[str, Any] = {}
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
    q_runs["la_quant_2.6bpw_base"] = q_meta_26

    if not args.skip_24:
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
        q_runs["la_quant_2.4bpw_base"] = q_meta_24

    # Free base_auto_gguf disk space once quantization is done
    if base_auto_gguf.exists():
        base_auto_gguf.unlink()

    # Incremental checkpoint: upload base GGUFs & allocation report BEFORE Gate 2 eval
    if not args.skip_upload:
        log(f"Checkpointing v3 base GGUFs & allocations -> {args.staging_repo}/{args.v3_prefix}...")
        api.upload_folder(
            folder_path=str(v3_dir),
            repo_id=args.staging_repo,
            path_in_repo=args.v3_prefix,
            commit_message="feat(v200): checkpoint v3 rich-imatrix outlier-aware LA-Quant base GGUFs & allocations",
        )

    # 6. Full 92-item Gate 2 paired KLD evaluation on GPU (100% GPU-resident `_FrozenGGUFExperts`)
    eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    prev_p25 = json.loads(prev_p25_json.read_text(encoding="utf-8"))
    ref_evals = {
        k: prev_p25["per_model_results"][k]
        for k in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw")
    }

    eval_26_base = eval_gguf_frozen_gpu(la_26_base, eval_cache, label="la_quant_2.6bpw_base_v3")
    s26 = eval_26_base["summary"]
    log(
        f"[StepC Gate2 v3] LA-Quant-2.6bpw-base ({la_26_base.stat().st_size / 1e9:.3f} GB) | "
        f"OOD tw={s26['ood_perfectblend']['token_weighted_kld']:.5f} "
        f"med={s26['ood_perfectblend']['median_kld']:.5f} | "
        f"Vis tw={s26['vision_ui']['token_weighted_kld']:.5f} | "
        f"Code tw={s26['heldout_code']['token_weighted_kld']:.5f}"
    )

    eval_results: dict[str, Any] = {**ref_evals, "la_quant_2.6bpw_base": eval_26_base}
    paired_base: dict[str, Any] = {
        "la_2.6_base_vs_unsloth_iq2_xxs": paired_kld_comparison(
            eval_26_base, ref_evals["unsloth_ud_iq2_xxs"]
        ),
        "la_2.6_base_vs_ora_2.6": paired_kld_comparison(eval_26_base, ref_evals["ora_2.6bpw"]),
        "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
            eval_26_base, ref_evals["ora_2.6bpw"], domain="vision_ui"
        ),
        "la_2.6_base_vs_unsloth_vision": paired_kld_comparison(
            eval_26_base, ref_evals["unsloth_ud_iq2_xxs"], domain="vision_ui"
        ),
    }

    if not args.skip_24 and la_24_base.exists():
        eval_24_base = eval_gguf_frozen_gpu(la_24_base, eval_cache, label="la_quant_2.4bpw_base_v3")
        s24 = eval_24_base["summary"]
        log(
            f"[StepC Gate2 v3] LA-Quant-2.4bpw-base ({la_24_base.stat().st_size / 1e9:.3f} GB) | "
            f"OOD tw={s24['ood_perfectblend']['token_weighted_kld']:.5f} "
            f"med={s24['ood_perfectblend']['median_kld']:.5f} | "
            f"Vis tw={s24['vision_ui']['token_weighted_kld']:.5f} | "
            f"Code tw={s24['heldout_code']['token_weighted_kld']:.5f}"
        )
        eval_results["la_quant_2.4bpw_base"] = eval_24_base
        paired_base["la_2.4_base_vs_ora_2.4"] = paired_kld_comparison(
            eval_24_base, ref_evals["ora_2.4bpw"]
        )
        paired_base["la_2.4_base_vs_ora_2.4_vision"] = paired_kld_comparison(
            eval_24_base, ref_evals["ora_2.4bpw"], domain="vision_ui"
        )

    g2_path = v3_dir / "phase25_ood_kld_report.json"
    g2_path.write_text(
        json.dumps(
            {
                "allocation_method": "outlier_aware_loop_jacobian_v3_rich_imatrix_q2_0",
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "quantize_runs": q_runs,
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
        log(
            f"Uploading {g2_path.name} -> {args.staging_repo}/{args.v3_prefix}/phase25_ood_kld_report.json..."
        )
        api.upload_file(
            path_or_fileobj=str(g2_path),
            path_in_repo=f"{args.v3_prefix}/phase25_ood_kld_report.json",
            repo_id=args.staging_repo,
            commit_message="feat(v200): upload v3 rich-imatrix outlier-aware verified Gate 2 KLD report",
        )
    log(f"=== STEP C v3 BUILD & GATE 2 COMPLETE in {(time.monotonic() - t_start) / 60:.1f} min ===")
    log(json.dumps(paired_base, indent=2))


if __name__ == "__main__":
    main()
