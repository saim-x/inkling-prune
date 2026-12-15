"""End-to-End Empirical Single-Tensor KL Step C (v4) + Full Phase 3 on Colab A100 / G4.

Replaces proxy allocation heuristics with exact empirical per-layer single-tensor ΔKL profiling
on a 100% GPU-resident lossless teacher (`18.76 GiB` VRAM, verified `< 0.001` KLD vs HF):
1. Measures exact single-tensor `ΔKL_text` & `ΔKL_vision` for all 24 `ffn_down_exps` layers
   under our exact rich-imatrix signed-4L `Q2_0` vs lossless `NVFP4`/`IQ4_NL`, and for all
   24 `ffn_gate_up_exps` layers anchored on signed-4L `Q2_0` + empirically calibrated multi-layer
   format multipliers `alpha(IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S)` on real `llama-quantize` tensors.
2. Solves exact MCKP for `LA-Quant-2.6bpw` (`<= 8.445 GB`) and `LA-Quant-2.4bpw` (`<= 7.745 GB`)
   + loop-agnostic ablation, quantizes both with our 618-chunk balanced decontaminated
   `imatrix_rich_v200.gguf` + GPU signed-4L `Q2_0`, runs full 92-item Gate 2 paired KLD eval,
   and checkpoints everything to private HF `phase25_v4/`.
3. Caches a `300K`-token 13-gram-decontaminated multimodal teacher train cache (`~2.5 min` on
   the already-loaded GPU-resident teacher) and runs full L2-anchored Phase 3 differentiable
   block-scale KL tuning (`--scale-anchor-wd 1e-2`) on BOTH `LA-Quant-2.6bpw` and `LA-Quant-2.4bpw`,
   with disk-verified 92-item OOD/Vision/Code KLD, `llama-cli` sanity, and private HF upload.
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
    _load_gpu_resident_l4_teacher,
    run_phase3_for_target,
)
from scripts.colab_wave2_a100 import UPSTREAM_REPO, UPSTREAM_SHA
from scripts.colab_wave2_gguf_l4 import setup_llama_toolchain
from transformers import AutoProcessor

from inkling_prune.quant.allocator import QuantOption, TensorSensitivity, solve_mckp
from inkling_prune.quant.gguf_blocks import (
    _read_unscaled_tensor_fp32,
    index_gguf_file,
    quantize_q2_0_signed_4level,
    read_tensor_blocks,
)
from inkling_prune.quant.inkling2_adapter import (
    attach_gguf_scales_to_hf_inkling2,
    get_hf_llm_layers,
)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-A100-v4] {msg}", flush=True)


@torch.no_grad()
def _eval_subset_kld(
    model: torch.nn.Module,
    subset_cache: list[dict[str, Any]],
) -> tuple[float, float]:
    """Fast token-weighted (OOD, Vision) KLD on the 12-item diagnostic subset."""
    import torch.nn.functional as nnf

    ood_num, ood_den = 0.0, 0
    vis_num, vis_den = 0.0, 0
    for rec in subset_cache:
        dev_in = {
            k: v.to("cuda:0") for k, v in rec["inputs"].items() if isinstance(v, torch.Tensor)
        }
        logits = model(**dev_in, use_cache=False).logits[0].float()
        start = int(rec["score_start"])
        s_lp = nnf.log_softmax(logits[start:], dim=-1)
        t_idx = rec["topk_indices"].to(s_lp.device, dtype=torch.long)
        t_lp = rec["topk_logprobs"].to(s_lp.device, dtype=torch.float32)
        s_topk = torch.gather(s_lp, dim=-1, index=t_idx)
        t_p = nnf.softmax(t_lp, dim=-1)
        t_ren = nnf.log_softmax(t_lp, dim=-1)
        kl_sum = float((t_p * (t_ren - s_topk)).sum().item())
        n_tok = int(t_idx.shape[0])
        if rec["domain"] == "vision_ui":
            vis_num += kl_sum
            vis_den += n_tok
        else:
            ood_num += kl_sum
            ood_den += n_tok
    return ood_num / max(1, ood_den), vis_num / max(1, vis_den)


@torch.no_grad()
def profile_empirical_single_tensor_kl(
    *,
    teacher: torch.nn.Module,
    base_auto_gguf: Path,
    rich_imatrix: Path,
    unsloth_gguf: Path,
    eval_cache: list[dict[str, Any]],
    sens_items: list[TensorSensitivity],
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    """Measure exact empirical single-tensor `ΔKL` for all 48 expert tensors on GPU-resident teacher."""
    t0 = time.monotonic()
    ood_all = [x for x in eval_cache if x["domain"] == "ood_perfectblend"]
    vis_all = [x for x in eval_cache if x["domain"] == "vision_ui"]
    # Uniformly strided 9 OOD + 3 Vision = 12 items (~1.5s/pass on A100)
    ood_sub = [ood_all[i] for i in range(0, len(ood_all), max(1, len(ood_all) // 9))][:9]
    vis_sub = [vis_all[i] for i in range(0, len(vis_all), max(1, len(vis_all) // 3))][:3]
    subset = ood_sub + vis_sub

    kl0_t, kl0_v = _eval_subset_kld(teacher, subset)
    log(
        f"Empirical KL baseline ({len(ood_sub)} OOD + {len(vis_sub)} Vis): kl0_text={kl0_t:.6f}, kl0_vis={kl0_v:.6f}"
    )

    idx_b = index_gguf_file(base_auto_gguf)
    idx_im = index_gguf_file(rich_imatrix)
    idx_un = index_gguf_file(unsloth_gguf)
    layers = get_hf_llm_layers(teacher)

    dkl_dn_t: dict[int, float] = {}
    dkl_dn_v: dict[int, float] = {}
    dkl_gu_q2_t: dict[int, float] = {}
    dkl_gu_q2_v: dict[int, float] = {}

    for l_idx, layer in enumerate(layers):
        exp = layer.mlp.experts
        # 1. Exact single-layer ΔKL for ffn_down_exps under rich-imatrix signed-4L Q2_0
        dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
        w_dn = _read_unscaled_tensor_fp32(idx_b, dn_name, device="cuda:0")
        s2_dn = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.in_sum2", device="cuda:0")
        cnt_dn = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.counts", device="cuda:0").clamp_min(
            1.0
        )
        h_dn = s2_dn / cnt_dn
        imp_dn = (h_dn + 0.05 * h_dn.mean(dim=-1, keepdim=True)).unsqueeze(1)
        q2_dn_np = quantize_q2_0_signed_4level(w_dn, importance=imp_dn, n_iters=4)
        q2_dn_gpu = torch.from_numpy(q2_dn_np).reshape(w_dn.shape[0], -1, 18).cuda()
        del w_dn, s2_dn, cnt_dn, h_dn, imp_dn, q2_dn_np

        orig_dn_b, orig_dn_tid = exp.dn_blocks, exp.dn_type_id
        exp.dn_blocks = q2_dn_gpu
        exp.dn_type_id = 42
        kt, kv = _eval_subset_kld(teacher, subset)
        exp.dn_blocks, exp.dn_type_id = orig_dn_b, orig_dn_tid
        del q2_dn_gpu
        dkl_dn_t[l_idx] = max(1e-6, kt - kl0_t)
        dkl_dn_v[l_idx] = max(1e-6, kv - kl0_v)

        # 2. Exact single-layer ΔKL for ffn_gate_up_exps anchored on rich-imatrix signed-4L Q2_0
        gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        w_gu = _read_unscaled_tensor_fp32(idx_b, gu_name, device="cuda:0")
        s2_gu = _read_unscaled_tensor_fp32(idx_im, f"{gu_name}.in_sum2", device="cuda:0")
        cnt_gu = _read_unscaled_tensor_fp32(idx_im, f"{gu_name}.counts", device="cuda:0").clamp_min(
            1.0
        )
        h_gu = s2_gu / cnt_gu
        imp_gu = (h_gu + 0.05 * h_gu.mean(dim=-1, keepdim=True)).unsqueeze(1)
        q2_gu_np = quantize_q2_0_signed_4level(w_gu, importance=imp_gu, n_iters=4)
        q2_gu_gpu = torch.from_numpy(q2_gu_np).reshape(w_gu.shape[0], -1, 18).cuda()
        del w_gu, s2_gu, cnt_gu, h_gu, imp_gu, q2_gu_np

        orig_gu_b, orig_gu_tid = exp.gu_blocks, exp.gu_type_id
        exp.gu_blocks = q2_gu_gpu
        exp.gu_type_id = 42
        kt_g, kv_g = _eval_subset_kld(teacher, subset)
        exp.gu_blocks, exp.gu_type_id = orig_gu_b, orig_gu_tid
        del q2_gu_gpu
        dkl_gu_q2_t[l_idx] = max(1e-6, kt_g - kl0_t)
        dkl_gu_q2_v[l_idx] = max(1e-6, kv_g - kl0_v)

        torch.cuda.empty_cache()
        log(
            f"  [EmpKL L{l_idx:02d}] down_Q2_0: dOOD={dkl_dn_t[l_idx]:.5f} dVis={dkl_dn_v[l_idx]:.5f} | "
            f"gate_up_Q2_0: dOOD={dkl_gu_q2_t[l_idx]:.5f} dVis={dkl_gu_q2_v[l_idx]:.5f}"
        )

    # 3. Empirical format multipliers alpha(qtype) = median(ΔKL(L, qtype) / ΔKL(L, Q2_0)) on real UD-IQ2_XXS tensors
    calib_by_type: dict[str, list[int]] = {
        "IQ1_S": [],
        "IQ2_XXS": [],
        "IQ2_XS": [],
        "IQ2_S": [],
    }
    for l_idx in range(24):
        gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        tname = idx_un.tensors[gu_name].type_name
        if tname in calib_by_type and len(calib_by_type[tname]) < 3:
            # Prefer mid-to-high-signal layers for stable ratios
            if tname == "IQ1_S" and l_idx < 2:
                continue
            calib_by_type[tname].append(l_idx)

    alpha_t_samples: dict[str, list[float]] = {k: [] for k in calib_by_type}
    alpha_v_samples: dict[str, list[float]] = {k: [] for k in calib_by_type}
    for qtype, layer_ids in calib_by_type.items():
        for l_idx in layer_ids:
            exp = layers[l_idx].mlp.experts
            gu_name = f"blk.{l_idx}.ffn_gate_up_exps.weight"
            gu_sc_name = f"blk.{l_idx}.ffn_gate_up_exps.scale"
            u_info = idx_un.tensors[gu_name]
            u_shape = tuple(reversed(u_info.dims))
            ref_b, _ = read_tensor_blocks(idx_un, gu_name)
            ref_gpu = torch.from_numpy(ref_b.copy()).reshape(u_shape[0], -1, ref_b.shape[-1]).cuda()
            ref_outer = (
                _read_unscaled_tensor_fp32(idx_un, gu_sc_name, device="cuda:0")
                if gu_sc_name in idx_un.tensors
                else None
            )
            orig_b, orig_tid, orig_out = exp.gu_blocks, exp.gu_type_id, exp.gu_outer
            exp.gu_blocks = ref_gpu
            exp.gu_type_id = u_info.type_id
            exp.gu_outer = ref_outer
            kt, kv = _eval_subset_kld(teacher, subset)
            exp.gu_blocks, exp.gu_type_id, exp.gu_outer = orig_b, orig_tid, orig_out
            del ref_gpu, ref_outer
            torch.cuda.empty_cache()

            rt = max(1e-6, kt - kl0_t) / max(dkl_gu_q2_t[l_idx], 1e-6)
            rv = max(1e-6, kv - kl0_v) / max(dkl_gu_q2_v[l_idx], 1e-6)
            alpha_t_samples[qtype].append(rt)
            alpha_v_samples[qtype].append(rv)
            log(
                f"  [Calib {qtype:7s} @ L{l_idx:02d}] dOOD={kt - kl0_t:.5f} (ratio={rt:.3f}) | dVis={kv - kl0_v:.5f} (ratio={rv:.3f})"
            )

    def _build_monotonic_alphas(samples: dict[str, list[float]]) -> dict[str, float]:
        # Default fallback ratios if any bucket is empty
        a_1s = float(np.median(samples["IQ1_S"])) if samples["IQ1_S"] else 3.2
        a_2xxs = float(np.median(samples["IQ2_XXS"])) if samples["IQ2_XXS"] else 1.45
        a_2xs = float(np.median(samples["IQ2_XS"])) if samples["IQ2_XS"] else 0.90
        a_2s = float(np.median(samples["IQ2_S"])) if samples["IQ2_S"] else 0.65
        # Enforce strict monotonicity IQ1_S > IQ2_XXS > IQ2_XS > IQ2_S > 0
        a_2s = max(0.05, a_2s)
        a_2xs = max(a_2s * 1.15, a_2xs)
        a_2xxs = max(a_2xs * 1.15, a_2xxs)
        a_1s = max(a_2xxs * 1.35, a_1s)
        # IQ1_M sits at 49% MSE interpolation between IQ2_XXS (0.200) and IQ1_S (0.443) -> 0.319
        a_1m = a_2xxs + 0.49 * (a_1s - a_2xxs)
        return {
            "IQ1_S": round(a_1s, 4),
            "IQ1_M": round(a_1m, 4),
            "IQ2_XXS": round(a_2xxs, 4),
            "IQ2_XS": round(a_2xs, 4),
            "IQ2_S": round(a_2s, 4),
        }

    alpha_t = _build_monotonic_alphas(alpha_t_samples)
    alpha_v = _build_monotonic_alphas(alpha_v_samples)
    log(f"Empirical format multipliers alpha_text  = {alpha_t}")
    log(f"Empirical format multipliers alpha_vision= {alpha_v}")

    # Normalize raw Vision ΔKL scale to OOD ΔKL scale so vision_alpha=0.25 gives Vision 20% weight
    sum_t = sum(dkl_dn_t.values()) + sum(dkl_gu_q2_t.values())
    sum_v = sum(dkl_dn_v.values()) + sum(dkl_gu_q2_v.values())
    vis_scale = sum_t / max(sum_v, 1e-12)
    log(
        f"Vision/OOD ΔKL normalization factor = {vis_scale:.4f} (raw sum_t={sum_t:.5f}, sum_v={sum_v:.5f})"
    )

    # Build exact empirical TensorSensitivity items:
    # Store per-pass ΔKL in options and loop_multiplier = pass_count so:
    # - loop_aware=True uses (ΔKL / pass_count) * pass_count = EXACT empirical ΔKL (zero double-counting!)
    # - loop_aware=False gives the exact single-pass loop-agnostic ablation
    emp_items: list[TensorSensitivity] = []
    for it in sens_items:
        l_idx = it.layer_idx
        n_passes = 3.0 if 6 <= l_idx <= 17 else 1.0
        new_opts: list[QuantOption] = []
        if it.category == "ffn_down_exps":
            for o in it.options:
                if o.type_name == "Q2_0":
                    te = dkl_dn_t[l_idx] / n_passes
                    ve = (dkl_dn_v[l_idx] * vis_scale) / n_passes
                elif o.type_name == "NVFP4":
                    te, ve = 0.0, 0.0
                else:
                    # IQ4_NL on Coda L20..23 (~4.5% of Q2_0 error)
                    te = (0.045 * dkl_dn_t[l_idx]) / n_passes
                    ve = (0.045 * dkl_dn_v[l_idx] * vis_scale) / n_passes
                new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
        else:
            for o in it.options:
                at = alpha_t[o.type_name]
                av = alpha_v[o.type_name]
                te = (dkl_gu_q2_t[l_idx] * at) / n_passes
                ve = (dkl_gu_q2_v[l_idx] * av * vis_scale) / n_passes
                new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
        emp_items.append(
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

    profile_report = {
        "method": "empirical_single_tensor_kl_v4",
        "elapsed_s": round(time.monotonic() - t0, 1),
        "n_ood_items": len(ood_sub),
        "n_vis_items": len(vis_sub),
        "kl0_text": round(kl0_t, 6),
        "kl0_vis": round(kl0_v, 6),
        "vis_norm_scale": round(vis_scale, 5),
        "alpha_text": alpha_t,
        "alpha_vision": alpha_v,
        "dkl_dn_text": {str(k): round(v, 6) for k, v in dkl_dn_t.items()},
        "dkl_dn_vis": {str(k): round(v, 6) for k, v in dkl_dn_v.items()},
        "dkl_gu_q2_text": {str(k): round(v, 6) for k, v in dkl_gu_q2_t.items()},
        "dkl_gu_q2_vis": {str(k): round(v, 6) for k, v in dkl_gu_q2_v.items()},
    }
    log(f"Completed exact empirical single-tensor KL profiling in {time.monotonic() - t0:.1f}s")
    return emp_items, profile_report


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
        description="v2.0.0 Step C v4 Empirical KL + Full Phase 3 (2.6bpw & 2.4bpw) on A100"
    )
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--v4-prefix", default="phase25_v4")
    parser.add_argument("--tokens", type=int, default=300_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--scale-anchor-wd", type=float, default=1e-2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--smoke-steps", type=int, default=10)
    parser.add_argument("--vision-alpha", type=float, default=0.10)
    parser.add_argument("--emp-kl-json", type=str, default="")
    parser.add_argument("--non-moe-rules-file", type=str, default="")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    UPSTREAM_DIR.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()
    assert torch.cuda.is_available(), "CUDA NOT AVAILABLE!"
    props = torch.cuda.get_device_properties(0)
    log(
        f"Running v4 Empirical KL + Full Phase 3 on {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)"
    )

    llama_bin_dir, convert_py = setup_llama_toolchain(WORK_ROOT / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = (
        f"{llama_bin_dir}:/usr/lib64-nvidia:/usr/local/cuda/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}"
    )

    p2_dir = WORK_ROOT / "p2_cache"
    v4_dir = WORK_ROOT / "phase25_v4"
    ref_dir = WORK_ROOT / "ref_ggufs"
    for d in (p2_dir, v4_dir, ref_dir):
        d.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    # 1. Pull all pre-staged caches (including fast non_expert_state.pt!)
    eval_cache_path = WORK_ROOT / "teacher_eval_cache_v25.pt"
    prof_cache_path = WORK_ROOT / "sensitivity_profile_v25.pt"
    rich_imatrix = WORK_ROOT / "imatrix_rich_v200.gguf"
    prev_p25_json = WORK_ROOT / "phase25_ood_kld_report_prev.json"
    ood_json = WORK_ROOT / "ood_eval_prompts_and_replies.json"
    non_exp_path = WORK_ROOT / "non_expert_state.pt"

    for hf_rel, dst in (
        ("phase25_staging/teacher_eval_cache_v25.pt", eval_cache_path),
        ("phase25_staging/sensitivity_profile_v25.pt", prof_cache_path),
        ("phase25_staging/imatrix_rich_v200.gguf", rich_imatrix),
        ("phase25_staging/phase25_ood_kld_report.json", prev_p25_json),
        ("phase2_staging/ood_eval_prompts_and_replies.json", ood_json),
        ("phase25_v3/non_expert_state.pt", non_exp_path),
    ):
        if not dst.exists() or dst.stat().st_size == 0:
            log(f"Downloading {hf_rel}...")
            dl = hf_hub_download(repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir))
            if Path(dl).resolve() != dst.resolve():
                shutil.copy2(dl, dst)
        log(f"  Ready: {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")

    # Download Unsloth UD-IQ2_XXS (~20s on Colab) for exact alpha(qtype) calibration + non-MoE rules
    u_repo, u_fname = REF_GGUF_SPECS["unsloth_ud_iq2_xxs"]
    unsloth_gguf = Path(hf_hub_download(repo_id=u_repo, filename=u_fname, local_dir=str(ref_dir)))

    # Download upstream Inkling-2-Mini & convert to base_auto.gguf
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(UPSTREAM_DIR), max_workers=8
    )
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

    eval_cache = torch.load(eval_cache_path, map_location="cpu", weights_only=False)
    sens_items, prof_diag = torch.load(prof_cache_path, map_location="cpu", weights_only=False)
    prev_p25 = json.loads(prev_p25_json.read_text(encoding="utf-8"))
    ref_evals = {
        k: prev_p25["per_model_results"][k]
        for k in ("unsloth_ud_iq2_xxs", "ora_2.6bpw", "ora_2.4bpw")
    }
    ood_replies = json.loads(ood_json.read_text(encoding="utf-8"))
    dec = build_v200_decontaminator([x["prompt"] for x in ood_replies])
    processor = AutoProcessor.from_pretrained(str(UPSTREAM_DIR), trust_remote_code=True)

    # 2. Reuse pre-staged train cache (v4 or phase25_staging) & empirical KL profile if provided
    train_cache_path = WORK_ROOT / f"teacher_train_cache_{args.tokens}_k64.pt"
    if not train_cache_path.exists():
        for hf_rel in (
            f"{args.v4_prefix}/{train_cache_path.name}",
            f"phase25_staging/{train_cache_path.name}",
        ):
            try:
                dl_tc = hf_hub_download(
                    repo_id=args.staging_repo,
                    filename=hf_rel,
                    local_dir=str(p2_dir),
                )
                shutil.copy2(dl_tc, train_cache_path)
                log(f"Reused staged {hf_rel} ({train_cache_path.stat().st_size / 1e6:.1f} MB)")
                break
            except Exception:
                pass

    if args.emp_kl_json and Path(args.emp_kl_json).exists():
        emp_report = json.loads(Path(args.emp_kl_json).read_text(encoding="utf-8"))
        dkl_dn_t = {int(k): float(v) for k, v in emp_report["dkl_dn_text"].items()}
        dkl_dn_v = {int(k): float(v) for k, v in emp_report["dkl_dn_vis"].items()}
        dkl_gu_q2_t = {int(k): float(v) for k, v in emp_report["dkl_gu_q2_text"].items()}
        dkl_gu_q2_v = {int(k): float(v) for k, v in emp_report["dkl_gu_q2_vis"].items()}
        alpha_t = {str(k): float(v) for k, v in emp_report["alpha_text"].items()}
        alpha_v = {str(k): float(v) for k, v in emp_report["alpha_vision"].items()}
        sum_t = sum(dkl_dn_t.values()) + sum(dkl_gu_q2_t.values())
        sum_v = sum(dkl_dn_v.values()) + sum(dkl_gu_q2_v.values())
        vis_scale = sum_t / max(sum_v, 1e-12)
        emp_report["vis_norm_scale"] = round(vis_scale, 5)
        emp_items = []
        for it in sens_items:
            l_idx = it.layer_idx
            n_passes = 3.0 if 6 <= l_idx <= 17 else 1.0
            new_opts: list[QuantOption] = []
            if it.category == "ffn_down_exps":
                for o in it.options:
                    if o.type_name == "Q2_0":
                        te, ve = (
                            dkl_dn_t[l_idx] / n_passes,
                            (dkl_dn_v[l_idx] * vis_scale) / n_passes,
                        )
                    elif o.type_name == "NVFP4":
                        te, ve = 0.0, 0.0
                    else:
                        te = (0.045 * dkl_dn_t[l_idx]) / n_passes
                        ve = (0.045 * dkl_dn_v[l_idx] * vis_scale) / n_passes
                    new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
            else:
                for o in it.options:
                    te = (dkl_gu_q2_t[l_idx] * alpha_t[o.type_name]) / n_passes
                    ve = (dkl_gu_q2_v[l_idx] * alpha_v[o.type_name] * vis_scale) / n_passes
                    new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
            emp_items.append(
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
        log(f"Loaded pre-measured 24-layer A100 empirical KL profile from {args.emp_kl_json}")
        if not train_cache_path.exists():
            teacher = _load_gpu_resident_l4_teacher(base_auto_gguf, eval_cache)
            t_tc = time.monotonic()
            train_items = build_tuning_corpus(
                processor,
                dec,
                WORK_ROOT / "tune_images",
                target_tokens=args.tokens,
                seq_len=512,
                vision_ratio=0.06,
            )
            train_cache = cache_training_teacher_logprobs(
                teacher, train_items, top_k=64, batch_size=4
            )
            torch.save(train_cache, train_cache_path)
            log(
                f"Cached {len(train_cache)} seqs ({train_cache_path.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t_tc:.1f}s"
            )
            del teacher
            gc.collect()
            torch.cuda.empty_cache()
        else:
            train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)
    else:
        teacher = _load_gpu_resident_l4_teacher(base_auto_gguf, eval_cache)
        emp_items, emp_report = profile_empirical_single_tensor_kl(
            teacher=teacher,
            base_auto_gguf=base_auto_gguf,
            rich_imatrix=rich_imatrix,
            unsloth_gguf=unsloth_gguf,
            eval_cache=eval_cache,
            sens_items=sens_items,
        )
        if not train_cache_path.exists():
            t_tc = time.monotonic()
            log(
                f"Caching {args.tokens:,} 13-gram-decontaminated multimodal training tokens on GPU-resident lossless teacher..."
            )
            train_items = build_tuning_corpus(
                processor,
                dec,
                WORK_ROOT / "tune_images",
                target_tokens=args.tokens,
                seq_len=512,
                vision_ratio=0.06,
            )
            train_cache = cache_training_teacher_logprobs(
                teacher, train_items, top_k=64, batch_size=4
            )
            torch.save(train_cache, train_cache_path)
            log(
                f"Cached {len(train_cache)} seqs ({train_cache_path.stat().st_size / 1e6:.1f} MB) in {time.monotonic() - t_tc:.1f}s"
            )
            if not args.skip_upload:
                api.upload_file(
                    path_or_fileobj=str(train_cache_path),
                    path_in_repo=f"{args.v4_prefix}/{train_cache_path.name}",
                    repo_id=args.staging_repo,
                    commit_message=f"chore(v200): checkpoint A100 Phase 3 teacher train cache ({args.tokens} tokens)",
                )
        else:
            train_cache = torch.load(train_cache_path, map_location="cpu", weights_only=False)
        del teacher
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Solve exact MCKP from empirical ΔKL measurements
    total_params = 26_070_000_000
    alloc_26 = solve_mckp(
        emp_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=args.vision_alpha,
    )
    alloc_24 = solve_mckp(
        emp_items,
        BUDGET_2_4BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=args.vision_alpha,
    )
    alloc_agn = solve_mckp(
        emp_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=FIXED_NON_EXPERT_OVERHEAD_BYTES,
        total_params=total_params,
        loop_aware=False,
        vision_aware=True,
        vision_alpha=args.vision_alpha,
    )
    nv26 = [
        l_idx
        for l_idx in range(24)
        if alloc_26.assignments[f"blk.{l_idx}.ffn_down_exps.weight"] != "Q2_0"
    ]
    nv24 = [
        l_idx
        for l_idx in range(24)
        if alloc_24.assignments[f"blk.{l_idx}.ffn_down_exps.weight"] != "Q2_0"
    ]
    log(
        f"=== v4 Empirical-KL MCKP Layer Map | 2.6bpw high-prec dn ({len(nv26)}): {nv26} | 2.4bpw ({len(nv24)}): {nv24} ==="
    )
    for l_idx in range(24):
        gu_k = f"blk.{l_idx}.ffn_gate_up_exps.weight"
        dn_k = f"blk.{l_idx}.ffn_down_exps.weight"
        log(
            f"  blk.{l_idx:02d} | 2.6bpw: {alloc_26.assignments[gu_k]:7s} / {alloc_26.assignments[dn_k]:6s} | "
            f"2.4bpw: {alloc_24.assignments[gu_k]:7s} / {alloc_24.assignments[dn_k]:6s} | "
            f"dn_dKL={emp_report['dkl_dn_text'][str(l_idx)]:.5f} gu_dKL={emp_report['dkl_gu_q2_text'][str(l_idx)]:.5f}"
        )

    (v4_dir / "empirical_kl_profile.json").write_text(
        json.dumps(emp_report, indent=2) + "\n", encoding="utf-8"
    )
    (v4_dir / "phase25_allocations.json").write_text(
        json.dumps(
            {
                "method": "empirical_single_tensor_kl_v4_rich_imatrix_q2_0",
                "profiling_diagnostics": prof_diag,
                "empirical_kl_profile": emp_report,
                "la_quant_2.6bpw": alloc_26.__dict__,
                "la_quant_2.4bpw": alloc_24.__dict__,
                "ablation_loop_agnostic_2.6bpw": alloc_agn.__dict__,
                "loop_aware_vs_agnostic_diffs": {
                    k: {
                        "loop_aware": alloc_26.assignments[k],
                        "loop_agnostic": alloc_agn.assignments[k],
                    }
                    for k in sorted(alloc_26.assignments)
                    if alloc_26.assignments[k] != alloc_agn.assignments[k]
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 4. Quantize BOTH v4 base GGUFs + GPU signed-4L Q2_0 upgrade + sanity
    if args.non_moe_rules_file and Path(args.non_moe_rules_file).exists():
        non_moe_rules = [
            ln.strip()
            for ln in Path(args.non_moe_rules_file).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
    else:
        non_moe_rules = build_non_moe_tensor_rules_from_reference(unsloth_gguf)

    la_26_base = v4_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    la_24_base = v4_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"

    q_meta_26 = quantize_allocation_to_gguf(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=rich_imatrix,
        alloc=alloc_26,
        non_moe_rules=non_moe_rules,
        out_gguf=la_26_base,
        rules_file=WORK_ROOT / "tensor_types_v4_2.6bpw.txt",
    )
    assert q_meta_26["sanity_passed"], "v4 LA-Quant-2.6bpw-base failed sanity!"

    q_meta_24 = quantize_allocation_to_gguf(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=rich_imatrix,
        alloc=alloc_24,
        non_moe_rules=non_moe_rules,
        out_gguf=la_24_base,
        rules_file=WORK_ROOT / "tensor_types_v4_2.4bpw.txt",
    )
    assert q_meta_24["sanity_passed"], "v4 LA-Quant-2.4bpw-base failed sanity!"

    # Free base_auto_gguf + unsloth_gguf disk space
    if base_auto_gguf.exists():
        base_auto_gguf.unlink()
    if unsloth_gguf.exists():
        unsloth_gguf.unlink()

    # 5. Full 92-item Gate 2 paired KLD evaluation on BOTH v4 base GGUFs
    eval_26_base = _eval_gguf_on_cache(la_26_base, eval_cache, label="la_quant_2.6bpw_base_v4")
    eval_24_base = _eval_gguf_on_cache(la_24_base, eval_cache, label="la_quant_2.4bpw_base_v4")
    s26 = eval_26_base["summary"]
    s24 = eval_24_base["summary"]
    log(
        f"[StepC Gate2 v4] LA-Quant-2.6bpw-base ({la_26_base.stat().st_size / 1e9:.3f} GB) | "
        f"OOD tw={s26['ood_perfectblend']['token_weighted_kld']:.5f} "
        f"med={s26['ood_perfectblend']['median_kld']:.5f} | "
        f"Vis tw={s26['vision_ui']['token_weighted_kld']:.5f} | "
        f"Code tw={s26['heldout_code']['token_weighted_kld']:.5f}"
    )
    log(
        f"[StepC Gate2 v4] LA-Quant-2.4bpw-base ({la_24_base.stat().st_size / 1e9:.3f} GB) | "
        f"OOD tw={s24['ood_perfectblend']['token_weighted_kld']:.5f} "
        f"med={s24['ood_perfectblend']['median_kld']:.5f} | "
        f"Vis tw={s24['vision_ui']['token_weighted_kld']:.5f} | "
        f"Code tw={s24['heldout_code']['token_weighted_kld']:.5f}"
    )

    eval_results: dict[str, Any] = {
        **ref_evals,
        "la_quant_2.6bpw_base": eval_26_base,
        "la_quant_2.4bpw_base": eval_24_base,
    }
    paired_base = {
        "la_2.6_base_vs_unsloth_iq2_xxs": paired_kld_comparison(
            eval_26_base, ref_evals["unsloth_ud_iq2_xxs"]
        ),
        "la_2.6_base_vs_ora_2.6": paired_kld_comparison(eval_26_base, ref_evals["ora_2.6bpw"]),
        "la_2.6_base_vs_ora_2.6_vision": paired_kld_comparison(
            eval_26_base, ref_evals["ora_2.6bpw"], domain="vision_ui"
        ),
        "la_2.4_base_vs_ora_2.4": paired_kld_comparison(eval_24_base, ref_evals["ora_2.4bpw"]),
        "la_2.4_base_vs_ora_2.4_vision": paired_kld_comparison(
            eval_24_base, ref_evals["ora_2.4bpw"], domain="vision_ui"
        ),
    }
    (v4_dir / "phase25_ood_kld_report.json").write_text(
        json.dumps(
            {
                "allocation_method": "empirical_single_tensor_kl_v4_rich_imatrix_q2_0",
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "quantize_runs": {
                    "la_quant_2.6bpw_base": q_meta_26,
                    "la_quant_2.4bpw_base": q_meta_24,
                },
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
        log(f"Checkpointing {v4_dir} -> {args.staging_repo}/{args.v4_prefix}...")
        api.upload_folder(
            folder_path=str(v4_dir),
            repo_id=args.staging_repo,
            path_in_repo=args.v4_prefix,
            commit_message="feat(v200): upload v4 empirical-KL base GGUFs (2.6 & 2.4bpw) and verified Gate 2 KLD report",
        )

    # 6. Full un-rushed Phase 3 Differentiable Block-Scale KL Tuning on BOTH 2.6bpw and 2.4bpw!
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
        eval_every=args.eval_every,
        smoke_steps=args.smoke_steps,
        patience=3,
        skip_upload=args.skip_upload,
    )

    rep_24 = run_phase3_for_target(
        target="2.4bpw",
        base_gguf=la_24_base,
        eval_cache=eval_cache,
        train_cache=train_cache,
        llama_bin_dir=llama_bin_dir,
        staging_repo=args.staging_repo,
        init_eval_cached=eval_24_base,
        epochs=args.epochs,
        lr=args.lr,
        scale_anchor_wd=args.scale_anchor_wd,
        grad_accum=args.grad_accum,
        micro_batch_size=args.micro_batch_size,
        eval_every=args.eval_every,
        smoke_steps=args.smoke_steps,
        patience=3,
        skip_upload=args.skip_upload,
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
        "la_2.4_tuned_vs_ora_2.4": paired_kld_comparison(
            {"summary": rep_24["disk_verified_eval"], "per_item": rep_24["disk_verified_per_item"]},
            ref_evals["ora_2.4bpw"],
        ),
        "la_2.4_tuned_vs_ora_2.4_vision": paired_kld_comparison(
            {"summary": rep_24["disk_verified_eval"], "per_item": rep_24["disk_verified_per_item"]},
            ref_evals["ora_2.4bpw"],
            domain="vision_ui",
        ),
    }

    summary_path = WORK_ROOT / "phase3_final_paired_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t_start, 1),
                "allocation_method": "empirical_single_tensor_kl_v4_rich_imatrix_q2_0",
                "train_tokens": args.tokens,
                "scale_anchor_wd": args.scale_anchor_wd,
                "gate2_v4_summary": {k: v["summary"] for k, v in eval_results.items()},
                "la_2.6_tuned_summary": rep_26["disk_verified_eval"],
                "la_2.4_tuned_summary": rep_24["disk_verified_eval"],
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
            commit_message="feat(v200): upload v4 empirical-KL + Phase 3 final paired KLD summary (2.6 & 2.4bpw)",
        )
    log(
        f"=== V4 EMPIRICAL-KL STEP C + FULL PHASE 3 COMPLETE in {(time.monotonic() - t_start) / 60:.1f} min ==="
    )
    log(json.dumps(final_paired, indent=2))


if __name__ == "__main__":
    main()
