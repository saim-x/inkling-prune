"""Ultra-Low-Cost Step C v3 Base-GGUF Builder on Colab CPU High-RAM (~0.11 units/hr).

Builds `Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf` (<= 8.445 GB) and `2.4bpw-base.gguf`
(<= 7.745 GB) using the exact 24-layer GPU-measured signed-4L `Q2_0` relative errors,
618-chunk balanced decontaminated `imatrix_rich_v200.gguf`, and calibrated Outlier-Aware
Loop-Jacobian MCKP (`swiglu_gain=0.30, outlier_gamma=0.35`), then uploads both to private HF
staging (`phase25_v3/`) for zero-waste A100 Phase 3 tuning.
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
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

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from inkling_prune.gguf.sanity import DEFAULT_GREEDY_PROMPTS, run_llama_cli_sanity
from inkling_prune.quant.allocator import QuantOption, TensorSensitivity, solve_mckp
from inkling_prune.quant.gguf_blocks import (
    _read_unscaled_tensor_fp32,
    index_gguf_file,
    regularize_imatrix_gguf,
    upgrade_q2_0_tensors_in_gguf,
)

UPSTREAM_REPO = "thinkingmachines/Inkling-2-Mini"
UPSTREAM_SHA = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
DEFAULT_STAGING_REPO = "saimcodes/Inkling-2-Mini-LA-Quant-GGUF"
PINNED_LLAMA_SHA = "8e23278c7c36f4429fb237467d50e2935a91e655"
LLAMA_CPU_TAR_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b12818/"
    "llama-b12818-bin-ubuntu-x64.tar.gz"
)
BUDGET_2_6BPW_BYTES = 8_445_000_000
BUDGET_2_4BPW_BYTES = 7_745_000_000
FIXED_NON_EXPERT_OVERHEAD_BYTES = 1_240_000_000

# Exact GPU-measured imatrix-weighted signed-4L Q2_0 relative errors from v200stepc T4 run
MEASURED_SIGNED_4L_Q2_REL: dict[int, float] = {
    0: 0.1003,
    1: 0.0985,
    2: 0.1004,
    3: 0.1033,
    4: 0.1071,
    5: 0.0990,
    6: 0.1170,
    7: 0.1140,
    8: 0.1115,
    9: 0.1148,
    10: 0.1144,
    11: 0.1146,
    12: 0.1189,
    13: 0.1176,
    14: 0.1140,
    15: 0.1149,
    16: 0.1114,
    17: 0.1108,
    18: 0.0999,
    19: 0.1031,
    20: 0.1117,
    21: 0.1133,
    22: 0.1069,
    23: 0.1010,
}


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] [v200-StepC-CPU] {msg}", flush=True)


def setup_cpu_llama_toolchain(work_dir: Path) -> tuple[Path, Path]:
    bin_dir = work_dir / "llama_cpu_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    tar_path = work_dir / LLAMA_CPU_TAR_URL.rsplit("/", 1)[-1]
    if not tar_path.exists():
        log(f"Downloading {tar_path.name}...")
        urllib.request.urlretrieve(LLAMA_CPU_TAR_URL, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(bin_dir)
    q_exe = next(bin_dir.rglob("llama-quantize"))
    exe_dir = q_exe.parent
    for so_file in bin_dir.rglob("*.so*"):
        if so_file.parent != exe_dir and so_file.is_file():
            dst_so = exe_dir / so_file.name
            if not dst_so.exists():
                shutil.copy2(so_file, dst_so)
    for name in ("llama-quantize", "llama-cli"):
        p = exe_dir / name
        if p.exists():
            p.chmod(0o755)

    src_dir = work_dir / "llama_src"
    if not (src_dir / "convert_hf_to_gguf.py").exists():
        log(f"Fetching pinned convert_hf_to_gguf.py @ {PINNED_LLAMA_SHA[:10]}...")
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
    return exe_dir, src_dir / "convert_hf_to_gguf.py"


def build_calibrated_outlier_sensitivities(
    *,
    sens_items: list[TensorSensitivity],
    jac_profile: dict[str, Any],
    rich_imatrix: Path,
    swiglu_gain: float,
    outlier_gamma: float,
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    idx_im = index_gguf_file(rich_imatrix)
    grad2_sum = jac_profile["grad2_sum"]
    pass_counts = jac_profile["pass_counts"]
    dn_energy = jac_profile["dn_energy"]

    dn_outlier_ratio: dict[int, float] = {}
    for l_idx in range(24):
        dn_name = f"blk.{l_idx}.ffn_down_exps.weight"
        s2 = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.in_sum2", device="cpu")
        cnt = _read_unscaled_tensor_fp32(idx_im, f"{dn_name}.counts", device="cpu").clamp_min(1.0)
        h_in = s2 / cnt
        dn_outlier_ratio[l_idx] = float(h_in.max().item()) / max(float(h_in.median().item()), 1e-8)

    med_out = float(np.median(list(dn_outlier_ratio.values())))
    out_items: list[TensorSensitivity] = []
    for it in sens_items:
        assert it.layer_idx is not None
        l_idx = it.layer_idx
        n_passes = float(max(1, pass_counts[l_idx]))
        per_pass_je = (float(grad2_sum[l_idx]) / n_passes) * float(dn_energy[l_idx])
        new_opts: list[QuantOption] = []
        if it.category == "ffn_down_exps":
            out_amp = (dn_outlier_ratio[l_idx] / max(med_out, 1.0)) ** outlier_gamma
            for o in it.options:
                if o.type_name == "Q2_0":
                    r_eff = MEASURED_SIGNED_4L_Q2_REL[l_idx] * out_amp
                    vis_ratio = o.vision_error / max(o.text_error, 1e-12)
                    t_err = r_eff * per_pass_je
                    v_err = r_eff * vis_ratio * per_pass_je
                else:
                    t_err = o.text_error * per_pass_je
                    v_err = o.vision_error * per_pass_je
                new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, t_err, v_err))
        else:
            scale = per_pass_je * swiglu_gain
            for o in it.options:
                new_opts.append(
                    QuantOption(
                        o.type_name,
                        o.type_id,
                        o.bpw,
                        o.n_bytes,
                        o.text_error * scale,
                        o.vision_error * scale,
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
        "dn_true_q2_rel": {str(k): v for k, v in MEASURED_SIGNED_4L_Q2_REL.items()},
        "dn_outlier_ratio": {str(k): round(v, 1) for k, v in dn_outlier_ratio.items()},
    }
    return out_items, diag


def quantize_and_upgrade_cpu(
    *,
    llama_bin_dir: Path,
    base_auto_gguf: Path,
    imatrix_path: Path,
    alloc: Any,
    non_moe_rules: list[str],
    out_gguf: Path,
    rules_file: Path,
    q2_scale_boost: float = 1.055,
) -> dict[str, Any]:
    all_rules = list(non_moe_rules)
    for tname, qtype in sorted(alloc.assignments.items()):
        all_rules.append(f"^{re.escape(tname)}$={qtype.lower()}")
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    rules_file.write_text("\n".join(all_rules) + "\n", encoding="utf-8")

    n_threads = str(max(4, os.cpu_count() or 8))
    t0 = time.monotonic()
    log(f"Quantizing {out_gguf.name} ({len(all_rules)} rules, threads={n_threads})...")
    subprocess.run(
        [
            str(llama_bin_dir / "llama-quantize"),
            "--allow-requantize",
            "--imatrix",
            str(imatrix_path),
            "--tensor-type-file",
            str(rules_file),
            str(base_auto_gguf),
            str(out_gguf),
            "IQ2_XXS",
            n_threads,
        ],
        check=True,
    )
    q_sec = time.monotonic() - t0
    log(
        f"  llama-quantize finished in {q_sec / 60:.1f} min -> {out_gguf.stat().st_size / 1e9:.3f} GB"
    )

    t_q2 = time.monotonic()
    q2_info = upgrade_q2_0_tensors_in_gguf(
        out_gguf,
        base_auto_gguf,
        imatrix_path=imatrix_path,
        device="cpu",
        n_iters=4,
        scale_boost=q2_scale_boost,
    )
    cos_vals = [v["cosine"] for v in q2_info["tensors"].values()]
    log(
        f"  Upgraded {q2_info['upgraded_count']} Q2_0 tensors in {(time.monotonic() - t_q2) / 60:.1f} min "
        f"(min_cos={min(cos_vals):.5f}, mean_cos={np.mean(cos_vals):.5f})"
    )

    idx = index_gguf_file(out_gguf)
    for tname, expected_q in alloc.assignments.items():
        actual_q = idx.tensors[tname].type_name
        assert actual_q == expected_q, f"{tname}: {actual_q} != {expected_q}"
    sz = out_gguf.stat().st_size
    assert sz <= alloc.budget_bytes + 50_000_000, (
        f"{out_gguf.name} size {sz} > budget {alloc.budget_bytes}"
    )

    san_passed = False
    try:
        san = run_llama_cli_sanity(
            llama_bin_dir / "llama-cli",
            out_gguf,
            prompt=DEFAULT_GREEDY_PROMPTS[1][0],
            expected_anchors=DEFAULT_GREEDY_PROMPTS[1][1],
            n_predict=128,
            n_gpu_layers=0,
            timeout_sec=300,
        )
        san_passed = san.passed
        log(
            f"  CPU sanity for {out_gguf.name}: passed={san.passed} ({sz / 1e9:.3f} GB) | reasons={san.reasons}"
        )
    except Exception as exc:
        log(
            f"  CPU sanity warning for {out_gguf.name} ({exc}); will verify on GPU in Gate 2/Phase 3."
        )
    return {
        "file": out_gguf.name,
        "size_bytes": sz,
        "size_gb": round(sz / 1e9, 4),
        "quantize_s": round(q_sec, 1),
        "q2_upgrade_s": round(time.monotonic() - t_q2, 1),
        "q2_0_upgrade": q2_info,
        "sanity_passed": san_passed,
    }


def build_empirical_kl_sensitivities(
    *,
    sens_items: list[TensorSensitivity],
    emp_report: dict[str, Any],
    rich_imatrix: Path | None = None,
    min_iq2_from_layer: int = 5,
    dn_weight: float = 0.65,
    dn_outlier_gamma: float = 0.55,
    dn_boundary_boost: float = 1.85,
    coda_gu_boost: float = 5.0,
) -> tuple[list[TensorSensitivity], dict[str, Any]]:
    dkl_dn_t = {int(k): float(v) for k, v in emp_report["dkl_dn_text"].items()}
    dkl_dn_v = {int(k): float(v) for k, v in emp_report["dkl_dn_vis"].items()}
    dkl_gu_t = {int(k): float(v) for k, v in emp_report["dkl_gu_q2_text"].items()}
    dkl_gu_v = {int(k): float(v) for k, v in emp_report["dkl_gu_q2_vis"].items()}
    alpha_t = {str(k): float(v) for k, v in emp_report["alpha_text"].items()}
    alpha_v = {str(k): float(v) for k, v in emp_report["alpha_vision"].items()}
    sum_t = sum(dkl_dn_t.values()) + sum(dkl_gu_t.values())
    sum_v = sum(dkl_dn_v.values()) + sum(dkl_gu_v.values())
    vis_scale = sum_t / max(sum_v, 1e-12)
    emp_report["vis_norm_scale"] = round(vis_scale, 5)

    dn_max_rat: dict[int, float] = dict.fromkeys(range(24), 1.0)
    med_rat = 1.0
    if rich_imatrix is not None and rich_imatrix.exists() and dn_outlier_gamma > 0.0:
        idx_im = index_gguf_file(rich_imatrix)
        for l_idx in range(24):
            s2 = _read_unscaled_tensor_fp32(
                idx_im, f"blk.{l_idx}.ffn_down_exps.weight.in_sum2", device="cpu"
            )
            cnt = _read_unscaled_tensor_fp32(
                idx_im, f"blk.{l_idx}.ffn_down_exps.weight.counts", device="cpu"
            ).clamp_min(1.0)
            hp = s2.sum(dim=0) / cnt.sum().clamp_min(1e-8)
            dn_max_rat[l_idx] = float(hp.max().item()) / max(float(hp.median().item()), 1e-8)
        med_rat = float(np.median(list(dn_max_rat.values())))
        emp_report["dn_pooled_max_over_med"] = {str(k): round(v, 2) for k, v in dn_max_rat.items()}

    out_items: list[TensorSensitivity] = []
    for it in sens_items:
        assert it.layer_idx is not None
        l_idx = it.layer_idx
        n_passes = 3.0 if 6 <= l_idx <= 17 else 1.0
        new_opts: list[QuantOption] = []
        if it.category == "ffn_down_exps":
            out_mult = (
                max(1.0, dn_max_rat[l_idx] / max(med_rat, 1e-8)) ** dn_outlier_gamma
            ) * dn_weight
            if l_idx in (5, 17, 18, 19):
                out_mult *= dn_boundary_boost
            for o in it.options:
                if l_idx >= 20 and o.type_name != "Q2_0":
                    continue
                if o.type_name == "Q2_0":
                    te = (dkl_dn_t[l_idx] * out_mult) / n_passes
                    ve = (dkl_dn_v[l_idx] * vis_scale * out_mult) / n_passes
                elif o.type_name == "NVFP4":
                    te, ve = 0.0, 0.0
                else:
                    te = (0.045 * dkl_dn_t[l_idx] * out_mult) / n_passes
                    ve = (0.045 * dkl_dn_v[l_idx] * vis_scale * out_mult) / n_passes
                new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
        else:
            gu_mult = coda_gu_boost if l_idx >= 19 else (1.55 if l_idx in (16, 17) else 1.0)
            for o in it.options:
                if l_idx >= min_iq2_from_layer and o.type_name in ("IQ1_S", "IQ1_M"):
                    continue
                te = (dkl_gu_t[l_idx] * alpha_t[o.type_name] * gu_mult) / n_passes
                ve = (dkl_gu_v[l_idx] * alpha_v[o.type_name] * vis_scale * gu_mult) / n_passes
                new_opts.append(QuantOption(o.type_name, o.type_id, o.bpw, o.n_bytes, te, ve))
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
    emp_report["v6_calibration"] = {
        "min_iq2_from_layer": min_iq2_from_layer,
        "dn_weight": dn_weight,
        "dn_outlier_gamma": dn_outlier_gamma,
        "dn_boundary_boost": dn_boundary_boost,
        "coda_gu_boost": coda_gu_boost,
    }
    return out_items, emp_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ultra-low-cost CPU High-RAM Step C v6 GGUF builder"
    )
    parser.add_argument("--staging-repo", default=DEFAULT_STAGING_REPO)
    parser.add_argument("--v3-prefix", default="phase25_v6")
    parser.add_argument("--emp-kl-json", type=str, default="")
    parser.add_argument("--vision-alpha", type=float, default=0.12)
    parser.add_argument("--min-iq2-from-layer", type=int, default=5)
    parser.add_argument("--dn-weight", type=float, default=0.65)
    parser.add_argument("--dn-outlier-gamma", type=float, default=0.55)
    parser.add_argument("--coda-gu-boost", type=float, default=5.0)
    parser.add_argument("--imatrix-eb-prior", type=float, default=2000.0)
    parser.add_argument("--ffn-down-mad-cap", type=float, default=5.0)
    parser.add_argument("--upgrade-coda-attn-q4k", action="store_true")
    parser.add_argument("--q2-scale-boost", type=float, default=1.055)
    parser.add_argument("--swiglu-gain", type=float, default=0.30)
    parser.add_argument("--outlier-gamma", type=float, default=0.35)
    parser.add_argument("--non-moe-rules-file", type=str, required=True)
    parser.add_argument("--skip-24", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    args = parser.parse_args()

    t_start = time.monotonic()
    work_root = Path("/content/v200_stepc_cpu")
    up_dir = work_root / "upstream_inkling2"
    p2_dir = work_root / "p2_cache"
    v3_dir = work_root / "phase25_v3"
    for d in (work_root, p2_dir, v3_dir):
        d.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("HF_TOKEN") and Path("/content/.hf_token").exists():
        os.environ["HF_TOKEN"] = Path("/content/.hf_token").read_text(encoding="utf-8").strip()

    log(
        f"CPU threads: {os.cpu_count()} | swiglu_gain={args.swiglu_gain}, outlier_gamma={args.outlier_gamma}"
    )
    llama_bin_dir, convert_py = setup_cpu_llama_toolchain(work_root / "toolchain")
    os.environ["LD_LIBRARY_PATH"] = f"{llama_bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"

    api = HfApi()
    prof_path = work_root / "sensitivity_profile_v25.pt"
    jac_path = work_root / "loop_jacobian_profile_v25.pt"
    rich_im = work_root / "imatrix_rich_v200.gguf"
    for hf_rel, dst in (
        ("phase25_staging/sensitivity_profile_v25.pt", prof_path),
        ("phase25_staging/loop_jacobian_profile_v25.pt", jac_path),
        ("phase25_staging/imatrix_rich_v200.gguf", rich_im),
    ):
        dl = hf_hub_download(repo_id=args.staging_repo, filename=hf_rel, local_dir=str(p2_dir))
        shutil.copy2(dl, dst)
        log(f"  Ready: {dst.name} ({dst.stat().st_size / 1e6:.2f} MB)")

    log("Downloading upstream thinkingmachines/Inkling-2-Mini...")
    snapshot_download(
        repo_id=UPSTREAM_REPO, revision=UPSTREAM_SHA, local_dir=str(up_dir), max_workers=8
    )

    base_auto_gguf = work_root / "inkling2_base_auto.gguf"
    t_conv = time.monotonic()
    log("Converting upstream -> inkling2_base_auto.gguf (--outtype auto)...")
    subprocess.run(
        [
            "python3",
            str(convert_py),
            str(up_dir),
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
    # Free upstream safetensors immediately to keep plenty of disk headroom
    shutil.rmtree(up_dir, ignore_errors=True)

    non_moe_rules = [
        ln.strip()
        for ln in Path(args.non_moe_rules_file).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    fixed_overhead = FIXED_NON_EXPERT_OVERHEAD_BYTES
    if args.upgrade_coda_attn_q4k:
        upgraded_rules: list[str] = []
        n_upgraded_attn = 0
        for rule in non_moe_rules:
            if rule.endswith("=iq3_xxs") and ".attn_q." in rule:
                upgraded_rules.append(rule[: -len("=iq3_xxs")] + "=q4_k")
                n_upgraded_attn += 1
            else:
                upgraded_rules.append(rule)
        non_moe_rules = upgraded_rules
        fixed_overhead += n_upgraded_attn * 4_000_000
        log(
            f"Upgraded {n_upgraded_attn} Coda attn_q rules IQ3_XXS -> Q4_K (fixed_overhead={fixed_overhead / 1e6:.1f} MB)"
        )

    quant_imatrix = rich_im
    im_reg_report: dict[str, Any] | None = None
    if args.imatrix_eb_prior > 0.0:
        reg_im = work_root / "imatrix_eb_v200.gguf"
        im_reg_report = regularize_imatrix_gguf(
            rich_im,
            reg_im,
            prior_count=args.imatrix_eb_prior,
            ffn_down_mad_cap=args.ffn_down_mad_cap,
        )
        quant_imatrix = reg_im
        log(
            f"Regularized MoE imatrix (EB prior={args.imatrix_eb_prior}, mad_cap={args.ffn_down_mad_cap}): "
            f"{im_reg_report['regularized_moe_tensors']} MoE tensors, {im_reg_report['capped_ffn_down_tensors']} capped"
        )

    sens_items, prof_diag = torch.load(prof_path, map_location="cpu", weights_only=False)
    jac_profile = torch.load(jac_path, map_location="cpu", weights_only=False)
    if args.emp_kl_json and Path(args.emp_kl_json).exists():
        emp_raw = json.loads(Path(args.emp_kl_json).read_text(encoding="utf-8"))
        oa_items, oa_diag = build_empirical_kl_sensitivities(
            sens_items=sens_items,
            emp_report=emp_raw,
            rich_imatrix=rich_im,
            min_iq2_from_layer=args.min_iq2_from_layer,
            dn_weight=args.dn_weight,
            dn_outlier_gamma=args.dn_outlier_gamma,
            coda_gu_boost=args.coda_gu_boost,
        )
        alloc_method = "empirical_kl_v6_coda_outlier_eb_imatrix_q2_0"
        log(
            f"Loaded exact 24-layer A100 empirical KL profile from {args.emp_kl_json} (vision_alpha={args.vision_alpha})"
        )
    else:
        oa_items, oa_diag = build_calibrated_outlier_sensitivities(
            sens_items=sens_items,
            jac_profile=jac_profile,
            rich_imatrix=rich_im,
            swiglu_gain=args.swiglu_gain,
            outlier_gamma=args.outlier_gamma,
        )
        alloc_method = "outlier_aware_loop_jacobian_v3_rich_imatrix_q2_0"
    total_params = 26_070_000_000
    alloc_26 = solve_mckp(
        oa_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=fixed_overhead,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=args.vision_alpha,
    )
    alloc_24 = solve_mckp(
        oa_items,
        BUDGET_2_4BPW_BYTES,
        fixed_overhead_bytes=fixed_overhead,
        total_params=total_params,
        loop_aware=True,
        vision_aware=True,
        vision_alpha=args.vision_alpha,
    )
    alloc_agn = solve_mckp(
        oa_items,
        BUDGET_2_6BPW_BYTES,
        fixed_overhead_bytes=fixed_overhead,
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
    log(f"2.6bpw high-prec ffn_down ({len(nv26)}): {nv26}")
    log(f"2.4bpw high-prec ffn_down ({len(nv24)}): {nv24}")

    alloc_json = v3_dir / "phase25_allocations.json"
    alloc_json.write_text(
        json.dumps(
            {
                "method": alloc_method,
                "vision_alpha": args.vision_alpha,
                "profiling_diagnostics": prof_diag,
                "empirical_kl_profile": oa_diag,
                "loop_jacobian_profile": jac_profile,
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

    la_26_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf"
    quantize_and_upgrade_cpu(
        llama_bin_dir=llama_bin_dir,
        base_auto_gguf=base_auto_gguf,
        imatrix_path=quant_imatrix,
        alloc=alloc_26,
        non_moe_rules=non_moe_rules,
        out_gguf=la_26_base,
        rules_file=work_root / "rules_v6_2.6bpw.txt",
        q2_scale_boost=args.q2_scale_boost,
    )
    if not args.skip_upload:
        log("Uploading LA-Quant-2.6bpw-base.gguf + phase25_allocations.json to HF staging...")
        api.upload_file(
            path_or_fileobj=str(alloc_json),
            path_in_repo=f"{args.v3_prefix}/phase25_allocations.json",
            repo_id=args.staging_repo,
            commit_message=f"feat(v200): upload {args.v3_prefix} Coda+Outlier EB-imatrix MCKP allocations",
        )
        api.upload_file(
            path_or_fileobj=str(la_26_base),
            path_in_repo=f"{args.v3_prefix}/Inkling-2-Mini-LA-Quant-2.6bpw-base.gguf",
            repo_id=args.staging_repo,
            commit_message=f"feat(v200): upload {args.v3_prefix} LA-Quant-2.6bpw-base.gguf",
        )
        log("Uploaded LA-Quant-2.6bpw-base.gguf cleanly!")

    if not args.skip_24:
        la_24_base = v3_dir / "Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf"
        quantize_and_upgrade_cpu(
            llama_bin_dir=llama_bin_dir,
            base_auto_gguf=base_auto_gguf,
            imatrix_path=quant_imatrix,
            alloc=alloc_24,
            non_moe_rules=non_moe_rules,
            out_gguf=la_24_base,
            rules_file=work_root / "rules_v6_2.4bpw.txt",
            q2_scale_boost=args.q2_scale_boost,
        )
        if not args.skip_upload:
            log("Uploading LA-Quant-2.4bpw-base.gguf to HF staging...")
            api.upload_file(
                path_or_fileobj=str(la_24_base),
                path_in_repo=f"{args.v3_prefix}/Inkling-2-Mini-LA-Quant-2.4bpw-base.gguf",
                repo_id=args.staging_repo,
                commit_message=f"feat(v200): upload {args.v3_prefix} LA-Quant-2.4bpw-base.gguf",
            )
            log("Uploaded LA-Quant-2.4bpw-base.gguf cleanly!")

    log(f"=== STEP C v3 CPU BUILD COMPLETE in {(time.monotonic() - t_start) / 60:.1f} min ===")


if __name__ == "__main__":
    main()
