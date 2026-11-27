"""Unified Typer CLI for `inkling-prune`: inspect, profile, prune, heal, export-gguf, eval, bench, publish."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import torch
import typer
import yaml
from rich.console import Console
from rich.table import Table

from inkling_prune import __version__
from inkling_prune.arch.inkling2 import (
    estimate_model_params,
    inspect_checkpoint,
    load_inkling2_spec,
)
from inkling_prune.arch.synthetic import (
    SyntheticInkling2Config,
    SyntheticInkling2Model,
    save_synthetic_checkpoint,
)
from inkling_prune.calibration.loader import (
    load_calibration_recipe,
    load_calibration_samples,
    save_calibration_shard,
)
from inkling_prune.gguf.convert import (
    build_convert_cmd,
    build_imatrix_cmd,
    build_quantize_cmd,
    load_gguf_recipes,
)
from inkling_prune.pruning.slicer import slice_checkpoint
from inkling_prune.pruning.validator import validate_pruned_checkpoint
from inkling_prune.publish.hf_upload import set_repo_visibility, upload_directory_to_hf
from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd
from inkling_prune.saliency.hooks import PassStratifiedProfiler, SaliencyAccumulator
from inkling_prune.saliency.metrics import SaliencyConfig, select_experts_for_model

app = typer.Typer(
    name="inkling-prune",
    help="Loop-Aware REAP (LA-REAP) expert pruning, healing & LA-GGUF toolkit for Inkling 2 Mini.",
    no_args_is_help=True,
)
console = Console()


@app.command("version")
def cmd_version() -> None:
    """Print package version."""
    console.print(f"inkling-prune {__version__}")


@app.command("inspect")
def cmd_inspect(
    checkpoint_dir: Annotated[
        Path, typer.Argument(help="Checkpoint directory containing config.json")
    ],
    header_json: Annotated[
        Path | None,
        typer.Option("--header-json", help="Optional cached safetensors header JSON"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    """Inspect Inkling 2 Mini architecture, loop bounds, and dynamic NVFP4/MXFP8 slice plan."""
    report = inspect_checkpoint(checkpoint_dir, header_json=header_json)
    if as_json:
        console.print_json(json.dumps(report.to_dict()))
        if not report.is_valid:
            raise typer.Exit(code=1)
        return

    table = Table(title=f"Inkling 2 Mini Inspection — {checkpoint_dir}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Model Type", report.spec.model_type)
    table.add_row(
        "Layers (Physical / Logical)",
        f"{report.spec.num_hidden_layers} / {report.spec.logical_layer_count}",
    )
    table.add_row(
        "Loop Core",
        f"layers {report.spec.core_start}..{report.spec.core_end - 1} x {report.spec.num_passes} passes",
    )
    table.add_row(
        "Experts (Total / Active)",
        f"{report.spec.n_routed_experts} / top-{report.spec.num_experts_per_tok}",
    )
    table.add_row(
        "Router Config",
        f"route_scale={report.spec.route_scale}, use_gate_bias={report.spec.use_gate_bias}",
    )
    table.add_row("Total Tensors", str(report.total_tensors))
    table.add_row("Sliced Axis-0 Tensors", str(len(report.sliced_tensors)))
    table.add_row("Verbatim MLP Scalar Tensors", str(len(report.verbatim_mlp_tensors)))
    table.add_row("Status", "[green]VALID[/green]" if report.is_valid else "[red]INVALID[/red]")
    console.print(table)

    for target in (80, 64, 48):
        if target < report.spec.n_routed_experts:
            est = estimate_model_params(report.spec, target_experts=target)
            console.print(
                f"  Estimate {target}E ({est['expert_sparsity'] * 100:.1f}% sparsity): "
                f"~{est['total_params_b']:.2f}B total params"
            )

    if not report.is_valid:
        for err in report.errors:
            console.print(f"[red]ERROR:[/red] {err}")
        raise typer.Exit(code=1)


@app.command("profile")
def cmd_profile(
    output: Annotated[Path, typer.Option("-o", "--output", help="Output .npz saliency stats path")],
    synthetic: Annotated[
        bool, typer.Option("--synthetic", help="Run profiling on tiny CPU synthetic looped-MoE")
    ] = False,
    num_batches: Annotated[int, typer.Option(help="Number of synthetic batches")] = 4,
    seq_len: Annotated[int, typer.Option(help="Sequence length for synthetic profiling")] = 32,
) -> None:
    """Profile pass-stratified (p=0,1,2) & modality-aware expert saliency."""
    if not synthetic:
        console.print(
            "[yellow]For full 26.4B upstream profiling, run scripts/colab_pipeline.sh on Colab A100 "
            "or pass --synthetic for local CPU verification.[/yellow]"
        )
        raise typer.Exit(code=2)

    cfg = SyntheticInkling2Config()
    model = SyntheticInkling2Model(cfg)
    model.eval()
    spec = cfg.to_spec()

    with PassStratifiedProfiler(model, spec) as profiler:
        gen = torch.Generator().manual_seed(cfg.seed)
        for b in range(num_batches):
            profiler.reset_pass_tracker()
            ids = torch.randint(0, cfg.vocab_size, (2, seq_len), generator=gen)
            vis_mask = torch.zeros(2 * seq_len, dtype=torch.bool)
            if b % 2 == 0:
                vis_mask[: seq_len // 2] = True
            profiler.set_vision_token_mask(vis_mask)
            with torch.no_grad():
                _ = model(ids)
        profiler.accumulator.metadata = {"synthetic": True, "num_batches": num_batches}
        saved = profiler.accumulator.save(output)

    console.print(f"[green]Saved pass-stratified saliency stats:[/green] {saved}")


@app.command("prune")
def cmd_prune(
    source_dir: Annotated[Path, typer.Option("--source", help="Source checkpoint directory")],
    stats_npz: Annotated[Path, typer.Option("--stats", help="Saliency .npz file from profile")],
    output_dir: Annotated[
        Path, typer.Option("--output", help="Output pruned checkpoint directory")
    ],
    config_yaml: Annotated[
        Path | None, typer.Option("--config", help="Optional pruning recipe YAML")
    ] = None,
    target_experts: Annotated[int | None, typer.Option("--target-experts")] = None,
    method: Annotated[str | None, typer.Option("--method")] = None,
) -> None:
    """Surgically slice an Inkling 2 Mini checkpoint using LA-REAP saliency stats."""
    cfg_dict: dict[str, Any] = {}
    if config_yaml is not None:
        cfg_dict = yaml.safe_load(config_yaml.read_text(encoding="utf-8")) or {}

    acc = SaliencyAccumulator.load(stats_npz)
    sal_cfg = SaliencyConfig(
        target_experts=int(
            target_experts if target_experts is not None else cfg_dict.get("target_experts", 64)
        ),
        method=str(method or cfg_dict.get("method", "la_reap")),  # type: ignore[arg-type]
        saliency_variant=str(cfg_dict.get("saliency_variant", "hybrid")),  # type: ignore[arg-type]
        alpha=float(cfg_dict.get("alpha", 0.5)),
        pass_weights=tuple(float(x) for x in cfg_dict.get("pass_weights", [0.25, 0.35, 0.40])),
        min_token_floor=int(cfg_dict.get("min_token_floor", 1)),
        vision_floor_ratio=float(cfg_dict.get("vision_floor_ratio", 0.15)),
        vision_floor_layers=tuple(
            int(x) for x in cfg_dict.get("vision_floor_layers", [0, 1, 2, 3, 4, 5])
        ),
    )
    plan = select_experts_for_model(acc, sal_cfg)
    result = slice_checkpoint(source_dir, output_dir, plan)
    console.print(
        f"[green]Pruned checkpoint written to {result.output_dir}[/green] "
        f"(sliced {result.sliced_tensor_count}/{result.total_tensor_count} tensors, "
        f"validation={'PASS' if result.validation.passed else 'FAIL'})"
    )


@app.command("validate")
def cmd_validate(
    checkpoint_dir: Annotated[Path, typer.Argument(help="Pruned checkpoint directory")],
    expected_experts: Annotated[int | None, typer.Option("--expected-experts")] = None,
) -> None:
    """Validate shapes, dtypes, finiteness, and quant-config consistency of a pruned checkpoint."""
    spec = load_inkling2_spec(checkpoint_dir)
    target = expected_experts if expected_experts is not None else spec.n_routed_experts
    rep = validate_pruned_checkpoint(checkpoint_dir, expected_experts=target)
    console.print_json(json.dumps(rep.to_dict()))
    if not rep.passed:
        raise typer.Exit(code=1)


@app.command("build-calib")
def cmd_build_calib(
    recipe_yaml: Annotated[Path, typer.Argument(help="Calibration recipe YAML")],
    output_jsonl: Annotated[Path, typer.Option("-o", "--output", help="Output shard .jsonl")],
    offline_synthetic: Annotated[bool, typer.Option("--offline-synthetic")] = True,
    max_samples: Annotated[int | None, typer.Option("--max-samples")] = None,
    image_dir: Annotated[Path | None, typer.Option("--image-dir")] = None,
) -> None:
    """Build and 13-gram decontaminate a deterministic calibration shard."""
    recipe = load_calibration_recipe(recipe_yaml)
    samples, report = load_calibration_samples(
        recipe,
        offline_synthetic=offline_synthetic,
        image_dir=image_dir,
        max_samples=max_samples,
    )
    meta = save_calibration_shard(samples, report, output_jsonl)
    console.print_json(json.dumps(meta))


@app.command("make-synthetic")
def cmd_make_synthetic(
    output_dir: Annotated[
        Path, typer.Argument(help="Destination directory for synthetic checkpoint")
    ],
) -> None:
    """Generate a tiny CPU synthetic Inkling 2 Mini checkpoint (NVFP4 + MXFP8 + gate.bias)."""
    out = save_synthetic_checkpoint(output_dir)
    console.print(f"[green]Created synthetic Inkling 2 Mini checkpoint at:[/green] {out}")


@app.command("export-gguf")
def cmd_export_gguf(
    recipes_yaml: Annotated[Path, typer.Option("--recipes")] = Path(
        "configs/quant/la_gguf_recipes.yaml"
    ),
    recipe_name: Annotated[str, typer.Option("--recipe")] = "LA-Q4_Mix",
    hf_dir: Annotated[Path, typer.Option("--hf-dir")] = Path("outputs/pruned"),
    work_dir: Annotated[Path, typer.Option("--work-dir")] = Path("outputs/gguf"),
    llama_cpp_dir: Annotated[Path, typer.Option("--llama-cpp-dir")] = Path("llama.cpp"),
    dry_run: Annotated[bool, typer.Option("--dry-run")] = True,
) -> None:
    """Print or execute pinned llama.cpp convert -> imatrix -> LA-Q4_Mix quantize commands."""
    recipes = load_gguf_recipes(recipes_yaml)
    if recipe_name not in recipes:
        console.print(f"[red]Unknown recipe '{recipe_name}'. Available: {sorted(recipes)}[/red]")
        raise typer.Exit(code=1)
    rec = recipes[recipe_name]
    bf16_gguf = work_dir / "model-bf16.gguf"
    imatrix_path = work_dir / "imatrix.gguf"
    out_gguf = work_dir / f"Inkling-2-Mini-LA-REAP-{recipe_name}.gguf"

    cmds = [
        build_convert_cmd(llama_cpp_dir / "convert_hf_to_gguf.py", hf_dir, bf16_gguf),
        build_imatrix_cmd(
            llama_cpp_dir / "build/bin/llama-imatrix",
            bf16_gguf,
            work_dir / "calib.txt",
            imatrix_path,
        ),
        build_quantize_cmd(
            llama_cpp_dir / "build/bin/llama-quantize",
            bf16_gguf,
            out_gguf,
            rec,
            imatrix_path=imatrix_path if rec.use_imatrix else None,
        ),
    ]
    for c in cmds:
        console.print(" ".join(c))
    if not dry_run:
        console.print(
            "[yellow]Use scripts/colab_pipeline.sh to execute on GPU with sanity checks.[/yellow]"
        )


@app.command("serve-cmd")
def cmd_serve_cmd(
    llama_server: Annotated[Path, typer.Option("--llama-server")],
    model_gguf: Annotated[Path, typer.Option("--model")],
    mmproj: Annotated[Path | None, typer.Option("--mmproj")] = None,
    draft_gguf: Annotated[Path | None, typer.Option("--draft")] = None,
    ctx_size: Annotated[int, typer.Option("--ctx")] = 16384,
) -> None:
    """Emit the verified 12 GB VRAM / 16 GB RAM `llama-server` command."""
    cmd = build_llama_server_cmd(
        ServerLaunchConfig(
            llama_server_bin=llama_server,
            model_gguf=model_gguf,
            mmproj_gguf=mmproj,
            draft_gguf=draft_gguf,
            ctx_size=ctx_size,
        )
    )
    console.print(" ".join(cmd))


@app.command("publish")
def cmd_publish(
    local_dir: Annotated[Path, typer.Argument(help="Local artifact directory to upload")],
    repo_id: Annotated[
        str, typer.Option("--repo-id", help="Target HF repo (e.g. saimcodes/...)")
    ] = "",
    public: Annotated[bool, typer.Option("--public", help="Create or flip repo to public")] = False,
    flip_only: Annotated[
        bool, typer.Option("--flip-only", help="Only change repo visibility")
    ] = False,
) -> None:
    """Upload artifacts atomically to Hugging Face Hub or flip staging repo visibility."""
    if not repo_id:
        console.print("[red]--repo-id is required[/red]")
        raise typer.Exit(code=1)
    if flip_only:
        set_repo_visibility(repo_id, private=not public)
        console.print(f"[green]Updated {repo_id} visibility: private={not public}[/green]")
        return
    url = upload_directory_to_hf(local_dir, repo_id=repo_id, private=not public)
    console.print(f"[green]Uploaded {local_dir} -> {repo_id}[/green] ({url})")
