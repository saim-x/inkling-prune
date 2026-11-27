"""Automated pinned llama.cpp conversion, imatrix generation, and LA-Q4_Mix quantization."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class GgufRecipe:
    """One named GGUF quantization recipe from `configs/quant/la_gguf_recipes.yaml`."""

    name: str
    base_quant: str
    use_imatrix: bool
    description: str
    tensor_types: dict[str, str] = field(default_factory=dict)

    def compiled_patterns(self) -> list[tuple[re.Pattern[str], str]]:
        """Compile all `--tensor-type` regex overrides in declaration order."""
        return [(re.compile(pat), qtype) for pat, qtype in self.tensor_types.items()]


def load_gguf_recipes(path: Path | str) -> dict[str, GgufRecipe]:
    """Parse `configs/quant/la_gguf_recipes.yaml` into validated `GgufRecipe` objects."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    recipes: dict[str, GgufRecipe] = {}
    for name, body in raw.get("recipes", {}).items():
        tt_map = {str(k): str(v) for k, v in (body.get("tensor_types") or {}).items()}
        # Validate every regex compiles cleanly on load
        for pat in tt_map:
            re.compile(pat)
        recipes[str(name)] = GgufRecipe(
            name=str(name),
            base_quant=str(body["base_quant"]),
            use_imatrix=bool(body.get("use_imatrix", False)),
            description=str(body.get("description", "")),
            tensor_types=tt_map,
        )
    return recipes


def match_tensor_quant_type(tensor_name: str, recipe: GgufRecipe) -> str:
    """Return the effective quantization type assigned to `tensor_name` under `recipe`."""
    for pattern, qtype in recipe.compiled_patterns():
        if pattern.search(tensor_name):
            return qtype
    return recipe.base_quant


def build_convert_cmd(
    convert_script: Path | str,
    hf_checkpoint_dir: Path | str,
    output_gguf: Path | str,
    outtype: str = "bf16",
    python_exe: str = "python3",
) -> list[str]:
    """Construct the `convert_hf_to_gguf.py` invocation for Inkling 2 Mini."""
    return [
        python_exe,
        str(convert_script),
        str(hf_checkpoint_dir),
        "--outfile",
        str(output_gguf),
        "--outtype",
        outtype,
    ]


def build_imatrix_cmd(
    llama_imatrix_bin: Path | str,
    input_gguf: Path | str,
    calib_txt: Path | str,
    output_imatrix: Path | str,
    *,
    ctx_size: int = 512,
    chunks: int = 128,
    n_gpu_layers: int = 99,
) -> list[str]:
    """Construct the `llama-imatrix` invocation."""
    return [
        str(llama_imatrix_bin),
        "-m",
        str(input_gguf),
        "-f",
        str(calib_txt),
        "-o",
        str(output_imatrix),
        "-c",
        str(ctx_size),
        "--chunks",
        str(chunks),
        "-ngl",
        str(n_gpu_layers),
    ]


def build_quantize_cmd(
    llama_quantize_bin: Path | str,
    input_gguf: Path | str,
    output_gguf: Path | str,
    recipe: GgufRecipe,
    *,
    imatrix_path: Path | str | None = None,
    threads: int | None = None,
) -> list[str]:
    """Construct `llama-quantize` CLI args including `--imatrix` and `--tensor-type` rules."""
    cmd: list[str] = [str(llama_quantize_bin)]
    if recipe.use_imatrix:
        if imatrix_path is None:
            raise ValueError(f"Recipe '{recipe.name}' requires imatrix_path")
        cmd.extend(["--imatrix", str(imatrix_path)])
    for pattern, qtype in recipe.tensor_types.items():
        cmd.extend(["--tensor-type", f"{pattern}={qtype}"])
    cmd.extend([str(input_gguf), str(output_gguf), recipe.base_quant])
    if threads is not None:
        cmd.append(str(threads))
    return cmd


def run_command_checked(
    cmd: list[str], cwd: Path | str | None = None
) -> subprocess.CompletedProcess[str]:
    """Execute a GGUF toolchain subprocess with strict error checking."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        check=True,
        text=True,
        capture_output=True,
    )
