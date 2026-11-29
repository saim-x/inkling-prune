"""Cross-platform 12 GB VRAM + 16 GB RAM smart launcher for llama-server (Windows + Linux)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ServerLaunchConfig:
    """Configuration for 100%-VRAM Inkling 2 Mini serving on 12 GB GPUs."""

    llama_server_bin: Path
    model_gguf: Path
    mmproj_gguf: Path | None = None
    draft_gguf: Path | None = None
    draft_max: int = 3
    host: str = "127.0.0.1"
    port: int = 8080
    ctx_size: int = 16384
    parallel: int = 1
    n_gpu_layers: int = 99
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    cache_ram_mib: int = 0
    load_mode: str = "none"
    flash_attn: bool = True
    jinja: bool = True


def build_llama_server_cmd(cfg: ServerLaunchConfig) -> list[str]:
    """Build the verified 100%-VRAM, <3 GB Host RAM `llama-server` command line.

    Key 12 GB + 16 GB RAM guardrails:
    - `-ngl 99` (zero CPU expert offload!)
    - `-np 1` (single desktop slot — avoids 4x KV/compute buffer over-allocation)
    - `-lm none` (disables Windows mmap working-set inflation so Host RAM stays < 2 GB)
    - `-fa on` + `--cache-type-k q8_0 --cache-type-v q8_0` (compact KV cache in VRAM)
    - `--cache-ram 0` (prevents host RAM creep during multi-screenshot sessions)
    - `--jinja` (accurate Inkling 2 chat & tool template)
    """
    cmd: list[str] = [
        str(cfg.llama_server_bin),
        "-m",
        str(cfg.model_gguf),
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "-c",
        str(cfg.ctx_size),
        "-np",
        str(cfg.parallel),
        "-ngl",
        str(cfg.n_gpu_layers),
        "--cache-type-k",
        cfg.cache_type_k,
        "--cache-type-v",
        cfg.cache_type_v,
        "--cache-ram",
        str(cfg.cache_ram_mib),
        "-lm",
        cfg.load_mode,
    ]
    if cfg.flash_attn:
        cmd.extend(["-fa", "on"])
    if cfg.jinja:
        cmd.append("--jinja")
    if cfg.mmproj_gguf is not None:
        cmd.extend(["--mmproj", str(cfg.mmproj_gguf)])
    if cfg.draft_gguf is not None:
        cmd.extend(
            [
                "--model-draft",
                str(cfg.draft_gguf),
                "--spec-type",
                "draft-dspark",
                "--spec-draft-n-max",
                str(cfg.draft_max),
                "-ngld",
                str(cfg.n_gpu_layers),
            ]
        )
    return cmd
