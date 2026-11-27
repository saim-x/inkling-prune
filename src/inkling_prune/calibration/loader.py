"""Deterministic multimodal calibration loader with synthetic UI fallback and decontamination."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

from inkling_prune.calibration.decontaminate import DecontaminationReport, NgramDecontaminator


@dataclass(frozen=True)
class CalibrationSourceSpec:
    """Single dataset source inside a calibration recipe YAML."""

    name: str
    modality: str  # "text" or "vision"
    weight: float
    hf_dataset: str
    split: str = "train"
    text_field: str = "text"
    hf_config: str | None = None
    image_field: str | None = None
    fallback_synthetic_ui: bool = False


@dataclass(frozen=True)
class CalibrationRecipe:
    """Parsed calibration mixture recipe from `configs/calibration/*.yaml`."""

    name: str
    description: str
    seed: int
    num_samples: int
    seq_len: int
    ngram_size: int
    benchmarks: tuple[str, ...]
    sources: tuple[CalibrationSourceSpec, ...]


@dataclass
class CalibrationSample:
    """One calibration item (text or image+text multimodal)."""

    sample_id: str
    source: str
    modality: str
    text: str
    image_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "modality": self.modality,
            "text": self.text,
            "image_path": self.image_path,
            "metadata": self.metadata,
        }


def load_calibration_recipe(path: Path | str) -> CalibrationRecipe:
    """Load and validate a YAML calibration recipe."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    decontam = raw.get("decontaminate", {})
    sources = tuple(
        CalibrationSourceSpec(
            name=str(s["name"]),
            modality=str(s.get("modality", "text")),
            weight=float(s["weight"]),
            hf_dataset=str(s["hf_dataset"]),
            hf_config=s.get("hf_config"),
            split=str(s.get("split", "train")),
            text_field=str(s.get("text_field", "text")),
            image_field=s.get("image_field"),
            fallback_synthetic_ui=bool(s.get("fallback_synthetic_ui", False)),
        )
        for s in raw["sources"]
    )
    total_w = sum(s.weight for s in sources)
    if abs(total_w - 1.0) > 1e-3:
        raise ValueError(f"Calibration source weights must sum to 1.0, got {total_w:.4f}")

    return CalibrationRecipe(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        seed=int(raw.get("seed", 42)),
        num_samples=int(raw.get("num_samples", 512)),
        seq_len=int(raw.get("seq_len", 2048)),
        ngram_size=int(decontam.get("ngram_size", 13)),
        benchmarks=tuple(str(b) for b in decontam.get("benchmarks", [])),
        sources=sources,
    )


def generate_synthetic_ui_image(
    output_path: Path | str,
    seed: int,
    width: int = 640,
    height: int = 360,
) -> tuple[Path, str]:
    """Generate a deterministic synthetic GUI screenshot + coordinate grounding prompt."""
    rng = random.Random(seed)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bg = (rng.randint(235, 250), rng.randint(238, 252), rng.randint(242, 255))
    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)

    # Top navbar
    draw.rectangle([0, 0, width, 44], fill=(28, 35, 48))
    draw.text((16, 14), f"Workspace #{seed % 997}", fill=(240, 244, 248))

    labels = ["Submit Order", "Save Draft", "Run Tests", "Export CSV", "Deploy Build", "Approve PR"]
    chosen_idx = rng.randrange(len(labels))
    target_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    target_label = labels[chosen_idx]

    for idx, label in enumerate(labels):
        col = idx % 3
        row = idx // 3
        x0 = 40 + col * 190 + rng.randint(-6, 6)
        y0 = 85 + row * 110 + rng.randint(-6, 6)
        x1 = x0 + 150
        y1 = y0 + 48
        fill = (37, 99, 235) if idx == chosen_idx else (71, 85, 105)
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=fill)
        draw.text((x0 + 18, y0 + 16), label, fill=(255, 255, 255))
        if idx == chosen_idx:
            target_box = (x0, y0, x1, y1)

    img.save(out, format="PNG")
    cx = (target_box[0] + target_box[2]) // 2
    cy = (target_box[1] + target_box[3]) // 2
    prompt = (
        f"You are a GUI grounding agent viewing a {width}x{height} interface screenshot. "
        f"Locate the '{target_label}' button and output its center pixel coordinates in JSON: "
        f'{{"action": "click", "target": "{target_label}", "x": {cx}, "y": {cy}}}.'
    )
    return out, prompt


def build_synthetic_calibration_samples(
    recipe: CalibrationRecipe,
    image_dir: Path | str | None = None,
    max_samples: int | None = None,
) -> list[CalibrationSample]:
    """Build deterministic offline synthetic calibration samples matching recipe proportions."""
    total = max_samples if max_samples is not None else recipe.num_samples
    rng = random.Random(recipe.seed)
    samples: list[CalibrationSample] = []

    allocated = 0
    for s_idx, src in enumerate(recipe.sources):
        count = (
            total - allocated
            if s_idx == len(recipe.sources) - 1
            else max(1, round(total * src.weight))
        )
        allocated += count

        for j in range(count):
            sample_seed = recipe.seed * 10007 + s_idx * 997 + j
            sample_id = f"{recipe.name}_{src.name}_{j:04d}"
            if src.modality == "vision":
                img_path_str: str | None = None
                if image_dir is not None:
                    img_p, prompt = generate_synthetic_ui_image(
                        Path(image_dir) / f"{sample_id}.png",
                        seed=sample_seed,
                    )
                    img_path_str = str(img_p)
                else:
                    prompt = (
                        f"GUI grounding sample {j}: click button at x={100 + (sample_seed % 400)}, "
                        f"y={90 + (sample_seed % 200)} on the application toolbar."
                    )
                samples.append(
                    CalibrationSample(
                        sample_id=sample_id,
                        source=src.name,
                        modality="vision",
                        text=prompt,
                        image_path=img_path_str,
                        metadata={"synthetic": True},
                    )
                )
            elif "code" in src.name:
                fn_id = sample_seed % 10000
                text = (
                    f"def compute_window_metric_{fn_id}(values: list[float], stride: int = 4) -> float:\n"
                    f"    \"\"\"Compute rolling harmonic mean over stride {rng.randint(2, 8)}.\"\"\"\n"
                    f"    acc = [v for i, v in enumerate(values) if i % stride == 0 and v > 0.0]\n"
                    f"    return len(acc) / sum(1.0 / v for v in acc) if acc else 0.0\n"
                )
                samples.append(
                    CalibrationSample(
                        sample_id=sample_id,
                        source=src.name,
                        modality="text",
                        text=text,
                        metadata={"synthetic": True},
                    )
                )
            elif "tool" in src.name or "agent" in src.name:
                text = (
                    f'{{"tool": "query_telemetry", "arguments": {{"host": "node-{j}", '
                    f'"window_sec": {60 * (1 + j % 5)}, "metric": "vram_mib"}}}} -> '
                    f'{{"status": "ok", "peak_mib": {8400 + (sample_seed % 2400)}}}'
                )
                samples.append(
                    CalibrationSample(
                        sample_id=sample_id,
                        source=src.name,
                        modality="text",
                        text=text,
                        metadata={"synthetic": True},
                    )
                )
            else:
                text = (
                    f"Technical analysis note {sample_id}: In looped transformer architectures, "
                    f"shared core layers refine latent representations across three recurrent passes "
                    f"(p=0, p=1, p=2), where step {j} demonstrates distinct expert specialization "
                    f"with cross-pass residual gating factor {0.15 + (j % 7) * 0.05:.2f}."
                )
                samples.append(
                    CalibrationSample(
                        sample_id=sample_id,
                        source=src.name,
                        modality="text",
                        text=text,
                        metadata={"synthetic": True},
                    )
                )

    rng.shuffle(samples)
    return samples


def _extract_hf_text(row: dict[str, Any], field_name: str) -> str:
    val = row.get(field_name, "")
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts: list[str] = []
        for item in val:
            if isinstance(item, dict):
                role = item.get("from") or item.get("role") or ""
                content = item.get("value") or item.get("content") or ""
                parts.append(f"{role}: {content}".strip())
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(val)


def load_calibration_samples(
    recipe: CalibrationRecipe,
    *,
    offline_synthetic: bool = False,
    image_dir: Path | str | None = None,
    max_samples: int | None = None,
    decontaminator: NgramDecontaminator | None = None,
) -> tuple[list[CalibrationSample], DecontaminationReport]:
    """Load calibration samples from HF streaming datasets (or offline synthetic) and decontaminate."""
    if offline_synthetic:
        raw_samples = build_synthetic_calibration_samples(
            recipe, image_dir=image_dir, max_samples=max_samples
        )
    else:
        from datasets import load_dataset

        total = max_samples if max_samples is not None else recipe.num_samples
        raw_samples = []
        allocated = 0
        for s_idx, src in enumerate(recipe.sources):
            target_n = (
                total - allocated
                if s_idx == len(recipe.sources) - 1
                else max(1, round(total * src.weight))
            )
            allocated += target_n

            if src.modality == "vision" and src.fallback_synthetic_ui and image_dir is not None:
                # Guarantee reliable multimodal UI images even if external image URLs fail
                for j in range(target_n):
                    sid = f"{recipe.name}_{src.name}_{j:04d}"
                    img_p, prompt = generate_synthetic_ui_image(
                        Path(image_dir) / f"{sid}.png",
                        seed=recipe.seed * 10007 + s_idx * 997 + j,
                    )
                    raw_samples.append(
                        CalibrationSample(
                            sample_id=sid,
                            source=src.name,
                            modality="vision",
                            text=prompt,
                            image_path=str(img_p),
                            metadata={"dataset": "synthetic_ui_grounding"},
                        )
                    )
                continue

            ds = load_dataset(
                src.hf_dataset,
                src.hf_config,
                split=src.split,
                streaming=True,
            )
            collected = 0
            for row in ds:
                text = _extract_hf_text(row, src.text_field).strip()
                if len(text) < 40:
                    continue
                sid = f"{recipe.name}_{src.name}_{collected:04d}"
                raw_samples.append(
                    CalibrationSample(
                        sample_id=sid,
                        source=src.name,
                        modality=src.modality,
                        text=text[: recipe.seq_len * 6],
                        metadata={"dataset": src.hf_dataset, "split": src.split},
                    )
                )
                collected += 1
                if collected >= target_n:
                    break

    decontam = decontaminator or NgramDecontaminator(ngram_size=recipe.ngram_size)
    kept: list[CalibrationSample] = []
    removed_by_bench: dict[str, int] = {}

    for sample in raw_samples:
        hit = decontam.check_contamination(sample.text)
        if hit is not None:
            removed_by_bench[hit] = removed_by_bench.get(hit, 0) + 1
        else:
            kept.append(sample)

    report = DecontaminationReport(
        ngram_size=decontam.ngram_size,
        total_input_samples=len(raw_samples),
        retained_samples=len(kept),
        removed_samples=len(raw_samples) - len(kept),
        benchmark_reference_count=decontam._ref_count,
        indexed_ngrams=len(decontam._ngram_to_bench),
        removed_by_benchmark=removed_by_bench,
    )
    return kept, report


def save_calibration_shard(
    samples: list[CalibrationSample],
    report: DecontaminationReport,
    output_path: Path | str,
) -> dict[str, Any]:
    """Save a deterministic JSONL calibration shard and return its SHA-256 metadata."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(s.to_dict(), sort_keys=True) for s in samples]
    payload = "\n".join(lines) + ("\n" if lines else "")
    out.write_text(payload, encoding="utf-8")
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    meta = {
        "shard_path": str(out),
        "sha256": digest,
        "num_samples": len(samples),
        "vision_samples": sum(1 for s in samples if s.modality == "vision"),
        "text_samples": sum(1 for s in samples if s.modality == "text"),
        "decontamination": report.to_dict(),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta
