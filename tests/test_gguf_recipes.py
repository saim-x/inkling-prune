"""Tests for LA-GGUF tensor-type regex recipes, sanity checks, launcher, telemetry, and model cards."""

from __future__ import annotations

from pathlib import Path

import yaml

from inkling_prune.gguf.convert import (
    build_convert_cmd,
    build_imatrix_cmd,
    build_quantize_cmd,
    load_gguf_recipes,
    match_tensor_quant_type,
)
from inkling_prune.gguf.sanity import assess_generated_text
from inkling_prune.publish.model_card import (
    ModelCardSpec,
    render_gguf_model_card,
    render_safetensors_model_card,
)
from inkling_prune.runtime.launcher import ServerLaunchConfig, build_llama_server_cmd
from inkling_prune.runtime.telemetry import HardwareTelemetrySampler

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_la_gguf_regex_allocation_matches_inkling2_tensors() -> None:
    recipes = load_gguf_recipes(REPO_ROOT / "configs/quant/la_gguf_recipes.yaml")
    assert {"Q8_0", "Q4_K_M", "IQ4_XS", "LA-Q4_Mix"}.issubset(recipes.keys())

    la_mix = recipes["LA-Q4_Mix"]
    assert match_tensor_quant_type("token_embd.weight", la_mix) == "Q6_K"
    assert match_tensor_quant_type("output.weight", la_mix) == "Q6_K"
    assert match_tensor_quant_type("blk.6.ffn_gate_inp.weight", la_mix) == "F32"
    assert match_tensor_quant_type("blk.6.ffn_gate_inp.bias", la_mix) == "F32"
    assert match_tensor_quant_type("blk.12.attn_q.weight", la_mix) == "Q6_K"

    # Prelude (0..5) and early coda (18..19) -> IQ4_XS
    for l_idx in (0, 5, 18, 19):
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_gate_exps.weight", la_mix) == "IQ4_XS"
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_down_exps.weight", la_mix) == "IQ4_XS"

    # Loop core (6..17, visited 3x) -> Q4_K / Q5_K
    for l_idx in (6, 10, 17):
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_gate_exps.weight", la_mix) == "Q4_K"
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_down_exps.weight", la_mix) == "Q5_K"

    # Final coda (20..23) -> Q5_K
    for l_idx in (20, 23):
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_gate_exps.weight", la_mix) == "Q5_K"
        assert match_tensor_quant_type(f"blk.{l_idx}.ffn_down_exps.weight", la_mix) == "Q5_K"

    q_cmd = build_quantize_cmd(
        "llama-quantize", "in.gguf", "out.gguf", la_mix, imatrix_path="im.gguf"
    )
    assert "--imatrix" in q_cmd
    assert "--tensor-type" in q_cmd
    assert "convert_hf_to_gguf.py" in " ".join(
        build_convert_cmd("convert_hf_to_gguf.py", "hf", "out.gguf")
    )
    assert "llama-imatrix" in build_imatrix_cmd("llama-imatrix", "m.gguf", "c.txt", "im.gguf")[0]


def test_gguf_sanity_catches_gibberish_and_passes_valid_code() -> None:
    good = assess_generated_text(
        "def is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % d != 0 for d in range(2, int(n**0.5) + 1))\n",
        expected_anchors=("def ", "is_prime", "return"),
    )
    assert good.passed, f"Unexpected failure: {good.reasons}"

    rep_loop = assess_generated_text("the the the the " * 30, expected_anchors=("def ",))
    assert not rep_loop.passed

    nan_out = assess_generated_text("Output: nan nan \ufffd broken", expected_anchors=())
    assert not nan_out.passed


def test_launcher_telemetry_and_model_card_yaml() -> None:
    cmd = build_llama_server_cmd(
        ServerLaunchConfig(
            llama_server_bin=Path("llama-server"),
            model_gguf=Path("model.gguf"),
            mmproj_gguf=Path("mmproj-F16.gguf"),
            draft_gguf=Path("dspark.gguf"),
            draft_max=3,
        )
    )
    joined = " ".join(cmd)
    assert "-ngl 99" in joined
    assert "--cache-ram 0" in joined
    assert "--cache-type-k q8_0" in joined
    assert "--mmproj" in joined
    assert "--model-draft" in joined
    assert "--spec-type draft-dspark" in joined
    assert "--spec-draft-n-max 3" in joined

    sampler = HardwareTelemetrySampler(interval_s=0.05)
    sampler.start()
    summary = sampler.stop()
    assert summary.sample_count >= 2
    assert summary.peak_host_process_rss_mib > 0.0

    spec = ModelCardSpec(
        repo_id="saimcodes/Inkling-2-Mini-LA-REAP-64E",
        linked_repo_id="saimcodes/Inkling-2-Mini-LA-REAP-64E-GGUF",
        variant_name="Inkling-2-Mini-LA-REAP-64E",
        experts_per_layer=64,
        total_params_b=14.17,
    )
    for card in (render_safetensors_model_card(spec), render_gguf_model_card(spec)):
        parts = card.split("---")
        fm = yaml.safe_load(parts[1])
        assert fm["base_model"] == "thinkingmachines/Inkling-2-Mini"
        assert fm["license"] == "apache-2.0"
        assert fm["pipeline_tag"] == "image-text-to-text"
