import json
from dataclasses import replace

import mlx.core as mx
import pytest

from mlx_forge.convert import classify_keys, load_safetensors
from mlx_forge.recipes import ltx_23
from tests.parity._harness import (
    FIXTURES,
    MX_DTYPES,
    ComponentParity,
    check_parity,
    dtype_name,
    sibling_completer,
)

UP = "upstream/ltx-2.3.json"
PUB = "published/ltx-2.3-mlx.json"
UPSTREAM = json.loads((FIXTURES / UP).read_text())
PUBLISHED = json.loads((FIXTURES / PUB).read_text())

UPSCALERS = {
    ltx_23.SPATIAL_UPSCALER_COMPONENT[s]: f for s, f in ltx_23.SPATIAL_UPSCALER_FILES.items()
} | {ltx_23.TEMPORAL_UPSCALER_COMPONENT[s]: f for s, f in ltx_23.TEMPORAL_UPSCALER_FILES.items()}


def component_parity(variant: str, component: str) -> ComponentParity:
    """One of the components a monolithic LTX-2.3 checkpoint is split into."""

    def select(keys: list[str]) -> list[str]:
        return classify_keys(dict.fromkeys(keys, mx.array(0)), ltx_23.classify_key)[component]

    is_transformer = component == "transformer"
    return ComponentParity(
        f"ltx-2.3-{variant}",
        component,
        UP,
        f"ltx-2.3-22b-{variant}.safetensors",
        PUB,
        ltx_23.VARIANT_FILENAMES[variant] if is_transformer else f"{component}.safetensors",
        ltx_23.SANITIZERS[component],
        ltx_23.COMPONENT_PREFIX[component],
        select_keys=select,
        # Only the transformer renames `.net.2.`; the connector keeps the index.
        complete_upstream_keys=sibling_completer(
            (".ff.net.0.proj.", ".ff.net.2."), (".audio_ff.net.0.proj.", ".audio_ff.net.2.")
        )
        if is_transformer
        else None,
    )


def tiny_weights(file: str) -> dict[str, mx.array]:
    """One-element tensors carrying the names and dtypes of an upstream record."""
    by_pattern = UPSTREAM[file]["dtypes_by_pattern"]
    out = {}
    for key in UPSTREAM[file]["keys"]:
        pattern = ".".join("*" if seg.isdigit() else seg for seg in key.split("."))
        (name,) = by_pattern[pattern]
        out[key] = mx.zeros((1,), dtype=MX_DTYPES[name])
    return out


VARIANT_TABLE = [component_parity(variant, "transformer") for variant in ltx_23.VARIANT_FILENAMES]
SHARED_TABLE = [
    component_parity("distilled", component)
    for component in ltx_23.COMPONENTS
    if component not in ("transformer", "vae_decoder", "vae_encoder")
]


@pytest.mark.parametrize("spec", VARIANT_TABLE + SHARED_TABLE, ids=lambda s: s.published_file)
def test_parity(spec):
    check_parity(spec)


@pytest.mark.parametrize("component", ["vae_decoder", "vae_encoder"])
def test_vae_parity_with_the_shared_statistics(component, tmp_path):
    """The statistics are appended to both VAE files by the real process_shared_stats."""
    spec = component_parity("distilled", component)
    assert isinstance(spec.upstream_file, str)
    weights = tiny_weights(spec.upstream_file)
    stats = classify_keys(weights, ltx_23.classify_key)["vae_shared_stats"]
    ltx_23.process_shared_stats(weights, stats, tmp_path)

    written = load_safetensors(tmp_path / f"{component}.safetensors")
    check_parity(replace(spec, added_tensors={k: dtype_name(v.dtype) for k, v in written.items()}))


@pytest.mark.parametrize("component", UPSCALERS)
def test_upscaler_parity(component, tmp_path):
    """convert_upscaler names the keys itself, so it runs here on one-element tensors."""
    file = UPSCALERS[component]
    weights = tiny_weights(file)
    source = tmp_path / "upscaler.safetensors"
    mx.save_safetensors(str(source), weights)
    ltx_23.convert_upscaler(str(source), tmp_path, component)

    emitted = load_safetensors(tmp_path / f"{component}.safetensors")
    published = PUBLISHED[f"{component}.safetensors"]
    assert set(emitted) == set(published["keys"])
    # It stores every tensor in its upstream dtype, so the full histograms are equal.
    assert {k: v.dtype for k, v in emitted.items()} == {
        f"{component}.{k}": v.dtype for k, v in weights.items()
    }
    assert UPSTREAM[file]["dtypes"] == published["dtypes"]
    assert UPSTREAM[file]["tensor_count"] == published["tensor_count"]


@pytest.mark.parametrize("file", ltx_23.LORA_FILES.values())
def test_loras_are_upstream_files_copied_as_is(file):
    upstream = {k: v for k, v in UPSTREAM[file].items() if k != "dtypes_by_pattern"}
    assert upstream == PUBLISHED[file]
