import json
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_forge.convert import classify_keys
from mlx_forge.recipes import ltx_25
from mlx_forge.recipes import ltx_25_text_encoder as te
from tests.parity._harness import FIXTURES, ComponentParity, check_parity, sibling_completer

UP = "ltx_25_keys.json"
PUB = "published/ltx-2.5-mlx.json"


def component_parity(source: ltx_25.SourceFile, component: str) -> ComponentParity:
    """One output component of one SOURCE_FILES entry, routed as convert() routes it."""

    def select(keys: list[str]) -> list[str]:
        assert source.classify is not None
        by_component = classify_keys(dict.fromkeys(keys, mx.array(0)), source.classify)
        # Gives the encoder its copy of the decoder's per_channel_statistics.
        ltx_25._share_video_vae_statistics(by_component, source.components)
        return by_component[component]

    is_transformer = component == "transformer"
    return ComponentParity(
        "ltx-2.5",
        component,
        UP,
        source.path,
        PUB,
        ltx_25.VARIANT_FILENAMES[ltx_25._TRANSFORMER_VARIANT_BY_PATH[source.path]]
        if is_transformer
        else f"{component}.safetensors",
        ltx_25.SANITIZERS[component],
        component,
        select_keys=select,
        # Only the transformer renames `.net.2.`; the connector keeps the index.
        complete_upstream_keys=sibling_completer(
            (".ff.net.0.proj.", ".ff.net.2."), (".audio_ff.net.0.proj.", ".audio_ff.net.2.")
        )
        if is_transformer
        else None,
    )


# The connector appears twice: both transformer files hold a copy, the pack ships one.
TABLE = [
    component_parity(source, component)
    for source in ltx_25.SOURCE_FILES
    if source.classify is not None
    for component in source.components
] + [
    ComponentParity(
        "ltx-2.5",
        "text_encoder",
        UP,
        te.TEXT_ENCODER_FILE,
        PUB,
        "text_encoder.safetensors",
        te.sanitize_text_encoder_key,
        "text_encoder",
        # The five U8 assets become files, not weights.
        select_keys=lambda keys: [
            k for k in keys if te.classify_text_encoder_key(k) == "text_encoder"
        ],
    )
]


@pytest.mark.parametrize(
    "spec", TABLE, ids=lambda s: f"{Path(s.upstream_file).stem}-{s.published_file}"
)
def test_parity(spec):
    check_parity(spec)


@pytest.mark.parametrize("path", ltx_25.LORA_FILES.values())
def test_loras_are_upstream_files_copied_as_is(path):
    upstream = json.loads((FIXTURES / UP).read_text())[path]
    published = json.loads((FIXTURES / PUB).read_text())[Path(path).name]
    assert {k: v for k, v in upstream.items() if k != "dtypes_by_pattern"} == published
