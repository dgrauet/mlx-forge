import pytest

from mlx_forge.recipes import ernie_image as ernie
from mlx_forge.recipes import ernie_image_pe as pe
from tests.parity._harness import ComponentParity, check_parity

UPSTREAM_FILES: dict[str, str | tuple[str, ...]] = {
    "transformer": tuple(f for f in ernie.TRANSFORMER_FILES if f.endswith(".safetensors")),
    "text_encoder": "text_encoder/model.safetensors",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}


def text_path_keys(keys: list[str]) -> list[str]:
    """The recipe's own filter: the vision tower and its projector are not converted."""
    return list(ernie._filter_text_encoder_keys(dict.fromkeys(keys)))


def untied_keys(keys: list[str]) -> list[str]:
    """Mirrors the filter written inline in ernie_image_pe.convert(): no tied lm_head."""
    return [k for k in keys if k != "lm_head.weight"]


TABLE = [
    ComponentParity(
        f"ernie-image-{variant}",
        component,
        f"upstream/ernie-image-{variant}.json",
        UPSTREAM_FILES[component],
        f"published/ernie-image-{variant}-mlx.json",
        f"{component}.safetensors",
        ernie.SANITIZERS[component],
        ernie.COMPONENT_PREFIX[component],
        select_keys=text_path_keys if component == "text_encoder" else None,
    )
    for variant in ("sft", "turbo")
    for component in ernie.COMPONENTS
] + [
    # Converted from the Turbo repo (ernie_image_pe.REPO_SOURCE).
    ComponentParity(
        "ernie-image-pe",
        "pe",
        "upstream/ernie-image-turbo.json",
        "pe/model.safetensors",
        "published/ernie-image-pe-mlx.json",
        "pe.safetensors",
        pe.SANITIZERS["pe"],
        "pe",
        select_keys=untied_keys,
    )
]


@pytest.mark.parametrize("spec", TABLE, ids=lambda s: f"{s.recipe}-{s.component}")
def test_parity(spec):
    check_parity(spec)
