import pytest

from mlx_forge.recipes import direct3d_v3 as d3
from tests.parity._harness import ComponentParity, cast_all_to, check_parity, dtype_name

UPSTREAM = {"1.0": "upstream/direct3d-v3.json", "1.1": "upstream/direct3d-v3-1.1.json"}
PUBLISHED = {
    "1.0": "published/direct3d-v3-mlx.json",
    "1.1": "published/direct3d-v3-1.1-mlx.json",
}
# `inference_dtype` as each upstream model_index.json declares it; absent in 1.0, where
# the recipe falls back to upstream's own default. It decides the stored dtype.
MODEL_INDEX: dict[str, dict] = {"1.0": {}, "1.1": {"inference_dtype": "bfloat16"}}


def stored_dtype(variant: str) -> str:
    return dtype_name(d3.INFERENCE_DTYPES[d3.inference_dtype_name(MODEL_INDEX[variant])])


TABLE = [
    ComponentParity(
        f"direct3d-v3-{variant}",
        component,
        UPSTREAM[variant],
        f"{component}/model.safetensors",
        PUBLISHED[variant],
        f"{component}.safetensors",
        d3.sanitize_key,
        component,
        cast_all_to(stored_dtype(variant)),
    )
    for variant in d3.VARIANTS
    for component in d3.COMPONENTS
]


@pytest.mark.parametrize("spec", TABLE, ids=lambda s: f"{s.recipe}-{s.component}")
def test_parity(spec):
    check_parity(spec)
