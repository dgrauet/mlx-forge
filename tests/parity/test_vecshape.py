from functools import partial

import mlx.core as mx
import pytest

from mlx_forge.recipes import vecshape as vs
from tests.parity._harness import MX_DTYPES, ComponentParity, check_parity, dtype_name


def stored_dtype(component: str, key: str, name: str) -> str:
    """The recipe's own per-key policy: DiT Linears in F16, its norms kept in F32."""
    target = vs._target_dtype(component, key, mx.zeros((1,), dtype=MX_DTYPES[name]))
    return name if target is None else dtype_name(target)


TABLE = [
    ComponentParity(
        "vecshape",
        component,
        "upstream/vecshape.json",
        f"{component}/model.safetensors",
        "published/vecshape-mlx.json",
        f"{component}.safetensors",
        vs.sanitize_key,
        component,
        key_dtype=partial(stored_dtype, component),
    )
    for component in vs.COMPONENTS
]


@pytest.mark.parametrize("spec", TABLE, ids=lambda s: s.component)
def test_parity(spec):
    check_parity(spec)
