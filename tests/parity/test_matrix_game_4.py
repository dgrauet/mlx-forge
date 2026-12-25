"""Matrix-Game 4.0's three scene DiTs and its TAEHV codec."""

import json

import pytest

from mlx_forge.recipes import matrix_game_4_0 as mg4
from tests.parity._harness import FIXTURES, ComponentParity, cast_f32_to_bf16, check_parity
from tests.parity.test_matrix_game import complete_dit_upstream_keys

UP = "upstream/matrix-game-4-dit.json"


def scene_sanitizer(upstream_file: str):
    """sanitize_dit_key with the wrapper prefix detected from the file, as convert() does."""
    record = json.loads((FIXTURES / UP).read_text())[upstream_file]
    prefix = mg4.strip_checkpoint_prefix(record["keys"])
    return lambda key: mg4.sanitize_dit_key(key, prefix)


TABLE = [
    ComponentParity(
        "matrix-game-4.0",
        mg4.scene_component(scene),
        UP,
        f"{folder}/model.safetensors",
        "published/matrix-game-4.0-mlx.json",
        f"{mg4.scene_component(scene)}.safetensors",
        scene_sanitizer(f"{folder}/model.safetensors"),
        mg4.scene_component(scene),
        dtype_map=cast_f32_to_bf16,
        # Same Sequential -> named-Linear renames as Matrix-Game 3.0.
        complete_upstream_keys=complete_dit_upstream_keys,
    )
    for scene, folder in mg4.SCENES.items()
] + [
    # Both records hold all 128 keys: the Sequential indices must survive unchanged.
    ComponentParity(
        "matrix-game-4.0",
        "taehv",
        "upstream/matrix-game-4-taehv.json",
        mg4.TAEHV_FILE,
        "published/matrix-game-4.0-mlx.json",
        "taehv.safetensors",
        mg4.sanitize_taehv_key,
        "taehv",
    )
]


@pytest.mark.parametrize("spec", TABLE, ids=lambda s: s.component)
def test_parity(spec):
    check_parity(spec)
