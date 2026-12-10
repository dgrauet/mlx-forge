"""Hunyuan3D-2.1 paint config.json describes the model that was converted.

The recipe wrote `attention_head_dim: 8` for `paint_unet`, which is not the
upstream UNet: `tencent/Hunyuan3D-2.1`'s
`hunyuan3d-paintpbr-v2-1/unet/config.json` has `[5, 10, 20, 20]` (diffusers
reads the field as the number of heads per block).
"""

import json
from types import SimpleNamespace

import mlx_forge.convert as convert
from mlx_forge.recipes.hunyuan3d_21 import _write_paint_config


def test_paint_unet_attention_head_dim_matches_upstream(tmp_path, monkeypatch):
    # Licence fetching is network-bound and orthogonal here.
    monkeypatch.setattr(convert, "ensure_license_file", lambda *a, **k: [])
    args = SimpleNamespace(stage="paint", quantize=False, bits=8, group_size=64)

    _write_paint_config(tmp_path, args)

    paint_unet = json.loads((tmp_path / "config.json").read_text())["paint_unet"]
    assert paint_unet["attention_head_dim"] == [5, 10, 20, 20]
    # One head count per UNet block.
    assert len(paint_unet["attention_head_dim"]) == len(paint_unet["block_out_channels"])
