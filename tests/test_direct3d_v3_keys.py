"""Tests for the Direct3D-V3 recipe: keys, tensor counts, quantization scope, end to end.

Upstream key names come from tests/fixtures/upstream/direct3d-v3*.json,
harvested from the real safetensors headers of both releases
(scripts/harvest_keys.py). The end-to-end tests run on a tiny synthetic
checkpoint whose key set is itself checked against those fixtures, so the
synthetic model cannot drift from upstream's naming.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_forge.convert import load_safetensors
from mlx_forge.recipes import direct3d_v3 as d3

FIXTURES = Path(__file__).parent / "fixtures" / "upstream"
FIXTURE_FILES = {"1.0": "direct3d-v3.json", "1.1": "direct3d-v3-1.1.json"}

# The `denoiser` block of each release's shape_transformers_512/config.json.
UPSTREAM_DENOISER = {
    "1.0": {"depth": 17, "decoder_hidden_size": 8},
    "1.1": {"depth": 22, "decoder_hidden_size": 4},
}
for _cfg in UPSTREAM_DENOISER.values():
    _cfg.update(
        in_channels=1,
        hidden_size=1536,
        context_dim=5120,
        num_heads=16,
        patch_size=8,
        num_decoder_blocks=2,
    )

# Small enough to convert in milliseconds, wide enough for group_size 64.
TINY_DENOISER = {
    "in_channels": 1,
    "hidden_size": 64,
    "context_dim": 128,
    "depth": 5,
    "num_heads": 4,
    "patch_size": 2,
    "decoder_hidden_size": 8,
    "num_decoder_blocks": 2,
    "qk_norm": True,
    "qkv_bias": False,
    "window_size": 32,
    "shift_window": 16,
    "time_factor": 1000,
}


def sparse_dit_shapes(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Parameter names and shapes of upstream's SparseDiT for a `denoiser` config."""
    h, ctx, depth = cfg["hidden_size"], cfg["context_dim"], cfg["depth"]
    head_dim = h // cfg["num_heads"]
    c = cfg["decoder_hidden_size"]
    patch_values = cfg["in_channels"] * cfg["patch_size"] ** 3
    out: dict[str, tuple[int, ...]] = {}

    def linear(name: str, n_out: int, n_in: int, bias: bool = True) -> None:
        out[f"{name}.weight"] = (n_out, n_in)
        if bias:
            out[f"{name}.bias"] = (n_out,)

    def norm(name: str, dim: int) -> None:
        out[f"{name}.weight"] = (dim,)
        out[f"{name}.bias"] = (dim,)

    def attention(name: str, kdim: int) -> None:
        linear(f"{name}.to_q", h, h, bias=False)
        linear(f"{name}.to_k", h, kdim, bias=False)
        linear(f"{name}.to_v", h, kdim, bias=False)
        linear(f"{name}.out_proj", h, h)
        out[f"{name}.q_norm.weight"] = (head_dim,)
        out[f"{name}.k_norm.weight"] = (head_dim,)

    linear("x_embedder", h, patch_values)
    linear("t_embedder.mlp.0", h * 4, h)
    linear("t_embedder.mlp.2", h, h * 4)
    for i in range(depth):
        b = f"blocks.{i}"
        for n in ("norm1", "norm2", "norm3"):
            norm(f"{b}.{n}", h)
        attention(f"{b}.attn1", h)
        attention(f"{b}.attn2", ctx)
        linear(f"{b}.mlp.fc1", h * 4, h)
        linear(f"{b}.mlp.fc2", h, h * 4)
        linear(f"{b}.adaLN_modulation.1", 6 * h, h)
        if i > depth // 2:
            norm(f"{b}.skip_norm", h)
            linear(f"{b}.skip_linear", h, 2 * h)
    linear("decoder.input_proj", c, cfg["in_channels"])
    for i in range(cfg["num_decoder_blocks"]):
        b = f"decoder.res_blocks.{i}"
        norm(f"{b}.norm1", c)
        norm(f"{b}.norm2", c)
        linear(f"{b}.compact_proj", h, patch_values * c)
        linear(f"{b}.compact_unproj", patch_values * c, h)
        attention(f"{b}.attn1", h)
        linear(f"{b}.mlp.fc1", c * 4, c)
        linear(f"{b}.mlp.fc2", c, c * 4)
        linear(f"{b}.adaLN_modulation.1", patch_values * 6 * c, h)
    linear("decoder.final_layer.linear", cfg["in_channels"], c)
    return out


def _reduced(keys) -> list[str]:
    """The harvest script's index reduction: keep keys whose indices are all 0 or 1."""
    return sorted(k for k in keys if all(int(s) <= 1 for s in k.split(".") if s.isdigit()))


@pytest.fixture(scope="module", params=sorted(FIXTURE_FILES))
def release(request) -> tuple[str, dict]:
    return request.param, json.loads((FIXTURES / FIXTURE_FILES[request.param]).read_text())


class TestUpstreamKeys:
    def test_fixture_covers_the_three_stages(self, release):
        _, fixture = release
        assert sorted(fixture) == sorted(d3.WEIGHT_FILES)

    def test_stages_share_one_key_set_and_are_fp32(self, release):
        _, fixture = release
        records = list(fixture.values())
        assert all(r["keys"] == records[0]["keys"] for r in records)
        assert all(set(r["dtypes"]) == {"F32"} for r in records)

    def test_expected_tensor_count_matches_upstream_headers(self, release):
        variant, fixture = release
        expected = d3.expected_tensor_count(UPSTREAM_DENOISER[variant])
        assert {r["tensor_count"] for r in fixture.values()} == {expected}

    def test_synthetic_model_names_match_upstream(self, release):
        """The generator the end-to-end tests rely on reproduces upstream's names."""
        variant, fixture = release
        shapes = sparse_dit_shapes(UPSTREAM_DENOISER[variant])
        record = fixture["shape_transformers_512/model.safetensors"]
        assert len(shapes) == record["tensor_count"]
        # depth 17 / 22 put no skip connection on blocks 0-1, and the reduction
        # keeps only those, so compare on the reduced sets.
        assert _reduced(shapes) == record["keys"]

    def test_keys_kept_verbatim(self, release):
        _, fixture = release
        for key in fixture["shape_transformers_512/model.safetensors"]["keys"]:
            assert d3.sanitize_key(key) == key

    def test_synthetic_count_matches_formula(self):
        for cfg in (*UPSTREAM_DENOISER.values(), TINY_DENOISER):
            assert len(sparse_dit_shapes(cfg)) == d3.expected_tensor_count(cfg)


class TestShouldQuantize:
    def _picked(self, cfg: dict) -> set[str]:
        return {
            name
            for name, shape in sparse_dit_shapes(cfg).items()
            if d3.should_quantize(f"shape_transformers_512.{name}", mx.zeros((2,) * len(shape)))
        }

    def test_exactly_the_block_linears(self):
        depth = TINY_DENOISER["depth"]
        expected = {
            f"blocks.{i}.{attn}.{p}.weight"
            for i in range(depth)
            for attn in ("attn1", "attn2")
            for p in ("to_q", "to_k", "to_v", "out_proj")
        }
        expected |= {f"blocks.{i}.mlp.{fc}.weight" for i in range(depth) for fc in ("fc1", "fc2")}
        expected |= {f"blocks.{i}.skip_linear.weight" for i in range(depth // 2 + 1, depth)}
        assert self._picked(TINY_DENOISER) == expected

    @pytest.mark.parametrize(
        "bare",
        [
            "x_embedder.weight",
            "t_embedder.mlp.0.weight",
            "blocks.0.adaLN_modulation.1.weight",
            # "res_blocks" contains "blocks": the decoder must not ride along.
            "decoder.res_blocks.0.attn1.to_q.weight",
            "decoder.res_blocks.0.compact_proj.weight",
            "decoder.final_layer.linear.weight",
        ],
    )
    def test_sensitive_layers_kept(self, bare):
        assert not d3.should_quantize(f"shape_transformers_1536.{bare}", mx.zeros((64, 64)))

    def test_vectors_kept(self):
        assert not d3.should_quantize("shape_transformers_512.blocks.0.norm1.weight", mx.zeros(64))
        assert not d3.should_quantize("shape_transformers_512.blocks.0.mlp.fc1.bias", mx.zeros(64))

    def test_dry_run_parameter_table_matches_upstream_shapes(self):
        for variant, (total_m, block_linear_m) in d3._STAGE_PARAMS_M.items():
            shapes = sparse_dit_shapes(UPSTREAM_DENOISER[variant])
            size = {k: 1 for k in shapes}
            for name, shape in shapes.items():
                for dim in shape:
                    size[name] *= dim
            picked = self._picked(UPSTREAM_DENOISER[variant])
            assert round(sum(size.values()) / 1e6) == total_m
            assert round(sum(size[k] for k in picked) / 1e6) == block_linear_m


class TestConfig:
    def test_first_release_defaults_to_float16(self):
        # Its model_index.json has no inference_dtype; upstream falls back to float16.
        assert d3.inference_dtype_name({"_class_name": "Direct3DV3Pipeline"}) == "float16"

    def test_declared_dtype_wins(self):
        assert d3.inference_dtype_name({"inference_dtype": "bfloat16"}) == "bfloat16"

    def test_unknown_dtype_refused(self):
        with pytest.raises(SystemExit, match="inference_dtype"):
            d3.inference_dtype_name({"inference_dtype": "float64"})

    def test_stage_table(self):
        stages = {r: {"resolution": r, "denoiser": TINY_DENOISER} for r in d3.RESOLUTIONS}
        index = {"_class_name": "Direct3DV3Pipeline", "image_encoder": "facebook/some-dino"}
        cfg = d3.build_config(index, stages, variant="1.0", source=d3.REPO_ID)
        assert list(cfg["stages"]) == ["512", "1024", "1536"]
        assert cfg["stages"]["1024"]["component"] == "shape_transformers_1024"
        assert cfg["stages"]["1024"]["denoiser"] == TINY_DENOISER
        assert cfg["image_encoder"] == "facebook/some-dino"
        assert cfg["image_encoder_feature_layers"] == [4, 8, 16, 32]
        assert cfg["inference_dtype"] == "float16"

    def test_mismatched_stage_config_refused(self):
        stages = {r: {"resolution": 512} for r in d3.RESOLUTIONS}
        with pytest.raises(SystemExit, match="expected 1024"):
            d3.build_config({}, stages, variant="1.0", source=d3.REPO_ID)


class TestMetadata:
    def test_mit_with_the_notice_as_a_pipeline_file(self):
        assert d3.METADATA.license == "mit"
        assert d3.METADATA.license_file is None
        assert d3.LICENSE_FILE == "LICENSE"

    def test_first_release_carries_no_variant(self):
        fields = d3.variant_metadata("1.0").as_split_fields()
        assert fields["source"] == "wushuang98/Direct3D-V3"
        assert "variant" not in fields

    def test_retrain_names_its_own_repo(self):
        fields = d3.variant_metadata("1.1").as_split_fields()
        assert fields["source"] == "wushuang98/Direct3D-V3-1.1"
        assert fields["variant"] == "1.1"
        assert fields["source"] in d3.METADATA.known_sources


# ---------------------------------------------------------------------------
# End to end on a tiny synthetic checkpoint
# ---------------------------------------------------------------------------


def _write_source(root: Path, *, release: str = "1.0", inference_dtype: str | None = None) -> Path:
    """A local copy of the upstream layout holding tiny FP32 denoisers.

    Only the widths are shrunk: the depth is the release's own, because it is
    part of what tells a 1.0 copy from a 1.1 one.
    """
    denoiser = {**TINY_DENOISER, "depth": UPSTREAM_DENOISER[release]["depth"]}
    if inference_dtype is None and release == "1.1":
        inference_dtype = "bfloat16"
    index: dict = {"_class_name": "Direct3DV3Pipeline", "image_encoder": "facebook/some-dino"}
    for resolution in d3.RESOLUTIONS:
        component = d3.stage_component(resolution)
        index[component] = component
        folder = root / component
        folder.mkdir(parents=True)
        stage = {
            "resolution": resolution,
            "mc_threshold": 0.0,
            "image_size": resolution,
            "denoiser": denoiser,
            "sampling": {"steps": 15, "guidance_scale": 4.0},
        }
        (folder / "config.json").write_text(json.dumps(stage))
        weights = {
            name: mx.random.normal(shape) for name, shape in sparse_dit_shapes(denoiser).items()
        }
        mx.save_safetensors(str(folder / "model.safetensors"), weights)
    if inference_dtype:
        index["inference_dtype"] = inference_dtype
    (root / "model_index.json").write_text(json.dumps(index))
    (root / "LICENSE").write_text("MIT License\n")
    return root


def _convert(source: Path, output: Path, *extra: str) -> None:
    parser = argparse.ArgumentParser()
    d3.add_convert_args(parser)
    d3.convert(parser.parse_args(["--source", str(source), "--output", str(output), *extra]))


def _validate(output: Path) -> int:
    try:
        d3.validate(argparse.Namespace(model_dir=str(output)))
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """write_split_model may look the upstream revision up; keep the suite offline."""
    from mlx_forge import convert as convert_mod

    monkeypatch.setattr(convert_mod, "_upstream_revision", lambda _repo: None)


class TestEndToEnd:
    def test_convert_then_validate(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "direct3d-v3-mlx"
        _convert(source, out)

        assert _validate(out) == 0
        weights = load_safetensors(out / "shape_transformers_1024.safetensors")
        assert all(k.startswith("shape_transformers_1024.") for k in weights)
        assert {v.dtype for v in weights.values()} == {mx.float16}

        original = load_safetensors(source / "shape_transformers_1024" / "model.safetensors")
        name = "blocks.12.skip_linear.weight"
        converted = weights[f"shape_transformers_1024.{name}"]
        assert mx.array_equal(converted, original[name].astype(mx.float16))

        manifest = json.loads((out / "split_model.json").read_text())
        assert manifest["recipe"] == "direct3d-v3"
        assert manifest["components"] == d3.COMPONENTS
        assert manifest["quantized"] is False
        assert (out / "LICENSE").read_text() == "MIT License\n"
        assert (
            json.loads((out / "shape_transformers_512_config.json").read_text())["resolution"]
            == 512
        )
        assert json.loads((out / "model_index.json").read_text())["image_encoder"]

    def test_declared_bfloat16_is_honoured(self, tmp_path):
        source = _write_source(tmp_path / "src", release="1.1")
        out = tmp_path / "direct3d-v3-1.1-mlx"
        _convert(source, out, "--variant", "1.1")

        assert _validate(out) == 0
        weights = load_safetensors(out / "shape_transformers_512.safetensors")
        assert {v.dtype for v in weights.values()} == {mx.bfloat16}
        manifest = json.loads((out / "split_model.json").read_text())
        assert manifest["variant"] == "1.1"
        assert manifest["source"] == "wushuang98/Direct3D-V3-1.1"

    @pytest.mark.parametrize(
        ("release", "flags", "hint"),
        [
            ("1.1", [], "--variant 1.1"),
            ("1.0", ["--variant", "1.1"], "--variant 1.0"),
        ],
    )
    def test_source_of_the_other_release_is_refused(self, tmp_path, release, flags, hint):
        """The label comes from --variant, so a mismatched copy would be mislabelled."""
        source = _write_source(tmp_path / "src", release=release)
        out = tmp_path / "out"
        with pytest.raises(SystemExit, match=hint):
            _convert(source, out, *flags)
        assert not list(out.glob("*"))

    def test_source_with_the_other_release_dtype_is_refused(self, tmp_path):
        """Right depth, wrong dtype: not what the release declares it runs in."""
        source = _write_source(tmp_path / "src", inference_dtype="bfloat16")
        with pytest.raises(SystemExit, match="inference_dtype"):
            _convert(source, tmp_path / "out")

    def test_source_with_one_stage_of_the_other_release_is_refused(self, tmp_path):
        source = _write_source(tmp_path / "src")
        path = source / "shape_transformers_1536" / "config.json"
        stage = json.loads(path.read_text())
        stage["denoiser"]["depth"] = UPSTREAM_DENOISER["1.1"]["depth"]
        path.write_text(json.dumps(stage))
        with pytest.raises(SystemExit, match="shape_transformers_1536"):
            _convert(source, tmp_path / "out")

    def test_validate_catches_a_mislabelled_pack(self, tmp_path):
        """Packs converted before the source check existed may carry the wrong label."""
        source = _write_source(tmp_path / "src", release="1.1")
        out = tmp_path / "direct3d-v3-mlx"
        _convert(source, out, "--variant", "1.1")
        path = out / "config.json"
        config = json.loads(path.read_text())
        config.update(version="1.0", source="wushuang98/Direct3D-V3")
        path.write_text(json.dumps(config))
        assert _validate(out) == 1

    def test_quantized_pack_validates(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "direct3d-v3-mlx-q8"
        _convert(source, out, "--quantize", "--bits", "8")

        assert _validate(out) == 0
        weights = load_safetensors(out / "shape_transformers_512.safetensors")
        prefix = "shape_transformers_512."
        assert f"{prefix}blocks.0.attn1.to_q.scales" in weights
        assert not any(k.endswith(".scales") for k in weights if ".decoder." in k)
        assert weights[f"{prefix}decoder.res_blocks.0.attn1.to_q.weight"].dtype == mx.float16
        assert json.loads((out / "split_model.json").read_text())["quantization_bits"] == 8

    def test_validate_catches_a_missing_block(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "direct3d-v3-mlx"
        _convert(source, out)
        path = out / "shape_transformers_1536.safetensors"
        weights = {k: v for k, v in load_safetensors(path).items() if ".blocks.4." not in k}
        mx.save_safetensors(str(path), weights)
        assert _validate(out) == 1

    def test_validate_catches_a_wrong_dtype(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "direct3d-v3-mlx"
        _convert(source, out)
        path = out / "shape_transformers_512.safetensors"
        weights = {k: v.astype(mx.float32) for k, v in load_safetensors(path).items()}
        mx.save_safetensors(str(path), weights)
        assert _validate(out) == 1

    def test_dry_run_writes_nothing(self, tmp_path, capsys):
        out = tmp_path / "direct3d-v3-mlx"
        parser = argparse.ArgumentParser()
        d3.add_convert_args(parser)
        d3.convert(parser.parse_args(["--output", str(out), "--dry-run", "--quantize"]))
        assert not out.exists()
        printed = capsys.readouterr().out
        assert "shape_transformers_1536.safetensors" in printed
        assert "int8" in printed
