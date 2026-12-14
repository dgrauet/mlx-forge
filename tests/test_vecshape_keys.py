"""Tests for the VecShape recipe: keys, tensor counts, dtypes, quantization scope, end to end.

Upstream key names come from tests/fixtures/upstream/vecshape.json, harvested
from the real safetensors headers (scripts/harvest_keys.py). The end-to-end
tests run on a tiny synthetic checkpoint whose key set is itself checked
against that fixture, so the synthetic model cannot drift from upstream's
naming.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import pytest

from mlx_forge.convert import load_safetensors
from mlx_forge.recipes import vecshape as vs

FIXTURE = Path(__file__).parent / "fixtures" / "upstream" / "vecshape.json"

# Upstream's dit/config.json and the `architecture` block of vae_decoder/config.json.
UPSTREAM_DIT = {
    "latent_dim": 64,
    "width": 3072,
    "context_width": 1024,
    "heads": 24,
    "depth": 25,
    "mlp_ratio": 4,
}
UPSTREAM_VAE = {
    "latent_dim": 64,
    "width": 1536,
    "heads": 24,
    "depth": 20,
    "mlp_ratio": 4,
    "num_frequencies": 8,
}

# Small enough to convert in milliseconds, wide enough for group_size 64.
TINY_DIT = {
    "latent_dim": 8,
    "width": 64,
    "context_width": 128,
    "heads": 4,
    "depth": 5,
    "mlp_ratio": 4,
}
TINY_VAE = {
    "latent_dim": 8,
    "width": 64,
    "heads": 4,
    "depth": 3,
    "mlp_ratio": 4,
    "num_frequencies": 2,
}

Shapes = dict[str, tuple[int, ...]]


def _linear(out: Shapes, name: str, n_out: int, n_in: int, bias: bool = True) -> None:
    out[f"{name}.weight"] = (n_out, n_in)
    if bias:
        out[f"{name}.bias"] = (n_out,)


def _layer_norm(out: Shapes, name: str, dim: int) -> None:
    out[f"{name}.weight"] = (dim,)
    out[f"{name}.bias"] = (dim,)


def _mlp(out: Shapes, name: str, width: int, ratio: int) -> None:
    _linear(out, f"{name}.0", width * ratio, width)
    _linear(out, f"{name}.2", width, width * ratio)


def dit_shapes(cfg: dict) -> Shapes:
    """Parameter names and shapes of upstream's VecSetDiT for a dit/config.json."""
    w, ctx, depth, ratio = cfg["width"], cfg["context_width"], cfg["depth"], cfg["mlp_ratio"]
    head_dim = w // cfg["heads"]
    out: Shapes = {}

    def attention(name: str, kdim: int) -> None:
        _linear(out, f"{name}.query", w, w, bias=False)
        _linear(out, f"{name}.key", w, kdim, bias=False)
        _linear(out, f"{name}.value", w, kdim, bias=False)
        out[f"{name}.query_norm.weight"] = (head_dim,)  # RMSNorm: no bias
        out[f"{name}.key_norm.weight"] = (head_dim,)
        _linear(out, f"{name}.output", w, w)

    _linear(out, "x_embedder", w, cfg["latent_dim"])
    _mlp(out, "t_embedder.mlp", w, ratio)
    for i in range(depth):
        layer = f"layers.{i}"
        if i > depth // 2:
            _linear(out, f"{layer}.skip_linear", w, 2 * w)
            _layer_norm(out, f"{layer}.skip_norm", w)
        for n in ("norm0", "norm1", "norm2"):
            _layer_norm(out, f"{layer}.{n}", w)
        attention(f"{layer}.self_attn", w)
        attention(f"{layer}.cross_attn", ctx)
        _mlp(out, f"{layer}.ff", w, ratio)
    _layer_norm(out, "output_norm", w)
    _linear(out, "out_proj", cfg["latent_dim"], w)
    return out


def vae_decoder_shapes(cfg: dict) -> Shapes:
    """Parameter names and shapes of upstream's ShapeVAEDecoder for an `architecture` config."""
    w, ratio = cfg["width"], cfg["mlp_ratio"]
    head_dim = w // cfg["heads"]
    out: Shapes = {}

    _linear(out, "x_embedder", w, cfg["latent_dim"])
    for i in range(cfg["depth"]):
        block = f"transformer.{i}"
        _layer_norm(out, f"{block}.attention_norm", w)
        _linear(out, f"{block}.packed", 3 * w, w, bias=False)
        _layer_norm(out, f"{block}.query_norm", head_dim)
        _layer_norm(out, f"{block}.key_norm", head_dim)
        _linear(out, f"{block}.output", w, w)
        _layer_norm(out, f"{block}.ff_norm", w)
        _mlp(out, f"{block}.ff", w, ratio)
    _linear(out, "field.coordinate_input", w, 3 * (2 * cfg["num_frequencies"] + 1))
    _layer_norm(out, "field.coordinate_norm", w)
    _layer_norm(out, "field.norm0", w)
    _linear(out, "field.query", w, w, bias=False)
    _linear(out, "field.key_value", 2 * w, w, bias=False)
    _layer_norm(out, "field.query_norm", head_dim)
    _layer_norm(out, "field.key_norm", head_dim)
    _linear(out, "field.output", w, w)
    _layer_norm(out, "field.norm1", w)
    _mlp(out, "field.ff", w, ratio)
    _layer_norm(out, "field.outlayer.0", w)
    _linear(out, "field.outlayer.1", 1, w)
    return out


def _reduced(keys) -> list[str]:
    """The harvest script's index reduction: keep keys whose indices are all 0 or 1."""
    return sorted(k for k in keys if all(int(s) <= 1 for s in k.split(".") if s.isdigit()))


def _size(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text())


class TestUpstreamKeys:
    def test_fixture_covers_both_components(self, fixture):
        assert sorted(fixture) == sorted(vs.WEIGHT_FILES)
        assert all(set(record["dtypes"]) == {"F32"} for record in fixture.values())

    def test_tensor_counts_match_upstream_headers(self, fixture):
        assert fixture["dit/model.safetensors"]["tensor_count"] == vs.dit_tensor_count(UPSTREAM_DIT)
        assert fixture["vae_decoder/model.safetensors"][
            "tensor_count"
        ] == vs.vae_decoder_tensor_count(UPSTREAM_VAE)

    def test_synthetic_dit_names_match_upstream(self, fixture):
        """The generator the end-to-end tests rely on reproduces upstream's names."""
        shapes = dit_shapes(UPSTREAM_DIT)
        record = fixture["dit/model.safetensors"]
        assert len(shapes) == record["tensor_count"]
        # depth 25 puts no skip connection on layers 0-1, and the reduction
        # keeps only those, so compare on the reduced sets.
        assert _reduced(shapes) == record["keys"]

    def test_synthetic_vae_decoder_names_match_upstream(self, fixture):
        shapes = vae_decoder_shapes(UPSTREAM_VAE)
        record = fixture["vae_decoder/model.safetensors"]
        assert len(shapes) == record["tensor_count"]
        assert _reduced(shapes) == record["keys"]

    def test_keys_kept_verbatim(self, fixture):
        for record in fixture.values():
            for key in record["keys"]:
                assert vs.sanitize_key(key) == key

    def test_synthetic_counts_match_formulas(self):
        for cfg in (UPSTREAM_DIT, TINY_DIT):
            assert len(dit_shapes(cfg)) == vs.dit_tensor_count(cfg)
        for cfg in (UPSTREAM_VAE, TINY_VAE):
            assert len(vae_decoder_shapes(cfg)) == vs.vae_decoder_tensor_count(cfg)


class TestNormKeys:
    def test_dit_norms_are_exactly_the_norm_modules(self):
        shapes = dit_shapes(TINY_DIT)
        norms = {k for k in shapes if vs.is_norm_key(k)}
        depth = TINY_DIT["depth"]
        expected = {"output_norm.weight", "output_norm.bias"}
        for i in range(depth):
            for n in ("norm0", "norm1", "norm2"):
                expected |= {f"layers.{i}.{n}.weight", f"layers.{i}.{n}.bias"}
            for attn in ("self_attn", "cross_attn"):
                expected |= {f"layers.{i}.{attn}.{n}.weight" for n in ("query_norm", "key_norm")}
        for i in range(depth // 2 + 1, depth):
            expected |= {f"layers.{i}.skip_norm.weight", f"layers.{i}.skip_norm.bias"}
        assert norms == expected

    def test_no_upstream_dit_matrix_is_taken_for_a_norm(self):
        for name, shape in dit_shapes(UPSTREAM_DIT).items():
            if vs.is_norm_key(name):
                assert len(shape) == 1, name

    def test_linear_biases_are_not_norms(self):
        assert not vs.is_norm_key("layers.0.ff.0.bias")
        assert not vs.is_norm_key("layers.0.self_attn.output.bias")
        assert not vs.is_norm_key("x_embedder.bias")


class TestShouldQuantize:
    def _picked(self, cfg: dict) -> set[str]:
        return {
            name
            for name, shape in dit_shapes(cfg).items()
            if vs.should_quantize(f"dit.{name}", mx.zeros((2,) * len(shape)))
        }

    def test_exactly_the_layer_linears(self):
        depth = TINY_DIT["depth"]
        expected = {
            f"layers.{i}.{attn}.{p}.weight"
            for i in range(depth)
            for attn in ("self_attn", "cross_attn")
            for p in ("query", "key", "value", "output")
        }
        expected |= {f"layers.{i}.ff.{n}.weight" for i in range(depth) for n in (0, 2)}
        expected |= {f"layers.{i}.skip_linear.weight" for i in range(depth // 2 + 1, depth)}
        assert self._picked(TINY_DIT) == expected

    @pytest.mark.parametrize(
        "key",
        [
            "dit.x_embedder.weight",
            "dit.t_embedder.mlp.0.weight",
            "dit.out_proj.weight",
            "vae_decoder.transformer.0.packed.weight",
            "vae_decoder.transformer.0.ff.0.weight",
            "vae_decoder.field.key_value.weight",
            "vae_decoder.x_embedder.weight",
        ],
    )
    def test_sensitive_layers_kept(self, key):
        assert not vs.should_quantize(key, mx.zeros((64, 64)))

    def test_vectors_kept(self):
        assert not vs.should_quantize("dit.layers.0.norm0.weight", mx.zeros(64))
        assert not vs.should_quantize("dit.layers.0.ff.0.bias", mx.zeros(64))

    def test_dry_run_parameter_table_matches_upstream_shapes(self):
        dit = dit_shapes(UPSTREAM_DIT)
        picked = self._picked(UPSTREAM_DIT)
        assert round(sum(_size(s) for s in dit.values()) / 1e6) == vs._DIT_PARAMS_M
        assert round(sum(_size(dit[k]) for k in picked) / 1e6) == vs._DIT_QUANTIZED_PARAMS_M
        vae = vae_decoder_shapes(UPSTREAM_VAE)
        assert round(sum(_size(s) for s in vae.values()) / 1e6) == vs._VAE_DECODER_PARAMS_M


class TestConfig:
    def test_build_config(self):
        index = {
            "_class_name": "VecShapePipeline",
            "conditioning": {"model": "facebook/some-dino", "image_size": 518},
            "sampling": {"num_latents": 4096, "steps": 50},
        }
        vae = {"architecture": TINY_VAE, "latent_scale": 0.76, "latent_shift": 0.0}
        cfg = vs.build_config(index, TINY_DIT, vae, source=vs.REPO_ID)
        assert cfg["pipeline"] == "VecShapePipeline"
        assert cfg["components"] == ["dit", "vae_decoder"]
        assert cfg["image_encoder"] == "facebook/some-dino"
        assert cfg["conditioning"]["image_size"] == 518
        assert cfg["sampling"]["steps"] == 50
        assert cfg["dit"] == TINY_DIT
        assert cfg["vae_decoder"]["latent_scale"] == 0.76
        assert cfg["weight_dtypes"]["dit"] == {"linear": "float16", "norm": "float32"}
        assert cfg["weight_dtypes"]["vae_decoder"]["linear"] == "float32"
        assert cfg["autocast_dtype"] == "float16"


class TestMetadata:
    def test_mit_with_the_notice_as_a_pipeline_file(self):
        assert vs.METADATA.license == "mit"
        assert vs.METADATA.license_file is None
        assert vs.LICENSE_FILE == "LICENSE"

    def test_manifest_fields(self):
        fields = vs.METADATA.as_split_fields()
        assert fields["recipe"] == "vecshape"
        assert fields["source"] == "wushuang98/VecShape"
        assert "variant" not in fields


# ---------------------------------------------------------------------------
# End to end on a tiny synthetic checkpoint
# ---------------------------------------------------------------------------


def _write_source(root: Path) -> Path:
    """A local copy of the upstream layout holding tiny FP32 models."""
    index = {
        "_class_name": "VecShapePipeline",
        "dit": "dit",
        "vae_decoder": "vae_decoder",
        "conditioning": {"model": "facebook/some-dino", "image_size": 518},
        "sampling": {"num_latents": 16, "steps": 2, "guidance_scale": 5.0},
    }
    vae_config = {
        "architecture": TINY_VAE,
        "latent_scale": 0.76,
        "latent_shift": 0.0,
        "mesh": {"resolution": 32},
    }
    for component, config, shapes in (
        ("dit", TINY_DIT, dit_shapes(TINY_DIT)),
        ("vae_decoder", vae_config, vae_decoder_shapes(TINY_VAE)),
    ):
        folder = root / component
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps(config))
        weights = {name: mx.random.normal(shape) for name, shape in shapes.items()}
        mx.save_safetensors(str(folder / "model.safetensors"), weights)
    (root / "model_index.json").write_text(json.dumps(index))
    (root / "LICENSE").write_text("MIT License\n")
    return root


def _convert(source: Path, output: Path, *extra: str) -> None:
    parser = argparse.ArgumentParser()
    vs.add_convert_args(parser)
    vs.convert(parser.parse_args(["--source", str(source), "--output", str(output), *extra]))


def _validate(output: Path) -> int:
    try:
        vs.validate(argparse.Namespace(model_dir=str(output)))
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
        out = tmp_path / "vecshape-mlx"
        _convert(source, out)

        assert _validate(out) == 0
        dit = load_safetensors(out / "dit.safetensors")
        assert all(k.startswith("dit.") for k in dit)
        # Upstream's load-time cast: Linears to float16, norms left in float32.
        assert dit["dit.layers.0.ff.0.weight"].dtype == mx.float16
        assert dit["dit.layers.0.ff.0.bias"].dtype == mx.float16
        assert dit["dit.layers.0.norm0.weight"].dtype == mx.float32
        assert dit["dit.layers.0.self_attn.key_norm.weight"].dtype == mx.float32
        assert dit["dit.output_norm.bias"].dtype == mx.float32

        original = load_safetensors(source / "dit" / "model.safetensors")
        name = "layers.3.skip_linear.weight"
        assert mx.array_equal(dit[f"dit.{name}"], original[name].astype(mx.float16))
        name = "layers.3.skip_norm.weight"
        assert mx.array_equal(dit[f"dit.{name}"], original[name])

        vae = load_safetensors(out / "vae_decoder.safetensors")
        assert all(k.startswith("vae_decoder.") for k in vae)
        assert {v.dtype for v in vae.values()} == {mx.float32}
        original = load_safetensors(source / "vae_decoder" / "model.safetensors")
        name = "field.key_value.weight"
        assert mx.array_equal(vae[f"vae_decoder.{name}"], original[name])

        manifest = json.loads((out / "split_model.json").read_text())
        assert manifest["recipe"] == "vecshape"
        assert manifest["components"] == vs.COMPONENTS
        assert manifest["quantized"] is False
        assert (out / "LICENSE").read_text() == "MIT License\n"
        assert json.loads((out / "dit_config.json").read_text()) == TINY_DIT
        assert json.loads((out / "vae_decoder_config.json").read_text())["latent_scale"] == 0.76
        assert json.loads((out / "model_index.json").read_text())["conditioning"]

    def test_quantized_pack_validates(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "vecshape-mlx-q8"
        _convert(source, out, "--quantize", "--bits", "8")

        assert _validate(out) == 0
        dit = load_safetensors(out / "dit.safetensors")
        assert "dit.layers.0.self_attn.query.scales" in dit
        assert "dit.x_embedder.scales" not in dit
        assert dit["dit.x_embedder.weight"].dtype == mx.float16
        assert dit["dit.layers.0.norm0.weight"].dtype == mx.float32
        vae = load_safetensors(out / "vae_decoder.safetensors")
        assert not any(k.endswith(".scales") for k in vae)
        assert {v.dtype for v in vae.values()} == {mx.float32}
        assert json.loads((out / "split_model.json").read_text())["quantization_bits"] == 8

    def test_validate_catches_a_missing_layer(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "vecshape-mlx"
        _convert(source, out)
        path = out / "dit.safetensors"
        weights = {k: v for k, v in load_safetensors(path).items() if ".layers.4." not in k}
        mx.save_safetensors(str(path), weights)
        assert _validate(out) == 1

    def test_validate_catches_a_half_precision_norm(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "vecshape-mlx"
        _convert(source, out)
        path = out / "dit.safetensors"
        weights = {k: v.astype(mx.float16) for k, v in load_safetensors(path).items()}
        mx.save_safetensors(str(path), weights)
        assert _validate(out) == 1

    def test_validate_catches_a_cast_decoder(self, tmp_path):
        source = _write_source(tmp_path / "src")
        out = tmp_path / "vecshape-mlx"
        _convert(source, out)
        path = out / "vae_decoder.safetensors"
        weights = {k: v.astype(mx.float16) for k, v in load_safetensors(path).items()}
        mx.save_safetensors(str(path), weights)
        assert _validate(out) == 1

    def test_dry_run_writes_nothing(self, tmp_path, capsys):
        out = tmp_path / "vecshape-mlx"
        parser = argparse.ArgumentParser()
        vs.add_convert_args(parser)
        vs.convert(parser.parse_args(["--output", str(out), "--dry-run", "--quantize"]))
        assert not out.exists()
        printed = capsys.readouterr().out
        assert "vae_decoder.safetensors" in printed
        assert "int8" in printed
