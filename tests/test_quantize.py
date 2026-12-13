"""Tests for quantization utilities."""

import argparse

import mlx.core as mx
import pytest

from mlx_forge import quantize as quantize_mod
from mlx_forge.cli import build_parser
from mlx_forge.convert import add_common_convert_args
from mlx_forge.quantize import default_should_quantize, format_bytes, quantize_weights


class TestDefaultShouldQuantize:
    def test_linear_weight(self):
        w = mx.zeros((512, 256))
        assert default_should_quantize("layer.weight", w) is True

    def test_bias_rejected(self):
        w = mx.zeros((512,))
        assert default_should_quantize("layer.bias", w) is False

    def test_non_weight_key(self):
        w = mx.zeros((512, 256))
        assert default_should_quantize("layer.scale", w) is False

    def test_small_tensor_rejected(self):
        w = mx.zeros((8, 8))
        assert default_should_quantize("layer.weight", w) is False

    def test_1d_rejected(self):
        w = mx.zeros((512,))
        assert default_should_quantize("layer.weight", w) is False

    def test_degenerate_2d_rejected(self):
        w = mx.zeros((512, 1))
        assert default_should_quantize("layer.weight", w) is False

    def test_conv_kernel_rejected(self):
        # MLX conv weights are 3-D+; the house rule is Linear matrices only.
        w = mx.zeros((64, 3, 3, 32))
        assert default_should_quantize("conv_in.weight", w) is False

    def test_embedding_table_rejected(self):
        w = mx.zeros((32000, 512))
        assert default_should_quantize("model.embed_tokens.weight", w) is False


class TestQuantizeWeightsMaterialization:
    """Every tensor leaving quantize_weights must be materialized.

    The module's own rule: mx.quantize() triggers GPU work that can evict a
    lazy tensor's memory-mapped backing buffer, and an unmaterialized tensor
    saves as zeros. Weights skipped for a non-divisible last dimension used to
    be copied into the result without ever being materialized, while later
    iterations kept issuing GPU work.
    """

    def _spy(self, monkeypatch):
        seen: list[int] = []
        real = quantize_mod._materialize

        def spy(*tensors):
            seen.extend(id(t) for t in tensors)
            real(*tensors)

        monkeypatch.setattr(quantize_mod, "_materialize", spy)
        return seen

    def test_skipped_weight_is_materialized(self, monkeypatch):
        seen = self._spy(monkeypatch)
        # last dim 30 is not divisible by group_size 64 -> skipped
        skipped = mx.ones((64, 30))
        weights = {"a.weight": skipped, "b.weight": mx.ones((64, 128))}

        result = quantize_weights(weights, bits=8, group_size=64, should_quantize=lambda k, w: True)

        assert id(result["a.weight"]) in seen, "skipped weight left unmaterialized"

    def test_skipped_weight_keeps_its_values(self, monkeypatch):
        weights = {"a.weight": mx.full((64, 30), 3.0), "b.weight": mx.ones((64, 128))}
        result = quantize_weights(weights, bits=8, group_size=64, should_quantize=lambda k, w: True)
        assert result["a.weight"].sum().item() == 64 * 30 * 3.0

    def test_every_returned_tensor_is_materialized(self, monkeypatch):
        seen = self._spy(monkeypatch)
        weights = {
            "kept.bias": mx.ones((16,)),
            "skipped.weight": mx.ones((64, 30)),
            "quantized.weight": mx.ones((64, 128)),
        }

        result = quantize_weights(
            weights,
            bits=8,
            group_size=64,
            should_quantize=lambda k, w: k.endswith(".weight"),
        )

        unmaterialized = [k for k, v in result.items() if id(v) not in seen]
        assert unmaterialized == []


class TestQuantizeWeightsBitWidths:
    """Every bit-width the CLI offers packs and round-trips."""

    @pytest.mark.parametrize("group_size", [32, 64, 128])
    @pytest.mark.parametrize("bits", [4, 5, 6, 8])
    def test_packs_and_round_trips(self, bits: int, group_size: int):
        mx.random.seed(0)
        out_features, in_features = 16, 384  # divisible by every group size
        source = mx.random.normal((out_features, in_features))
        value_range = (source.max() - source.min()).item()

        result = quantize_weights(
            {"layer.weight": source},
            bits=bits,
            group_size=group_size,
            should_quantize=lambda k, w: True,
        )

        packed = result["layer.weight"]
        assert packed.dtype == mx.uint32
        # `bits`-wide values packed back to back into 32-bit words.
        assert packed.shape == (out_features, in_features * bits // 32)
        assert result["layer.scales"].shape == (out_features, in_features // group_size)
        assert result["layer.biases"].shape == (out_features, in_features // group_size)

        restored = mx.dequantize(
            packed,
            result["layer.scales"],
            result["layer.biases"],
            group_size=group_size,
            bits=bits,
        )
        # A group spans at most the whole tensor's range, so one quantization
        # step of that range bounds the error of any element.
        max_error = mx.abs(restored - source).max().item()
        assert max_error <= value_range / (2**bits - 1)

    @pytest.mark.parametrize("bits", [5, 6])
    def test_more_bits_is_more_accurate_than_int4(self, bits: int):
        mx.random.seed(0)
        source = mx.random.normal((16, 384))

        def error(n_bits: int) -> float:
            r = quantize_weights(
                {"layer.weight": source},
                bits=n_bits,
                group_size=64,
                should_quantize=lambda k, w: True,
            )
            restored = mx.dequantize(
                r["layer.weight"], r["layer.scales"], r["layer.biases"], group_size=64, bits=n_bits
            )
            return mx.abs(restored - source).mean().item()

        assert error(8) < error(bits) < error(4)


class TestBitsChoices:
    """`--bits` accepts 4/5/6/8 on both entry points and nothing else."""

    @pytest.mark.parametrize("bits", [4, 5, 6, 8])
    def test_quantize_command_accepts(self, bits: int):
        args = build_parser().parse_args(["quantize", "model.safetensors", "--bits", str(bits)])
        assert args.bits == bits

    @pytest.mark.parametrize("bits", [4, 5, 6, 8])
    def test_convert_args_accept(self, bits: int):
        parser = argparse.ArgumentParser()
        add_common_convert_args(parser, output_default="./out", quantize_help="Quantize")
        assert parser.parse_args(["--bits", str(bits)]).bits == bits

    @pytest.mark.parametrize("bits", [2, 3, 7, 16])
    def test_unsupported_width_rejected(self, bits: int):
        parser = argparse.ArgumentParser()
        add_common_convert_args(parser, output_default="./out", quantize_help="Quantize")
        with pytest.raises(SystemExit):
            parser.parse_args(["--bits", str(bits)])
        with pytest.raises(SystemExit):
            build_parser().parse_args(["quantize", "model.safetensors", "--bits", str(bits)])


class TestQuantizeWeightsConsumesInput:
    """quantize_weights() empties its `weights` argument to bound peak memory.

    Retaining a reference to a source tensor after its quantized replacement
    exists means source and result are both live at once — on the real
    LTX-2.5 DiT (4091 tensors, 38.0 GB) that is a measured 57.4 GB peak on a
    34 GB machine, which SIGKILLs the process. See quantize_weights()'s
    docstring for the full measurement.
    """

    def test_input_dict_is_emptied(self):
        weights = {"a.weight": mx.ones((64, 128)), "b.bias": mx.ones((64,))}

        quantize_weights(
            weights, bits=8, group_size=64, should_quantize=lambda k, w: k.endswith(".weight")
        )

        assert weights == {}

    def test_input_dict_drains_progressively(self):
        """The dict must shrink as each tensor is consumed, not just at the end.

        Under the old implementation `weights` was only ever iterated
        (`.items()`), never popped, so its length was constant for the whole
        call. A `should_quantize` predicate that samples `len(weights)` on
        each invocation observes that constant length under the old code;
        under the fixed code it observes a strictly decreasing sequence,
        because each key is popped from `weights` immediately before its
        value is classified.
        """
        weights = {f"w{i}.weight": mx.ones((64, 128)) for i in range(5)}
        observed_lengths: list[int] = []

        def should_quantize(key: str, w: mx.array) -> bool:
            observed_lengths.append(len(weights))
            return True

        quantize_weights(weights, bits=8, group_size=64, should_quantize=should_quantize)

        assert observed_lengths == [4, 3, 2, 1, 0]


class TestFormatBytes:
    def test_bytes(self):
        assert "100.00 B" == format_bytes(100)

    def test_megabytes(self):
        assert "1.00 MB" == format_bytes(1024 * 1024)

    def test_gigabytes(self):
        result = format_bytes(2.5 * 1024**3)
        assert "GB" in result
