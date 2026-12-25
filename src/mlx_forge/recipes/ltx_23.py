"""LTX-2.3 conversion recipe.

Converts the official Lightricks/LTX-2.3 PyTorch checkpoint to MLX split format.
Handles: transformer, connector, VAE decoder/encoder, audio VAE, vocoder.

Usage:
    mlx-forge convert ltx-2.3
    mlx-forge convert ltx-2.3 --quantize --bits 8
    mlx-forge validate ltx-2.3 models/ltx-2.3-mlx-distilled
"""

from __future__ import annotations

import gc
import json
import shutil
import time
from pathlib import Path
from typing import Any, cast

import mlx.core as mx

from ..convert import (
    add_common_convert_args,
    classify_keys,
    default_output_dir,
    download_hf_files,
    fmt_size,
    load_safetensors,
    print_output_summary,
    process_component,
    quantization_manifest_fields,
    quantize_component,
    write_split_model,
)
from ..metadata import RecipeMetadata
from ..quantize import _materialize, read_quantize_config, write_quantize_config
from ..transpose import transpose_conv
from ..validate import (
    ValidationResult,
    count_layer_indices,
    finish_validation,
    start_validation,
    validate_conv_layout,
    validate_file_exists,
    validate_no_pytorch_prefix,
    validate_quantization,
)

# ---------------------------------------------------------------------------
# Component classification
# ---------------------------------------------------------------------------

COMPONENTS = ["transformer", "connector", "vae_decoder", "vae_encoder", "audio_vae", "vocoder"]

# Approximate sizes in MB for dry-run estimation (fp16)
_COMPONENT_SIZE_MB = {
    "transformer": 44_000,
    "connector": 200,
    "vae_decoder": 300,
    "vae_encoder": 300,
    "audio_vae": 50,
    "vocoder": 50,
    "spatial_upscaler": 1_000,
    "temporal_upscaler": 260,
}

_CHECKPOINT_SIZE_MB = 46_000  # ~46 GB download

COMPONENT_PREFIX = {
    "transformer": "transformer",
    "connector": "connector",
    "vae_decoder": "vae_decoder",
    "vae_encoder": "vae_encoder",
    "audio_vae": "audio_vae",
    "vocoder": "vocoder",
}

# ---------------------------------------------------------------------------
# Upscaler checkpoint filenames on HuggingFace
# ---------------------------------------------------------------------------

SPATIAL_UPSCALER_FILES = {
    "x2": "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
    "x1.5": "ltx-2.3-spatial-upscaler-x1.5-1.0.safetensors",
}

# Maps CLI scale choice → output component name (includes version)
SPATIAL_UPSCALER_COMPONENT = {
    "x2": "spatial_upscaler_x2_v1_1",
    "x1.5": "spatial_upscaler_x1_5_v1_0",
}

TEMPORAL_UPSCALER_FILES = {
    "x2": "ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
}

TEMPORAL_UPSCALER_COMPONENT = {
    "x2": "temporal_upscaler_x2_v1_0",
}

# ---------------------------------------------------------------------------
# LoRA checkpoint filenames on HuggingFace (synced as-is, no conversion)
# ---------------------------------------------------------------------------

LORA_FILES = {
    "distilled-384": "ltx-2.3-22b-distilled-lora-384.safetensors",
    "distilled-384-1.1": "ltx-2.3-22b-distilled-lora-384-1.1.safetensors",
}

_LORA_SIZE_MB = 7250  # ~7.25 GB

VARIANT_FILENAMES = {
    "distilled": "transformer-distilled.safetensors",
    "distilled-1.1": "transformer-distilled-1.1.safetensors",
    "dev": "transformer-dev.safetensors",
}


METADATA = RecipeMetadata(
    name="ltx-2.3",
    source="Lightricks/LTX-2.3",
    # Mirrors what Lightricks/LTX-2.3 declares. Converting to MLX and quantising
    # makes our packs "Derivatives" under §1.5 of the LTX-2 Community License,
    # and §3.2 obliges us to give any third-party recipient a copy of the
    # agreement — hence license_file, not just the link.
    license="other",
    # ltx23_should_quantize: transformer_blocks Linear .weight only.
    quantization_scope="transformer block Linear weights only",
    license_name="ltx-2-community-license-agreement",
    # On 2026-10-22 (Hub commit c1521179, "Update license to LTX-2 Community
    # License") upstream deleted the LICENSE it had published on the Hub and
    # pointed its card at GitHub's LICENSE-2: the LTX-2 agreement, still dated
    # January 5 2026 but revised in wording ("more than fifty percent" Control,
    # renumbered sections). Not the LTX-2.x agreement of August 11 2026
    # (LICENSE-2_x, LTX-2.5's), nor the two-entry LICENSE index. We follow the
    # card: this is the text upstream now distributes 2.3 under, and the one
    # §3.2 obliges us to pass on. Shipped under the name LICENSE, as before.
    license_link="https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2",
    license_file="LICENSE",
    license_source="github:Lightricks/LTX-2/LICENSE-2",
    usage_url="https://github.com/dgrauet/ltx-2-mlx",
    usage_note="a native MLX inference pipeline for LTX-2.3 on Apple Silicon",
    # Verbatim from the inference project's own README. Raw string: a
    # trailing backslash must stay a shell continuation, not swallow its
    # newline. {repo_id} is substituted at render time, so one
    # declaration covers every build of the model.
    cli_snippet=r"""
git clone https://github.com/dgrauet/ltx-2-mlx.git && cd ltx-2-mlx
uv sync --all-extras

ltx-2-mlx generate -p "A sunset over the ocean" --distilled \
    --model {repo_id} -o sunset.mp4
""",
    links=[
        "Code: https://github.com/dgrauet/ltx-2-mlx",
        "ComfyUI compatible custom nodes: https://github.com/dgrauet/ComfyUI-LTXVideo-mlx",
    ],
)


def classify_key(key: str) -> str | None:
    """Classify a PyTorch weight key into a component name.

    Returns one of: transformer, connector, vae_decoder, vae_encoder,
    audio_vae, vocoder, vae_shared_stats, or None (skip).
    """
    if key.startswith("model.diffusion_model."):
        suffix = key[len("model.diffusion_model.") :]
        if suffix.startswith("video_embeddings_connector.") or suffix.startswith(
            "audio_embeddings_connector."
        ):
            return "connector"
        return "transformer"
    if key.startswith("vae.per_channel_statistics."):
        return "vae_shared_stats"
    if key.startswith("vae.encoder."):
        return "vae_encoder"
    if key.startswith("vae.decoder."):
        return "vae_decoder"
    if key.startswith("audio_vae."):
        return "audio_vae"
    if key.startswith("vocoder."):
        return "vocoder"
    if key.startswith("text_embedding_projection."):
        return "connector"
    return None


# ---------------------------------------------------------------------------
# Key sanitization
# ---------------------------------------------------------------------------


def sanitize_transformer_key(key: str) -> str:
    """Convert a PyTorch transformer key to MLX format."""
    k = key.replace("model.diffusion_model.", "")
    k = k.replace(".to_out.0.", ".to_out.")
    k = k.replace(".ff.net.0.proj.", ".ff.proj_in.")
    k = k.replace(".ff.net.2.", ".ff.proj_out.")
    k = k.replace(".audio_ff.net.0.proj.", ".audio_ff.proj_in.")
    k = k.replace(".audio_ff.net.2.", ".audio_ff.proj_out.")
    k = k.replace(".linear_1.", ".linear1.")
    k = k.replace(".linear_2.", ".linear2.")
    return k


def sanitize_connector_key(key: str) -> str:
    """Convert a PyTorch connector/text_embedding key to MLX format."""
    if key.startswith("model.diffusion_model."):
        return key.replace("model.diffusion_model.", "")
    return key


def sanitize_vae_decoder_key(key: str) -> str | None:
    """Convert a PyTorch VAE decoder key to MLX format."""
    if key.startswith("vae.per_channel_statistics."):
        if "mean-of-means" in key:
            return "per_channel_statistics.mean"
        if "std-of-means" in key:
            return "per_channel_statistics.std"
        return None
    if key.startswith("vae.decoder."):
        return key.replace("vae.decoder.", "")
    return None


def sanitize_vae_encoder_key(key: str) -> str | None:
    """Convert a PyTorch VAE encoder key to MLX format."""
    if key.startswith("vae.per_channel_statistics."):
        if "mean-of-means" in key:
            return "per_channel_statistics._mean_of_means"
        if "std-of-means" in key:
            return "per_channel_statistics._std_of_means"
        return None
    if key.startswith("vae.encoder."):
        return key.replace("vae.encoder.", "")
    return None


def sanitize_audio_vae_key(key: str) -> str | None:
    """Convert a PyTorch audio VAE key to MLX format.

    Handles decoder, encoder, and per-channel statistics keys.
    Output format preserves decoder/encoder prefix so ltx-2-mlx can load
    each sub-model by prefix filtering.

    Examples:
        audio_vae.decoder.conv_in.weight -> decoder.conv_in.weight
        audio_vae.encoder.conv_in.weight -> encoder.conv_in.weight
        audio_vae.per_channel_statistics.mean-of-means -> per_channel_statistics._mean_of_means
    """
    if not key.startswith("audio_vae."):
        return None
    suffix = key[len("audio_vae.") :]
    # Per-channel statistics: remap hyphenated buffer names to underscore-prefixed
    if suffix.startswith("per_channel_statistics."):
        if "mean-of-means" in suffix:
            return "per_channel_statistics._mean_of_means"
        if "std-of-means" in suffix:
            return "per_channel_statistics._std_of_means"
        return None
    # Decoder and encoder keys: keep decoder./encoder. prefix
    if suffix.startswith("decoder.") or suffix.startswith("encoder."):
        return suffix
    return None


def sanitize_vocoder_key(key: str) -> str | None:
    """Convert a PyTorch vocoder key to MLX format."""
    if key.startswith("vocoder."):
        return key.replace("vocoder.", "")
    return None


SANITIZERS = {
    "transformer": sanitize_transformer_key,
    "connector": sanitize_connector_key,
    "vae_decoder": sanitize_vae_decoder_key,
    "vae_encoder": sanitize_vae_encoder_key,
    "audio_vae": sanitize_audio_vae_key,
    "vocoder": sanitize_vocoder_key,
}


# ---------------------------------------------------------------------------
# Conv transposition
# ---------------------------------------------------------------------------


def _is_conv_buffer(key: str, value: mx.array) -> bool:
    """Check if a key is a register_buffer with conv-like layout (3D+) needing transposition.

    Matches vocoder buffers: *.upsample.filter, *.downsample.lowpass.filter,
    mel_stft.stft_fn.forward_basis, mel_stft.stft_fn.inverse_basis.
    """
    if value.ndim < 3:
        return False
    suffix = key.rsplit(".", 1)[-1]
    return suffix == "filter" or suffix.endswith("_basis")


def maybe_transpose(key: str, value: mx.array, component: str) -> mx.array:
    """Transpose conv weights from PyTorch to MLX layout if needed."""
    if component == "transformer":
        return value  # All Linear, no conv

    # Conv-like register_buffer tensors (filter, basis) need the same transpose
    if _is_conv_buffer(key, value):
        return transpose_conv(value)

    is_conv = (
        "conv" in key.lower() or (component == "vocoder" and "ups" in key)
    ) and "weight" in key
    if not is_conv:
        return value

    is_conv_transpose = component == "vocoder" and "ups" in key
    return transpose_conv(value, is_conv_transpose=is_conv_transpose)


# ---------------------------------------------------------------------------
# Config extraction
# ---------------------------------------------------------------------------


def _detect_cross_attention_adaln(checkpoint_path: str) -> bool:
    """Detect if the model uses cross-attention AdaLN by inspecting weight shapes.

    Both 2.3 variants have scale_shift_table with 9 params (6 base + 3 cross-attn).
    Earlier versions (pre-2.3) may have 5 params.

    Matches only keys ending with '.scale_shift_table' to avoid picking up
    cross-attention variants like 'scale_shift_table_a2v_ca_audio' (5 params).
    """
    weights = load_safetensors(checkpoint_path)
    for key in weights:
        if key.endswith(".scale_shift_table"):
            shape = weights[key].shape
            del weights
            return shape[0] == 9
    del weights
    return False


def extract_config(checkpoint_path: str) -> tuple[dict, bool]:
    """Read model config from safetensors file metadata.

    Returns:
        Tuple of (shared_config, cross_attention_adaln). The cross_attention_adaln
        value is variant-specific and should be stored per-variant by the caller.
    """
    _weights, _meta = mx.load(checkpoint_path, return_metadata=True)
    metadata: dict[str, Any] = cast(dict[str, Any], _meta)

    model_version = metadata.get("model_version", "unknown")
    is_v2 = model_version.startswith("2.3")

    # Detect cross_attention_adaln from actual weights (both 2.3 variants have 9 params)
    has_cross_attn_adaln = _detect_cross_attention_adaln(checkpoint_path) if is_v2 else False

    config = {
        "model_version": model_version,
        "is_v2": is_v2,
        "model_type": "AudioVideo",
        "num_attention_heads": 32,
        "attention_head_dim": 128,
        "in_channels": 128,
        "out_channels": 128,
        "num_layers": 48,
        "cross_attention_dim": 4096,
        "caption_channels": None if is_v2 else 3840,
        "apply_gated_attention": is_v2,
        "audio_num_attention_heads": 32,
        "audio_attention_head_dim": 64,
        "audio_in_channels": 128,
        "audio_out_channels": 128,
        "audio_cross_attention_dim": 2048,
        "positional_embedding_theta": 10000.0,
        "positional_embedding_max_pos": [20, 2048, 2048],
        "audio_positional_embedding_max_pos": [20],
        "timestep_scale_multiplier": 1000,
        "av_ca_timestep_scale_multiplier": 1000,
        "norm_eps": 1e-6,
        # Connector defaults — CRITICAL: wrong defaults cause scrambled text embeddings.
        # Embeddings1DConnector needs these exact values for correct RoPE frequencies.
        # positional_embedding_max_pos=[1] or rope_type=INTERLEAVED → model ignores prompts.
        "connector_positional_embedding_max_pos": [4096],
        "connector_rope_type": "SPLIT",
    }

    if "config" in metadata:
        try:
            embedded = json.loads(metadata["config"])
            config["embedded_config"] = embedded
        except json.JSONDecodeError:
            pass

    return config, has_cross_attn_adaln


# ---------------------------------------------------------------------------
# Component processing
# ---------------------------------------------------------------------------


def process_shared_stats(
    checkpoint_weights: dict,
    keys: list[str],
    output_dir: Path,
) -> None:
    """Load shared VAE per_channel_statistics and append to decoder/encoder files."""
    for key in keys:
        stat_tensor = checkpoint_weights[key]
        _materialize(stat_tensor)

        # Append to decoder
        decoder_path = output_dir / "vae_decoder.safetensors"
        if decoder_path.exists():
            decoder_weights: dict[str, mx.array] = load_safetensors(decoder_path)
            for k in decoder_weights:
                _materialize(decoder_weights[k])
        else:
            decoder_weights = {}

        if "mean-of-means" in key:
            decoder_weights["vae_decoder.per_channel_statistics.mean"] = stat_tensor
        elif "std-of-means" in key:
            decoder_weights["vae_decoder.per_channel_statistics.std"] = stat_tensor
        mx.save_safetensors(str(decoder_path), decoder_weights)
        del decoder_weights

        # Append to encoder
        encoder_path = output_dir / "vae_encoder.safetensors"
        if encoder_path.exists():
            encoder_weights: dict[str, mx.array] = load_safetensors(encoder_path)
            for k in encoder_weights:
                _materialize(encoder_weights[k])
        else:
            encoder_weights = {}

        if "mean-of-means" in key:
            encoder_weights["vae_encoder.per_channel_statistics._mean_of_means"] = stat_tensor
        elif "std-of-means" in key:
            encoder_weights["vae_encoder.per_channel_statistics._std_of_means"] = stat_tensor
        mx.save_safetensors(str(encoder_path), encoder_weights)
        del encoder_weights

        del stat_tensor
        gc.collect()
        mx.clear_cache()


# ---------------------------------------------------------------------------
# Quantization (LTX-2.3 specific)
# ---------------------------------------------------------------------------


def ltx23_should_quantize(key: str, weight: mx.array) -> bool:
    """Only quantize transformer_blocks Linear weights."""
    bare_key = key.replace("transformer.", "", 1)
    return (
        "transformer_blocks" in bare_key
        and bare_key.endswith(".weight")
        and weight.ndim == 2
        and not bare_key.endswith(".scales")
        and not bare_key.endswith(".biases")
    )


def quantize_transformer(
    output_dir: Path, *, variant: str = "distilled", bits: int = 8, group_size: int = 64
) -> None:
    """Quantize one variant's transformer in-place and record how.

    Delegates the load/quantize/save to `quantize_component` (the variant files
    are not named after a component, hence `filename=`); what stays here is the
    LTX-specific quantize_config.json, which records only_transformer_blocks.
    """
    quantize_component(
        output_dir,
        f"transformer ({variant})",
        bits=bits,
        group_size=group_size,
        should_quantize=ltx23_should_quantize,
        filename=VARIANT_FILENAMES[variant],
    )

    write_quantize_config(
        output_dir,
        bits=bits,
        group_size=group_size,
        only_transformer_blocks=True,
    )

    print("  Quantization complete")


# ---------------------------------------------------------------------------
# Upscaler conversion
# ---------------------------------------------------------------------------


def _is_upscaler_conv_weight(key: str, weight: mx.array) -> bool:
    """Check if a key is a conv weight in the upscaler that needs transposition."""
    if weight.ndim < 3:
        return False
    # BlurDownsample kernel buffer is a fixed depthwise blur filter (1,1,K,K)
    if key.endswith(".kernel"):
        return True
    # All other 3D+ .weight tensors in the upscaler are conv layers
    return key.endswith(".weight")


def convert_upscaler(
    checkpoint_path: str,
    output_dir: Path,
    component_name: str,
) -> int:
    """Convert a standalone upscaler checkpoint to MLX format.

    The upscaler checkpoints have bare keys (no prefix). All conv weights
    need PyTorch→MLX transposition.

    Args:
        checkpoint_path: Path to the upscaler .safetensors file.
        output_dir: Output directory for the converted file.
        component_name: Output filename stem (e.g. "spatial_upscaler").

    Returns:
        Number of weights saved.
    """
    print(f"\n[{component_name}] Loading {checkpoint_path}...")
    weights = load_safetensors(checkpoint_path)
    print(f"  {len(weights)} keys")

    converted: dict[str, mx.array] = {}
    for key in weights:
        value = weights[key]

        if _is_upscaler_conv_weight(key, value):
            value = transpose_conv(value)

        _materialize(value)
        converted[f"{component_name}.{key}"] = value

    output_file = output_dir / f"{component_name}.safetensors"
    print(f"  Saving {len(converted)} weights to {output_file.name}...")
    mx.save_safetensors(str(output_file), converted)

    # Extract config from safetensors metadata
    _weights2, _meta2 = mx.load(checkpoint_path, return_metadata=True)
    metadata2: dict[str, Any] = cast(dict[str, Any], _meta2)
    if metadata2:
        upscaler_config = {}
        for k, v in metadata2.items():
            try:
                upscaler_config[k] = json.loads(v)
            except (json.JSONDecodeError, TypeError):
                upscaler_config[k] = v
        if upscaler_config:
            config_file = output_dir / f"{component_name}_config.json"
            with open(config_file, "w") as f:
                json.dump(upscaler_config, f, indent=2)
            print(f"  Saved config to {config_file.name}")

    count = len(converted)
    del converted, weights
    gc.collect()
    mx.clear_cache()
    return count


# ---------------------------------------------------------------------------
# Main convert entry point
# ---------------------------------------------------------------------------


def _effective_lora_names(args, variants: list[str]) -> list[str]:
    """Resolve which LoRA files to bundle for this package.

    ``--lora`` defaults to ``None`` (sentinel) so an explicit selection is always
    honored, even for a distilled-only package. When left unset, the distilled
    LoRAs are bundled only when a dev transformer is present — the distilled
    variants are pre-distilled checkpoints that never load them, so bundling them
    otherwise is multiple GB of dead weight. Prints a one-line notice when the
    default is skipped for a distilled-only package.
    """
    if args.lora is not None:
        return list(args.lora)
    if "dev" in variants:
        return list(LORA_FILES)
    print(
        "\n[lora] Skipping distilled LoRA(s) — package has no 'dev' variant "
        "(distilled transformers have the distillation baked in)."
    )
    return []


def _dry_run(args, output_dir: Path) -> None:
    """Print conversion plan without executing anything."""
    variants: list[str] = args.variant
    print("=" * 60)
    print("DRY RUN — no files will be downloaded or written")
    print("=" * 60)

    # Source
    if args.checkpoint:
        print(f"\nSource:     {args.checkpoint} (local)")
    else:
        for v in variants:
            filename = f"ltx-2.3-22b-{v}.safetensors"
            print(f"\nSource:     Lightricks/LTX-2.3 / {filename}")
            print(f"Download:   ~{_CHECKPOINT_SIZE_MB / 1000:.0f} GB → ./models/{filename}")

    # Output
    print(f"\nOutput dir: {output_dir}")
    print(f"Variants:   {', '.join(variants)}")

    # Components
    print("\nOutput files (shared):")
    total_mb = 0.0
    shared = [c for c in COMPONENTS if c != "transformer"]
    for comp in shared:
        size_mb = _COMPONENT_SIZE_MB[comp]
        print(f"  {comp}.safetensors: ~{fmt_size(size_mb)} (fp16)")
        total_mb += size_mb

    print("\nTransformer variants:")
    for v in variants:
        tf_name = VARIANT_FILENAMES[v]
        size_mb = _COMPONENT_SIZE_MB["transformer"]
        if args.quantize:
            ratio = 16 / args.bits
            size_mb = size_mb / ratio
            print(f"  {tf_name}: ~{fmt_size(size_mb)} (int{args.bits})")
        else:
            print(f"  {tf_name}: ~{fmt_size(size_mb)} (fp16)")
        total_mb += size_mb

    print("\n  config.json, split_model.json, ...")

    # Upscalers
    upscaler_download_mb = 0.0
    for scale in args.spatial_upscaler:
        size_mb = _COMPONENT_SIZE_MB["spatial_upscaler"]
        comp_name = SPATIAL_UPSCALER_COMPONENT[scale]
        filename = SPATIAL_UPSCALER_FILES[scale]
        print(f"  {comp_name}.safetensors: ~{fmt_size(size_mb)} (fp16)")
        total_mb += size_mb
        upscaler_download_mb += size_mb
        print(f"    Source: {filename}")
    for scale in args.temporal_upscaler:
        size_mb = _COMPONENT_SIZE_MB["temporal_upscaler"]
        comp_name = TEMPORAL_UPSCALER_COMPONENT[scale]
        filename = TEMPORAL_UPSCALER_FILES[scale]
        print(f"  {comp_name}.safetensors: ~{fmt_size(size_mb)} (fp16)")
        total_mb += size_mb
        upscaler_download_mb += size_mb
        print(f"    Source: {filename}")

    # LoRA — only bundled when a dev transformer is present (see convert()).
    lora_download_mb = 0.0
    lora_names = _effective_lora_names(args, variants)
    for lora_name in lora_names:
        filename = LORA_FILES[lora_name]
        print(f"  {filename}: ~{fmt_size(_LORA_SIZE_MB)} (bf16, synced as-is)")
        total_mb += _LORA_SIZE_MB
        lora_download_mb += _LORA_SIZE_MB

    # Quantization
    if args.quantize:
        print(f"\nQuantization: int{args.bits}, group_size={args.group_size}")
        print("  Target: transformer_blocks Linear weights only")

    # Totals
    num_downloads = 0 if args.checkpoint else len(variants)
    total_download = _CHECKPOINT_SIZE_MB * num_downloads + upscaler_download_mb + lora_download_mb
    print(f"\nEstimated output size: ~{fmt_size(total_mb)}")
    if not args.checkpoint:
        print(f"Estimated download:   ~{fmt_size(total_download)}")
        print(f"Estimated total disk: ~{fmt_size(total_mb + total_download)}")


def _convert_variant(
    args,
    variant: str,
    output_dir: Path,
    *,
    is_first: bool,
) -> tuple[dict, bool, int]:
    """Convert a single variant's checkpoint.

    For the first variant, processes all components (shared + transformer).
    For subsequent variants, only processes the transformer (shared already exist).

    Returns:
        Tuple of (config_dict, cross_attention_adaln, total_weight_count).
    """
    # Get checkpoint
    if args.checkpoint:
        checkpoint_path = args.checkpoint
        print(f"Using local checkpoint: {checkpoint_path}")
    else:
        filename = f"ltx-2.3-22b-{variant}.safetensors"
        print(f"Downloading {filename} from Lightricks/LTX-2.3...")
        print("(This is ~46 GB, may take a while)")
        download_dir = Path("models") / "ltx-2.3-src"
        download_hf_files("Lightricks/LTX-2.3", [filename], download_dir)
        checkpoint_path = str(download_dir / filename)
        print(f"Downloaded to: {checkpoint_path}")

    # Extract config
    print("\nExtracting config from safetensors metadata...")
    config, cross_attn_adaln = extract_config(checkpoint_path)
    print(f"  Model version: {config['model_version']}")
    print(f"  Is V2 (2.3): {config['is_v2']}")
    print(f"  Gated attention: {config['apply_gated_attention']}")
    print(f"  Cross-attention AdaLN: {cross_attn_adaln}")

    # Load weights lazily
    print("\nLoading weights lazily via load_safetensors...")
    t0 = time.monotonic()
    checkpoint_weights = load_safetensors(checkpoint_path)
    print(f"  {len(checkpoint_weights)} keys loaded (lazy)")

    # Classify keys
    print("\nClassifying weight keys...")
    keys_by_component = classify_keys(checkpoint_weights, classify_key)

    for comp, keys in sorted(keys_by_component.items()):
        print(f"  {comp}: {len(keys)} keys")
    print(f"  Loaded + classified in {time.monotonic() - t0:.1f}s")

    # Determine which components to process
    total_weights = 0
    tf_filename = VARIANT_FILENAMES[variant]

    if is_first:
        # First variant: process all components
        for component_name in COMPONENTS:
            keys = keys_by_component.get(component_name, [])
            if not keys:
                print(f"\n[{component_name}] No keys found, skipping")
                continue

            component_prefix = COMPONENT_PREFIX[component_name]
            out_name = tf_filename if component_name == "transformer" else None
            print(f"\n[{component_name}] Processing {len(keys)} keys...")
            t0 = time.monotonic()
            count = process_component(
                checkpoint_weights,
                component_name,
                keys,
                output_dir,
                component_prefix,
                sanitizer=SANITIZERS[component_name],
                transform=maybe_transpose,
                output_filename=out_name,
            )
            elapsed = time.monotonic() - t0
            total_weights += count
            print(f"  Done: {count} weights saved in {elapsed:.1f}s")

        # Handle shared stats
        shared_keys = keys_by_component.get("vae_shared_stats", [])
        if shared_keys:
            print(f"\n[shared stats] Processing {len(shared_keys)} per_channel_statistics keys...")
            process_shared_stats(checkpoint_weights, shared_keys, output_dir)
    else:
        # Subsequent variant: only process transformer
        keys = keys_by_component.get("transformer", [])
        if keys:
            print(f"\n[transformer → {tf_filename}] Processing {len(keys)} keys...")
            t0 = time.monotonic()
            count = process_component(
                checkpoint_weights,
                "transformer",
                keys,
                output_dir,
                COMPONENT_PREFIX["transformer"],
                sanitizer=SANITIZERS["transformer"],
                transform=maybe_transpose,
                output_filename=tf_filename,
            )
            elapsed = time.monotonic() - t0
            total_weights += count
            print(f"  Done: {count} weights saved in {elapsed:.1f}s")
        else:
            print("\n[transformer] No keys found!")

    del checkpoint_weights
    gc.collect()
    mx.clear_cache()

    return config, cross_attn_adaln, total_weights


def convert(args) -> None:
    """Convert LTX-2.3 PyTorch checkpoint to MLX split format."""
    variants: list[str] = args.variant

    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = default_output_dir("ltx-2.3", quantize=args.quantize, bits=args.bits)

    if args.dry_run:
        _dry_run(args, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each variant
    total_weights = 0
    variant_adaln: dict[str, bool] = {}
    config = None

    skip_shared = getattr(args, "skip_shared", False)
    for i, variant in enumerate(variants):
        print(f"\n{'=' * 60}")
        print(f"Converting variant: {variant} ({i + 1}/{len(variants)})")
        print("=" * 60)

        cfg, cross_attn_adaln, count = _convert_variant(
            args, variant, output_dir, is_first=(i == 0 and not skip_shared)
        )
        total_weights += count
        variant_adaln[variant] = cross_attn_adaln
        if config is None:
            config = cfg

    assert config is not None

    # Write config.json with per-variant fields
    config_out = {k: v for k, v in config.items() if k != "embedded_config"}
    config_out["variants"] = {v: {"cross_attention_adaln": a} for v, a in variant_adaln.items()}
    with open(output_dir / "config.json", "w") as f:
        json.dump(config_out, f, indent=2)
    if "embedded_config" in config:
        with open(output_dir / "embedded_config.json", "w") as f:
            json.dump(config["embedded_config"], f, indent=2)

    # Convert upscalers (separate checkpoint files)
    upscaler_components = []
    download_dir = Path("models") / "ltx-2.3-src"

    if not skip_shared:
        for i, scale in enumerate(args.spatial_upscaler):
            comp_name = SPATIAL_UPSCALER_COMPONENT[scale]
            filename = SPATIAL_UPSCALER_FILES[scale]
            if (output_dir / f"{comp_name}.safetensors").exists():
                print(f"\n[{comp_name}] Already exists, skipping")
                upscaler_components.append(comp_name)
                continue
            if i < len(args.spatial_upscaler_checkpoint):
                upscaler_path = args.spatial_upscaler_checkpoint[i]
            else:
                print(f"\nDownloading spatial upscaler {scale} ({filename})...")
                download_hf_files("Lightricks/LTX-2.3", [filename], download_dir)
                upscaler_path = str(download_dir / filename)
            t0 = time.monotonic()
            count = convert_upscaler(upscaler_path, output_dir, comp_name)
            total_weights += count
            upscaler_components.append(comp_name)
            print(f"  Done: {count} weights saved in {time.monotonic() - t0:.1f}s")

        for i, scale in enumerate(args.temporal_upscaler):
            comp_name = TEMPORAL_UPSCALER_COMPONENT[scale]
            filename = TEMPORAL_UPSCALER_FILES[scale]
            if (output_dir / f"{comp_name}.safetensors").exists():
                print(f"\n[{comp_name}] Already exists, skipping")
                upscaler_components.append(comp_name)
                continue
            if i < len(args.temporal_upscaler_checkpoint):
                upscaler_path = args.temporal_upscaler_checkpoint[i]
            else:
                print(f"\nDownloading temporal upscaler {scale} ({filename})...")
                download_hf_files("Lightricks/LTX-2.3", [filename], download_dir)
                upscaler_path = str(download_dir / filename)
            t0 = time.monotonic()
            count = convert_upscaler(upscaler_path, output_dir, comp_name)
            total_weights += count
            upscaler_components.append(comp_name)
            print(f"  Done: {count} weights saved in {time.monotonic() - t0:.1f}s")

    # Sync LoRA files (no conversion, just download and copy).
    # The distilled LoRAs run at inference on the *dev* transformer; the
    # distilled variants are already pre-distilled checkpoints that never load
    # them. Only bundle the LoRAs when a dev transformer is in the package —
    # otherwise they are multiple GB of dead weight (see _effective_lora_names).
    lora_names = _effective_lora_names(args, variants)
    lora_synced: list[str] = []
    for lora_name in lora_names:
        filename = LORA_FILES[lora_name]
        dest = output_dir / filename
        if dest.exists():
            print(f"\n[lora:{lora_name}] {filename} already exists, skipping")
            lora_synced.append(filename)
            continue
        if hasattr(args, "lora_checkpoint") and args.lora_checkpoint:
            # Local override (not yet exposed via CLI, future-proof)
            shutil.copy2(args.lora_checkpoint, str(dest))
        else:
            print(f"\nDownloading LoRA {lora_name} ({filename})...")
            download_hf_files("Lightricks/LTX-2.3", [filename], download_dir)
            src = download_dir / filename
            shutil.copy2(str(src), str(dest))
        lora_synced.append(filename)
        print(f"  Synced {filename} ({dest.stat().st_size / (1024**2):.0f} MB)")

    # Create split_model.json
    if skip_shared:
        components: list[str] = sorted(f"transformer-{v}" for v in variant_adaln.keys())
    else:
        components = [c for c in COMPONENTS if c != "transformer"] + upscaler_components
    split_info: dict = {
        "format": "split",
        "model_version": config["model_version"],
        "components": components,
        "transformer_variants": list(variant_adaln.keys()),
        "lora": lora_synced,
        **METADATA.as_split_fields(),
        "notes": {
            "vocoder": "Also contains BWE (bandwidth extension) generator weights"
            " — upsample layers [6,5,2,2,2] (240x) and mel_stft parameters.",
        },
    }
    if skip_shared:
        split_info["delta"] = True
    write_split_model(output_dir, split_info)

    print(f"\n{'=' * 60}")
    print(f"Conversion complete: {total_weights} total weights")
    print_output_summary(output_dir)

    # Optional quantization — quantize each variant's transformer
    if args.quantize:
        for variant in variants:
            quantize_transformer(
                output_dir, variant=variant, bits=args.bits, group_size=args.group_size
            )

        split_info.update(
            quantization_manifest_fields(quantized=True, bits=args.bits, group_size=args.group_size)
        )
        write_split_model(output_dir, split_info)

        print("\nFinal files after quantization:")
        for p in sorted(output_dir.iterdir()):
            if p.is_file():
                size_mb = p.stat().st_size / (1024 * 1024)
                print(f"  {p.name}: {size_mb:.1f} MB")

    print("\nDone!")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_transformer(
    model_dir: Path,
    variant: str,
    tf_filename: str,
    result: ValidationResult,
    *,
    is_quantized: bool,
) -> None:
    """Validate a single transformer variant file."""
    print(f"\n== Transformer Weights ({variant}) ==")
    tf_path = model_dir / tf_filename
    if not tf_path.exists():
        result.check(False, f"{tf_filename} exists")
        return

    print(f"  \033[92m\u2713\033[0m {tf_filename} exists")
    weights = load_safetensors(tf_path)
    keys = set(weights.keys())

    validate_no_pytorch_prefix(weights, "model.diffusion_model.", result)
    result.check(not any(".ff.net." in k for k in keys), "No un-sanitized FF keys")
    result.check(not any(".to_out.0." in k for k in keys), "No un-sanitized to_out keys")

    gate_keys = [k for k in keys if "to_gate_logits" in k]
    result.check(len(gate_keys) > 0, f"Gated attention keys present ({len(gate_keys)})")

    prompt_adaln = [k for k in keys if "prompt_adaln_single" in k]
    result.check(
        len(prompt_adaln) > 0,
        f"prompt_adaln_single keys present ({len(prompt_adaln)})",
    )

    block_indices = count_layer_indices(keys, block_key="transformer_blocks")
    result.check(len(block_indices) == 48, f"48 transformer blocks (got {len(block_indices)})")

    if is_quantized:
        validate_quantization(weights, result, block_key="transformer_blocks")

    sst_keys = [k for k in keys if k.endswith(".scale_shift_table")]
    if sst_keys:
        shape = weights[sst_keys[0]].shape
        result.check(
            shape[0] == _EXPECTED_SST_SIZE,
            f"scale_shift_table param count (got {shape[0]}, expected {_EXPECTED_SST_SIZE})",
        )

    # last_scale_shift_table is NOT in the original weights — initialized to zeros
    # at model load time. Its absence is expected and correct.
    lsst_keys = [k for k in keys if "last_scale_shift_table" in k]
    result.check(
        len(lsst_keys) == 0,
        "last_scale_shift_table absent (expected — initialized to zeros at load time)",
        warn_only=True,
    )

    total_params = sum(v.size for v in weights.values())
    print(f"  Total transformer parameters: {total_params / 1e9:.2f}B")
    del weights
    gc.collect()
    mx.clear_cache()


# Expected scale_shift_table size for LTX-2.3.
# 9 params = 6 base + 3 cross-attn AdaLN. Both variants use this.
_EXPECTED_SST_SIZE = 9


def validate(args) -> None:
    """Validate a converted LTX-2.3 model."""
    model_dir, result = start_validation(args.model_dir)

    # Read manifest early to detect delta mode
    split_path = model_dir / "split_model.json"
    split_info: dict = {}
    if split_path.exists():
        with open(split_path) as f:
            split_info = json.load(f)
    delta = bool(split_info.get("delta", False))
    if delta:
        print("\n[INFO] Delta mode (skipping shared component checks)")

    # Check quantization
    qconfig = read_quantize_config(model_dir)
    is_quantized = qconfig is not None
    if qconfig is not None:
        print(f"Model is quantized: int{qconfig.get('bits', '?')}")

    # File structure
    print("\n== File Structure ==")
    always_expected = ["config.json", "split_model.json"]
    for fname in always_expected:
        validate_file_exists(model_dir, fname, result)
    if not delta:
        shared_expected = [
            "connector.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "audio_vae.safetensors",
            "vocoder.safetensors",
        ]
        for fname in shared_expected:
            validate_file_exists(model_dir, fname, result)

    # Check at least one transformer variant exists
    found_variants: list[str] = []
    for variant, tf_filename in VARIANT_FILENAMES.items():
        if (model_dir / tf_filename).exists():
            found_variants.append(variant)
            print(f"  \033[92m\u2713\033[0m {tf_filename} exists ({variant})")
    result.check(
        len(found_variants) > 0,
        "At least one transformer variant present"
        f" (checked: {', '.join(VARIANT_FILENAMES.values())})",
    )

    _upscaler_names = list(SPATIAL_UPSCALER_COMPONENT.values()) + list(
        TEMPORAL_UPSCALER_COMPONENT.values()
    )
    optional_files = ["quantize_config.json", "embedded_config.json"]
    for name in _upscaler_names:
        optional_files.append(f"{name}.safetensors")
        optional_files.append(f"{name}_config.json")
    for fname in optional_files:
        if (model_dir / fname).exists():
            print(f"  \033[92m\u2713\033[0m {fname} exists (optional)")

    # Config
    print("\n== Config Validation ==")
    config_path = model_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        result.check(
            config.get("model_version", "").startswith("2.3"),
            f"Model version is 2.3.x (got: {config.get('model_version')})",
        )
        result.check(config.get("is_v2") is True, "is_v2 flag is True")
        result.check(config.get("apply_gated_attention") is True, "apply_gated_attention is True")
        result.check(config.get("caption_channels") is None, "caption_channels is None (V2)")
        result.check(
            config.get("num_layers") == 48, f"num_layers == 48 (got: {config.get('num_layers')})"
        )
        result.check(config.get("num_attention_heads") == 32, "num_attention_heads == 32")
        result.check(config.get("attention_head_dim") == 128, "attention_head_dim == 128")

        # Connector defaults — CRITICAL: wrong values cause scrambled text embeddings
        result.check(
            config.get("connector_positional_embedding_max_pos") == [4096],
            f"connector_positional_embedding_max_pos == [4096] "
            f"(got: {config.get('connector_positional_embedding_max_pos')})",
        )
        result.check(
            config.get("connector_rope_type") == "SPLIT",
            f"connector_rope_type == SPLIT (got: {config.get('connector_rope_type')})",
        )

        # Per-variant config — both 2.3 variants have cross_attention_adaln=True
        variants_cfg = config.get("variants", {})
        for variant in found_variants:
            vcfg = variants_cfg.get(variant, {})
            cross_adaln = vcfg.get("cross_attention_adaln")
            result.check(
                cross_adaln is True,
                f"variants.{variant}.cross_attention_adaln == True (got: {cross_adaln})",
            )

    # Validate each transformer variant
    for variant in found_variants:
        tf_filename = VARIANT_FILENAMES[variant]
        _validate_transformer(
            model_dir,
            variant,
            tf_filename,
            result,
            is_quantized=is_quantized,
        )

    if not delta:
        # Connector
        print("\n== Connector Weights ==")
        conn_path = model_dir / "connector.safetensors"
        if conn_path.exists():
            weights = load_safetensors(conn_path)
            keys = set(weights.keys())
            result.check(
                any("video_embeddings_connector" in k for k in keys), "Video connector keys present"
            )
            result.check(
                any("audio_embeddings_connector" in k for k in keys),
                "Audio connector keys present",
            )
            result.check(
                any("text_embedding_projection" in k for k in keys),
                "Text projection keys present",
                warn_only=True,
            )
            del weights
            gc.collect()
            mx.clear_cache()

        # VAE decoder/encoder
        for component in ["vae_decoder", "vae_encoder"]:
            print(f"\n== {component} Weights ==")
            vae_path = model_dir / f"{component}.safetensors"
            if vae_path.exists():
                weights = load_safetensors(vae_path)
                validate_no_pytorch_prefix(weights, "vae.", result)
                stats_keys = [k for k in weights if "per_channel_statistics" in k]
                result.check(
                    len(stats_keys) >= 2,
                    f"Per-channel statistics present ({len(stats_keys)})",
                )
                validate_conv_layout(weights, result, ndim=5)
                del weights
                gc.collect()
                mx.clear_cache()

        # Audio VAE
        print("\n== Audio VAE Weights ==")
        avae_path = model_dir / "audio_vae.safetensors"
        if avae_path.exists():
            weights = load_safetensors(avae_path)
            # Check prefix structure: all keys should start with audio_vae.
            all_prefixed = all(k.startswith("audio_vae.") for k in weights)
            result.check(all_prefixed, f"All keys have 'audio_vae.' prefix ({len(weights)} keys)")
            # Check decoder and encoder keys present
            dec_keys = [k for k in weights if k.startswith("audio_vae.decoder.")]
            enc_keys = [k for k in weights if k.startswith("audio_vae.encoder.")]
            stats_keys = [k for k in weights if "per_channel_statistics" in k]
            result.check(len(dec_keys) > 0, f"Decoder keys present ({len(dec_keys)})")
            result.check(len(enc_keys) > 0, f"Encoder keys present ({len(enc_keys)})")
            result.check(
                len(stats_keys) >= 2, f"Per-channel statistics present ({len(stats_keys)})"
            )
            # Check Conv2d layout (4D weights should be OHWI)
            validate_conv_layout(weights, result, ndim=4)
            del weights
            gc.collect()
            mx.clear_cache()

        # Vocoder
        print("\n== Vocoder Weights ==")
        voc_path = model_dir / "vocoder.safetensors"
        if voc_path.exists():
            weights = load_safetensors(voc_path)
            has_prefix = all(k.startswith("vocoder.") for k in weights)
            result.check(has_prefix, f"All keys have 'vocoder.' prefix ({len(weights)} keys)")
            conv1d = [(k, v) for k, v in weights.items() if "weight" in k and v.ndim == 3]
            result.check(len(conv1d) > 0, f"Conv1d weights present ({len(conv1d)})")
            # ConvTranspose1d (ups) should be in MLX layout (O, K, I), not PyTorch (I, O, K)
            for k, v in weights.items():
                if "ups" in k and "weight" in k and v.ndim == 3:
                    # In MLX layout, dim0 (O) should be smaller than dim2 (I) would be wrong;
                    # specifically for this vocoder: ups go from high channels to low,
                    # so shape should be (O, K, I) where O < I (e.g. 768, 11, 1536)
                    result.check(
                        v.shape[0] < v.shape[2],
                        f"{k}: MLX layout (O,K,I)={v.shape} — O < I",
                    )
            del weights
            gc.collect()
            mx.clear_cache()

    # Upscalers (optional)
    for upscaler_name in _upscaler_names:
        upscaler_path = model_dir / f"{upscaler_name}.safetensors"
        if upscaler_path.exists():
            print(f"\n== {upscaler_name} Weights ==")
            weights = load_safetensors(upscaler_path)
            prefix = f"{upscaler_name}."
            has_prefix = all(k.startswith(prefix) for k in weights)
            result.check(
                has_prefix,
                f"All keys have '{prefix}' prefix ({len(weights)} keys)",
            )

            # Check expected structure: initial_conv, res_blocks, upsampler,
            # post_upsample_res_blocks, final_conv
            bare_keys = {k.removeprefix(prefix) for k in weights}
            result.check(
                "initial_conv.weight" in bare_keys,
                f"{upscaler_name}: initial_conv present",
            )
            result.check(
                "final_conv.weight" in bare_keys,
                f"{upscaler_name}: final_conv present",
            )
            res_block_keys = [k for k in bare_keys if k.startswith("res_blocks.")]
            result.check(
                len(res_block_keys) > 0,
                f"{upscaler_name}: res_blocks present ({len(res_block_keys)} keys)",
            )
            post_keys = [k for k in bare_keys if k.startswith("post_upsample_res_blocks.")]
            result.check(
                len(post_keys) > 0,
                f"{upscaler_name}: post_upsample_res_blocks present ({len(post_keys)} keys)",
            )

            # Validate conv layout (channels-last) — spatial uses Conv2d, temporal Conv3d
            conv_keys = {wk: wv for wk, wv in weights.items() if "conv" in wk.lower()}
            has_4d = any(v.ndim == 4 for v in conv_keys.values())
            has_5d = any(v.ndim == 5 for v in conv_keys.values())
            if has_4d:
                validate_conv_layout(weights, result, ndim=4)
            if has_5d:
                validate_conv_layout(weights, result, ndim=5)

            del weights
            gc.collect()
            mx.clear_cache()

    # Cross-reference
    if hasattr(args, "source") and args.source:
        _cross_reference(model_dir, args.source, result)

    finish_validation(result)


def _cross_reference(model_dir: Path, source_path: str, result: ValidationResult) -> None:
    """Compare converted weights against source checkpoint."""
    print("\n== Cross-Reference with Source ==")

    source_weights = load_safetensors(source_path)
    print(f"  Source checkpoint: {len(source_weights)} keys")

    classified = sum(1 for k in source_weights if classify_key(k) is not None)
    result.check(classified > 0, f"Classified {classified}/{len(source_weights)} source keys")

    # Detect which variant this source is (dev=9 params, distilled=5)
    has_cross_attn = _detect_cross_attention_adaln(source_path)
    variant = "dev" if has_cross_attn else "distilled"
    tf_filename = VARIANT_FILENAMES[variant]
    print(f"  Detected variant: {variant} → {tf_filename}")

    # Spot-check tensor values
    print("\n  Spot-checking tensor values...")
    spot_checks = [
        "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight",
        "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight",
        "model.diffusion_model.transformer_blocks.0.attn1.to_gate_logits.weight",
    ]

    tf_path = model_dir / tf_filename
    if not tf_path.exists():
        result.check(False, f"{tf_filename} exists for cross-reference")
        del source_weights
        return

    tf_weights = load_safetensors(tf_path)

    for src_key in spot_checks:
        if src_key not in source_weights:
            print(f"  \033[93m\u26a0\033[0m Source key not found: {src_key}")
            continue

        mlx_key = src_key.replace("model.diffusion_model.", "transformer.")
        mlx_key = mlx_key.replace(".linear_1.", ".linear1.")
        mlx_key = mlx_key.replace(".linear_2.", ".linear2.")

        if mlx_key not in tf_weights:
            result.check(False, f"MLX key not found: {mlx_key}")
            continue

        src_tensor = source_weights[src_key]
        mlx_tensor = tf_weights[mlx_key]

        if mlx_tensor.dtype == mx.uint32:
            print(f"  \033[92m\u2713\033[0m {src_key.split('.')[-2]} — quantized")
            continue

        if src_tensor.dtype != mlx_tensor.dtype:
            src_tensor = src_tensor.astype(mlx_tensor.dtype)

        max_diff = mx.max(mx.abs(src_tensor - mlx_tensor)).item()
        key_name = f"{src_key.split('.')[-2]}.{src_key.split('.')[-1]}"
        result.check(max_diff < 1e-5, f"{key_name} — max diff: {max_diff:.2e}")

    del tf_weights, source_weights


# ---------------------------------------------------------------------------
# Split (LTX-2.3 component map for legacy unified models)
# ---------------------------------------------------------------------------

LTX23_SPLIT_MAP = {
    "transformer": "transformer.safetensors",
    "connector": "connector.safetensors",
    "text_embedding_projection": "connector.safetensors",
    "vae_decoder": "vae_decoder.safetensors",
    "vae_encoder": "vae_encoder.safetensors",
    "vocoder": "vocoder.safetensors",
    "audio_vae": "audio_vae.safetensors",
}


def split(args) -> None:
    """Split a unified LTX model into per-component files."""
    from ..split import split_model

    model_dir = Path(args.model_dir)
    split_model(model_dir, LTX23_SPLIT_MAP)


# ---------------------------------------------------------------------------
# CLI argument registration
# ---------------------------------------------------------------------------


def add_convert_args(parser) -> None:
    """Add LTX-2.3 convert arguments to a parser."""
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to local .safetensors checkpoint (skips download)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        nargs="*",
        default=["distilled", "dev"],
        choices=["distilled", "distilled-1.1", "dev"],
        help="Transformer variant(s) to convert (default: distilled + dev)",
    )
    add_common_convert_args(
        parser,
        output_default="./models/ltx-2.3-mlx[-q<bits>]",
        quantize_help="Quantize transformer after conversion",
        dry_run_help="Preview conversion plan without downloading or writing anything",
    )
    parser.add_argument(
        "--skip-shared",
        action="store_true",
        help=(
            "Delta mode: convert only the requested transformer variant(s) and LoRAs. "
            "Skips connector, vae_*, audio_vae, vocoder, vae_shared_stats, and upscalers. "
            "Marks split_model.json with 'delta': true. "
            "Use when adding a variant to an existing repo."
        ),
    )
    # Upscalers
    parser.add_argument(
        "--spatial-upscaler",
        type=str,
        nargs="*",
        default=list(SPATIAL_UPSCALER_FILES),
        choices=["x2", "x1.5"],
        help="Spatial upscaler(s) to include (default: all)",
    )
    parser.add_argument(
        "--spatial-upscaler-checkpoint",
        type=str,
        nargs="+",
        default=[],
        help=(
            "Path(s) to local spatial upscaler .safetensors (skips download). "
            "Must match --spatial-upscaler order."
        ),
    )
    parser.add_argument(
        "--temporal-upscaler",
        type=str,
        nargs="*",
        default=list(TEMPORAL_UPSCALER_FILES),
        choices=list(TEMPORAL_UPSCALER_FILES),
        help="Temporal upscaler(s) to include (default: all)",
    )
    parser.add_argument(
        "--temporal-upscaler-checkpoint",
        type=str,
        nargs="+",
        default=[],
        help=(
            "Path(s) to local temporal upscaler .safetensors (skips download). "
            "Must match --temporal-upscaler order."
        ),
    )
    # LoRA
    parser.add_argument(
        "--lora",
        type=str,
        nargs="*",
        default=None,
        choices=list(LORA_FILES),
        help=(
            "LoRA file(s) to sync from source "
            "(default: all when the package includes a 'dev' variant, none otherwise). "
            "An explicit selection is always honored."
        ),
    )


def add_validate_args(parser) -> None:
    """Add LTX-2.3 validate arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Path to converted model directory")
    parser.add_argument(
        "--source", type=str, default=None, help="Path to source checkpoint for cross-reference"
    )


def add_split_args(parser) -> None:
    """Add LTX-2.3 split arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Model directory containing model.safetensors")
