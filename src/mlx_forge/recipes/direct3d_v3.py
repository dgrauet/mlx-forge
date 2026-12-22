"""Direct3D-V3 conversion recipe.

Converts wushuang98/Direct3D-V3 (or its 1.1 retrain) to MLX split format: the
three latent-free SDF denoisers of the coarse-to-fine cascade, one per voxel
resolution, all in one pass:

  - shape_transformers_512   — SparseDiT, 512^3 stage
  - shape_transformers_1024  — SparseDiT, 1024^3 stage
  - shape_transformers_1536  — SparseDiT, 1536^3 stage

There is no VAE: the model denoises raw SDF voxel patches (patch_size^3 values
per token) and its own PixelAttentionDecoder emits the SDF. The three stages
share one architecture and differ only in window sizes, so every number
`validate` checks is read from each stage's upstream config.json.

Every parameter is a Linear weight, a bias or a norm vector — no convolution,
so nothing is transposed. Keys are kept verbatim: upstream loads them with
`strict=True` against `SparseDiT.state_dict()`, and the nn.Sequential indices
(`adaLN_modulation.1`, `t_embedder.mlp.0/.2`) are part of those names.

Weights are stored upstream as FP32 and cast at load time to the dtype the
pipeline runs in (`inference_dtype` in model_index.json; float16 when the key
is absent, as in the first release). This recipe applies that same cast.

Not converted:
  - The image encoder. model_index.json names
    facebook/dinov3-vith16plus-pretrain-lvd1689m (gated, DINOv3 licence); the
    pack references it rather than redistributing it. Upstream concatenates
    the normed outputs of four of its blocks (see IMAGE_ENCODER_FEATURE_LAYERS).
  - VecShape, the stage-1 coarse mesh generator: a separate upstream repo
    (wushuang98/VecShape) and a separate recipe.
  - assets/ — example inputs for the demo.

Usage:
    mlx-forge convert direct3d-v3
    mlx-forge convert direct3d-v3 --variant 1.1
    mlx-forge convert direct3d-v3 --quantize --bits 8
    mlx-forge validate direct3d-v3 models/direct3d-v3-mlx
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import mlx.core as mx

from ..convert import (
    add_common_convert_args,
    add_source_arg,
    copy_required_files,
    default_output_dir,
    download_hf_files,
    fmt_size,
    load_safetensors,
    print_output_summary,
    process_component,
    quantization_manifest_fields,
    quantize_component,
    source_download_dir,
    write_split_model,
)
from ..metadata import RecipeMetadata
from ..quantize import read_quantize_config, write_quantize_config
from ..validate import (
    ValidationResult,
    count_layer_indices,
    finish_validation,
    start_validation,
    validate_file_exists,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Upstream publishes each release in its own repository.
VARIANTS: dict[str, str] = {
    "1.0": "wushuang98/Direct3D-V3",
    "1.1": "wushuang98/Direct3D-V3-1.1",
}
DEFAULT_VARIANT = "1.0"
REPO_ID = VARIANTS[DEFAULT_VARIANT]

RESOLUTIONS = (512, 1024, 1536)


def stage_component(resolution: int) -> str:
    """Component name of a cascade stage — upstream's folder name, kept as is."""
    return f"shape_transformers_{resolution}"


COMPONENTS = [stage_component(r) for r in RESOLUTIONS]

WEIGHT_FILES = [f"{comp}/model.safetensors" for comp in COMPONENTS]
STAGE_CONFIG_FILES = [f"{comp}/config.json" for comp in COMPONENTS]
MODEL_INDEX_FILE = "model_index.json"
# MIT: the notice must travel with copies of the weights. Shipped as a pipeline
# file rather than METADATA.license_file, which the project reserves for
# bespoke licences.
LICENSE_FILE = "LICENSE"

# Upstream's own default when model_index.json has no `inference_dtype`
# (direct3d/pipeline.py), and the only two dtypes its pipeline accepts.
DEFAULT_INFERENCE_DTYPE = "float16"
INFERENCE_DTYPES: dict[str, mx.Dtype] = {"float16": mx.float16, "bfloat16": mx.bfloat16}

# What tells the releases apart in their own config files: (transformer blocks
# per stage, inference dtype). Only used to check a label against the files it
# describes; the conversion itself reads both values from the source.
_RELEASE_SIGNATURES: dict[str, tuple[int, str]] = {
    "1.0": (17, "float16"),
    "1.1": (22, "bfloat16"),
}

# 1-based DINOv3 block indices whose normed outputs upstream concatenates into
# the conditioning tokens (DINO_FEATURE_LAYERS in direct3d/models/image_encoder.py).
# Four layers of width 1280 give the denoisers' context_dim of 5120. This lives
# in upstream's code, not in any config file, so it is recorded here.
IMAGE_ENCODER_FEATURE_LAYERS = (4, 8, 16, 32)

# Per-stage parameter counts in millions: (total, transformer-block Linear
# weights, i.e. what --quantize touches). Used by --dry-run only.
_STAGE_PARAMS_M: dict[str, tuple[int, int]] = {
    "1.0": (1247, 867),
    "1.1": (1521, 1120),
}

METADATA = RecipeMetadata(
    name="direct3d-v3",
    source=REPO_ID,
    known_sources=tuple(VARIANTS.values()),
    # Both upstream repos declare MIT; the notice ships as a pipeline file.
    license="mit",
    quantization_scope=(
        "Linear weights of the transformer blocks only (self/cross-attention, MLP and "
        "skip projections of all three stages), leaving the patch and timestep embedders, "
        "the adaLN modulations, the norms and the whole SDF decoder in half precision"
    ),
    links=["Upstream code: https://github.com/DreamTechAI/Direct3D-V3"],
)


def variant_metadata(variant: str) -> RecipeMetadata:
    """The declaration as it applies to one upstream release.

    The first release keeps no variant, so its packs are named after the
    recipe alone (direct3d-v3-mlx), as upstream's repo is (Direct3D-V3); the
    retrain carries its version, as upstream's does (Direct3D-V3-1.1).
    """
    if variant == DEFAULT_VARIANT:
        return METADATA
    return METADATA.for_variant(variant, VARIANTS[variant])


def _model_name(variant: str) -> str:
    return "direct3d-v3" if variant == DEFAULT_VARIANT else f"direct3d-v3-{variant}"


# ---------------------------------------------------------------------------
# Key handling
# ---------------------------------------------------------------------------


def sanitize_key(key: str) -> str:
    """Upstream keys are SparseDiT.state_dict() names and are kept verbatim."""
    return key


def expected_tensor_count(denoiser: dict) -> int:
    """Tensors in one stage's checkpoint, derived from its `denoiser` config.

    Mirrors SparseDiT's constructor: blocks past the middle one take a skip
    connection (skip_linear + skip_norm), and the checkpoints carry no camera
    head. Checked against the harvested upstream headers in the test suite.
    """
    depth = denoiser["depth"]
    per_block = 26  # 3 norms, 2 attentions (7 each), MLP, adaLN modulation
    skip_blocks = depth - depth // 2 - 1
    per_decoder_block = 21  # 2 norms, attention (7), compact proj/unproj, MLP, adaLN
    fixed = 2 + 4 + 2 + 2  # x_embedder, t_embedder, decoder input_proj, final linear
    return (
        depth * per_block
        + skip_blocks * 4
        + denoiser["num_decoder_blocks"] * per_decoder_block
        + fixed
    )


def should_quantize(key: str, weight: mx.array) -> bool:
    """Quantize only Linear weights inside the transformer blocks.

    Keys arrive prefixed with their stage component
    ("shape_transformers_512.blocks.0..."). The decoder is left alone on
    purpose: it writes the SDF values directly, with no VAE downstream to
    absorb quantization error, and its `res_blocks` would otherwise match a
    naive "blocks" substring test.
    """
    if weight.ndim != 2 or not key.endswith(".weight"):
        return False
    bare_key = key.split(".", 1)[1] if "." in key else key
    if not bare_key.startswith("blocks."):
        # x_embedder, t_embedder, decoder.*
        return False
    if "adaLN_modulation" in bare_key or "norm" in bare_key.split(".")[-2]:
        return False
    # blocks.N.attn{1,2}.{to_q,to_k,to_v,out_proj}, blocks.N.mlp.fc{1,2}, blocks.N.skip_linear
    return True


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def inference_dtype_name(model_index: dict) -> str:
    """The dtype upstream runs this release in, validated against what it accepts."""
    name = model_index.get("inference_dtype", DEFAULT_INFERENCE_DTYPE)
    if name not in INFERENCE_DTYPES:
        raise SystemExit(
            f"ERROR: unsupported inference_dtype {name!r} in {MODEL_INDEX_FILE} "
            f"(expected one of {sorted(INFERENCE_DTYPES)})"
        )
    return name


def release_mismatches(variant: str, config: dict) -> list[str]:
    """Ways a built config.json contradicts the release it is labelled as.

    Args:
        variant: Upstream release, a key of VARIANTS.
        config: Output of build_config (or a pack's config.json).

    Returns:
        One readable line per contradiction; empty when the label holds.
    """
    depth, dtype_name = _RELEASE_SIGNATURES[variant]
    problems = []
    for stage in config.get("stages", {}).values():
        got = stage.get("denoiser", {}).get("depth")
        if got != depth:
            problems.append(f"{stage.get('component')} has {got} blocks, expected {depth}")
    if config.get("inference_dtype") != dtype_name:
        problems.append(
            f"inference_dtype is {config.get('inference_dtype')}, expected {dtype_name}"
        )
    return problems


def _check_source_release(variant: str, config: dict, source_dir: Path) -> None:
    """Refuse a local source that is not the release --variant names."""
    problems = release_mismatches(variant, config)
    if not problems:
        return
    matches = [v for v in VARIANTS if not release_mismatches(v, config)]
    hint = (
        f"It matches release {matches[0]}: pass --variant {matches[0]}."
        if matches
        else "It matches no known release."
    )
    raise SystemExit(
        f"ERROR: {source_dir} is not Direct3D-V3 {variant} ({'; '.join(problems)}). {hint}"
    )


def build_config(
    model_index: dict, stage_configs: dict[int, dict], *, variant: str, source: str
) -> dict:
    """Build output config.json: the pipeline index plus every stage's upstream config.

    Args:
        model_index: Upstream model_index.json.
        stage_configs: Resolution -> that stage's upstream config.json
            (resolution, image_size, mc_threshold, denoiser, sampling).
        variant: Upstream release ("1.0" or "1.1").
        source: Upstream repo the weights came from.

    Returns:
        The config dict written to config.json.
    """
    for resolution, stage in stage_configs.items():
        if stage.get("resolution") != resolution:
            raise SystemExit(
                f"ERROR: {stage_component(resolution)}/config.json declares resolution "
                f"{stage.get('resolution')!r}, expected {resolution}"
            )
    return {
        "pipeline": model_index.get("_class_name"),
        "version": variant,
        "source": source,
        # Upstream's root config.json holds only this pointer; kept so the
        # original index stays discoverable the same way.
        "model_index": MODEL_INDEX_FILE,
        "inference_dtype": inference_dtype_name(model_index),
        # Not part of this pack: see the module docstring.
        "image_encoder": model_index.get("image_encoder"),
        "image_encoder_feature_layers": list(IMAGE_ENCODER_FEATURE_LAYERS),
        "stages": {
            str(resolution): {"component": stage_component(resolution), **stage}
            for resolution, stage in stage_configs.items()
        },
    }


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def _banner(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _convert_stage(component: str, source_dir: Path, output_dir: Path, dtype: mx.Dtype) -> int:
    """Convert one stage's denoiser. Returns weight count."""
    _banner(f"Converting {component}")
    path = source_dir / component / "model.safetensors"

    t0 = time.monotonic()
    weights = load_safetensors(path)
    keys = list(weights)
    print(f"  {len(keys)} keys loaded (lazy) in {time.monotonic() - t0:.1f}s")

    t0 = time.monotonic()
    count = process_component(
        weights,
        component,
        keys,
        output_dir,
        component,
        sanitizer=sanitize_key,
        # Upstream stores FP32 and casts every tensor to the inference dtype
        # at load time (load_denoiser); non-float tensors, should one ever
        # appear, are left as they are.
        dtype=lambda _key, weight: dtype if mx.issubdtype(weight.dtype, mx.floating) else None,
    )
    print(f"  Done: {count} weights saved in {time.monotonic() - t0:.1f}s")
    del weights
    gc.collect()
    mx.clear_cache()
    return count


def convert(args) -> None:
    """Convert the three Direct3D-V3 cascade denoisers to MLX split format."""
    variant = args.variant
    repo_id = VARIANTS[variant]
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = default_output_dir(
            _model_name(variant), quantize=args.quantize, bits=args.bits
        )

    if args.dry_run:
        _dry_run(args, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    small_files = [MODEL_INDEX_FILE, *STAGE_CONFIG_FILES, LICENSE_FILE]

    if args.source:
        source_dir = Path(args.source).expanduser()
        print(f"Using local source: {source_dir}")
    else:
        source_dir = source_download_dir(output_dir)
        print(f"Downloading {repo_id} (3 denoisers, FP32)...")
        download_hf_files(repo_id, small_files, source_dir)

    # The configs decide the output dtype, so they are read before any weight.
    model_index = json.loads((source_dir / MODEL_INDEX_FILE).read_text())
    stage_configs = {
        resolution: json.loads(
            (source_dir / stage_component(resolution) / "config.json").read_text()
        )
        for resolution in RESOLUTIONS
    }
    config = build_config(model_index, stage_configs, variant=variant, source=repo_id)
    if args.source:
        # A download comes from the variant's own repo; a local copy may not.
        _check_source_release(variant, config, source_dir)
    dtype = INFERENCE_DTYPES[config["inference_dtype"]]
    print(f"Output dtype: {config['inference_dtype']} (upstream inference dtype)")

    # 1. Denoisers, one at a time: each FP32 file is fetched just before use.
    total_weights = 0
    for component in COMPONENTS:
        if not args.source:
            download_hf_files(repo_id, [f"{component}/model.safetensors"], source_dir)
        total_weights += _convert_stage(component, source_dir, output_dir, dtype)

    # 2. Pipeline files: per-stage configs (flattened), the index, the MIT notice
    _banner("Syncing pipeline files")
    copy_required_files(source_dir, output_dir, small_files, flatten=True)

    # 3. config.json
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))
    print("\nSaved config.json")

    # Manifest written once, after the optional quantization, so `quantized`
    # reflects what actually happened.
    split_info: dict = {
        "format": "split",
        "components": COMPONENTS,
        **variant_metadata(variant).as_split_fields(),
    }

    # 4. Optional quantization
    if args.quantize:
        for component in COMPONENTS:
            quantize_component(
                output_dir,
                component,
                bits=args.bits,
                group_size=args.group_size,
                should_quantize=should_quantize,
            )
        write_quantize_config(output_dir, bits=args.bits, group_size=args.group_size)

    split_info.update(
        quantization_manifest_fields(
            quantized=args.quantize, bits=args.bits, group_size=args.group_size
        )
    )
    write_split_model(output_dir, split_info)

    print(f"\n{'=' * 60}")
    print(f"Conversion complete: {total_weights} total weights")
    print_output_summary(output_dir)
    print("\nDone!")


def _dry_run(args, output_dir: Path) -> None:
    """Print conversion plan without executing anything."""
    variant = args.variant
    print("=" * 60)
    print("DRY RUN — no files will be downloaded or written")
    print("=" * 60)

    print(f"\nSource:     {args.source or VARIANTS[variant] + ' (HuggingFace)'}")
    print(f"Variant:    {variant}")
    print(f"Output dir: {output_dir}")
    print("\nOutput files:")

    total_m, block_linear_m = _STAGE_PARAMS_M[variant]
    # 2 bytes per half-precision parameter; a quantized weight costs `bits`
    # per parameter plus a half-precision scale and bias per group.
    stage_mb = total_m * 2.0
    label = "upstream inference dtype"
    if args.quantize:
        per_param_bytes = args.bits / 8 + 4 / args.group_size
        stage_mb = (total_m - block_linear_m) * 2.0 + block_linear_m * per_param_bytes
        label = f"int{args.bits}"
    for component in COMPONENTS:
        print(f"  {component}.safetensors: ~{fmt_size(stage_mb)} ({label})")
    for component in COMPONENTS:
        print(f"  {component}_config.json")
    print(f"  config.json, {MODEL_INDEX_FILE}, {LICENSE_FILE}, split_model.json")

    print("\nReferenced, not converted:")
    print("  image encoder named in model_index.json (DINOv3 ViT-H+/16, gated upstream)")

    if args.quantize:
        print(f"\nQuantization: int{args.bits}, group_size={args.group_size}")
        print("  Target: transformer-block Linear weights only (all three stages)")
        print("  Kept:   embedders, adaLN modulations, norms, the SDF decoder")

    print(f"\nEstimated output size: ~{fmt_size(stage_mb * len(COMPONENTS))}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate_stage(
    model_dir: Path,
    resolution: int,
    stage: dict,
    dtype_name: str | None,
    result: ValidationResult,
    is_quantized: bool,
) -> None:
    """Validate one stage's denoiser against its own upstream config."""
    component = stage_component(resolution)
    print(f"\n== {component} Weights ==")
    path = model_dir / f"{component}.safetensors"
    denoiser = stage.get("denoiser")
    if not path.exists() or not denoiser:
        return

    weights = load_safetensors(path)
    keys = set(weights)
    prefix = f"{component}."
    result.check(
        all(k.startswith(prefix) for k in keys), f"All keys have '{prefix}' prefix ({len(keys)})"
    )
    bare = {k.removeprefix(prefix) for k in keys}

    depth = denoiser["depth"]
    hidden = denoiser["hidden_size"]
    blocks = count_layer_indices({k for k in bare if k.startswith("blocks.")}, block_key="blocks")
    result.check(blocks == set(range(depth)), f"{depth} transformer blocks (got {len(blocks)})")

    skip_blocks = {int(k.split(".")[1]) for k in bare if k.endswith(".skip_linear.bias")}
    expected_skips = set(range(depth // 2 + 1, depth))
    result.check(
        skip_blocks == expected_skips,
        f"Skip connections on blocks {depth // 2 + 1}..{depth - 1} (got {len(skip_blocks)})",
    )

    decoder_blocks = count_layer_indices(bare, block_key="decoder.res_blocks")
    result.check(
        len(decoder_blocks) == denoiser["num_decoder_blocks"],
        f"{denoiser['num_decoder_blocks']} decoder blocks (got {len(decoder_blocks)})",
    )

    patch_values = denoiser["in_channels"] * denoiser["patch_size"] ** 3
    # Never quantized, so these shapes hold for every pack.
    shapes = {
        "x_embedder.weight": (hidden, patch_values),
        "t_embedder.mlp.0.weight": (hidden * 4, hidden),
        "decoder.input_proj.weight": (denoiser["decoder_hidden_size"], denoiser["in_channels"]),
        "decoder.res_blocks.0.compact_proj.weight": (
            hidden,
            patch_values * denoiser["decoder_hidden_size"],
        ),
    }
    if not is_quantized:
        shapes["blocks.0.attn2.to_k.weight"] = (hidden, denoiser["context_dim"])
    for name, expected in shapes.items():
        tensor = weights.get(prefix + name)
        got = None if tensor is None else tuple(tensor.shape)
        result.check(got == expected, f"{name} is {expected} (got {got})")

    q_norm = weights.get(f"{prefix}blocks.0.attn1.q_norm.weight")
    head_dim = hidden // denoiser["num_heads"]
    result.check(
        q_norm is not None and q_norm.shape == (head_dim,),
        f"QK norm over head_dim {head_dim} (got {None if q_norm is None else q_norm.shape})",
    )

    scales = {k for k in bare if k.endswith(".scales")}
    if is_quantized:
        quantized = {k.removesuffix(".scales") + ".weight" for k in scales}
        result.check(bool(scales), f"Quantized: {len(scales)} .scales keys")
        result.check(
            all(k.removesuffix(".scales") + ".biases" in bare for k in scales),
            "Every .scales has its .biases",
        )
        candidates = {k for k in bare if should_quantize(prefix + k, weights[prefix + k])}
        result.check(
            quantized == candidates,
            f"Quantization covers exactly the transformer-block Linears ({len(quantized)})",
        )
    else:
        result.check(not scales, "No quantization artefacts in an unquantized pack")
        expected = expected_tensor_count(denoiser)
        result.check(
            len(keys) == expected, f"{expected} tensors, as the config implies (got {len(keys)})"
        )

    if dtype_name in INFERENCE_DTYPES:
        dtype = INFERENCE_DTYPES[dtype_name]
        off = [
            k
            for k, v in weights.items()
            if mx.issubdtype(v.dtype, mx.floating) and v.dtype != dtype
        ]
        result.check(not off, f"Float weights are {dtype_name} ({len(off)} are not)")

    print(f"  Total {component} parameters: {sum(v.size for v in weights.values()) / 1e9:.2f}B")
    del weights
    gc.collect()
    mx.clear_cache()


def validate(args) -> None:
    """Validate a converted Direct3D-V3 model."""
    model_dir, result = start_validation(args.model_dir)

    qconfig = read_quantize_config(model_dir)
    is_quantized = qconfig is not None
    if qconfig is not None:
        print(f"Model is quantized: int{qconfig.get('bits', '?')}")

    print("\n== File Structure ==")
    for component in COMPONENTS:
        validate_file_exists(model_dir, f"{component}.safetensors", result)
        validate_file_exists(model_dir, f"{component}_config.json", result)
    for name in ["config.json", "split_model.json", MODEL_INDEX_FILE, LICENSE_FILE]:
        validate_file_exists(model_dir, name, result)

    print("\n== Config Validation ==")
    config: dict = {}
    config_path = model_dir / "config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
    stages = config.get("stages", {})
    result.check(
        set(stages) == {str(r) for r in RESOLUTIONS},
        f"Stage table lists {list(RESOLUTIONS)} (got: {sorted(stages)})",
    )
    dtype_name = config.get("inference_dtype")
    result.check(
        dtype_name in INFERENCE_DTYPES,
        f"inference_dtype is one upstream accepts (got: {dtype_name})",
    )
    version = config.get("version")
    result.check(version in VARIANTS, f"version is a known release (got: {version})")
    if version in VARIANTS:
        problems = release_mismatches(version, config)
        result.check(
            not problems, f"Contents are release {version}" + "".join(f"; {p}" for p in problems)
        )
    result.check(bool(config.get("image_encoder")), "Image encoder reference recorded")
    for resolution in RESOLUTIONS:
        stage = stages.get(str(resolution), {})
        copy_path = model_dir / f"{stage_component(resolution)}_config.json"
        if stage and copy_path.exists():
            upstream = json.loads(copy_path.read_text())
            result.check(
                {k: v for k, v in stage.items() if k != "component"} == upstream,
                f"Stage {resolution} in config.json matches its upstream config copy",
            )

    for resolution in RESOLUTIONS:
        _validate_stage(
            model_dir, resolution, stages.get(str(resolution), {}), dtype_name, result, is_quantized
        )

    finish_validation(result)


# ---------------------------------------------------------------------------
# CLI argument registration
# ---------------------------------------------------------------------------


def add_convert_args(parser) -> None:
    """Add Direct3D-V3 convert arguments to a parser."""
    parser.add_argument(
        "--variant",
        choices=sorted(VARIANTS),
        default=DEFAULT_VARIANT,
        help=(
            "Upstream release: '1.0' (wushuang98/Direct3D-V3, default) or "
            "'1.1' (wushuang98/Direct3D-V3-1.1, the 22-block retrain)"
        ),
    )
    add_source_arg(
        parser,
        help=(
            "Local copy of the upstream repo (model_index.json, LICENSE, "
            "shape_transformers_*/). Refused if it does not match --variant. "
            "Default: download"
        ),
    )
    add_common_convert_args(
        parser,
        output_default="./models/direct3d-v3[-1.1]-mlx[-q<bits>]",
        quantize_help="Quantize the three denoisers' transformer blocks after conversion",
        dry_run_help="Preview conversion plan without downloading or writing anything",
    )


def add_validate_args(parser) -> None:
    """Add Direct3D-V3 validate arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Path to converted model directory")


def add_split_args(parser) -> None:
    """Add Direct3D-V3 split arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Model directory")


def split(args) -> None:
    """No-op: upstream ships one file per stage and conversion keeps it that way."""
    print("Direct3D-V3 is already split by stage during conversion.")
    print("No further splitting needed.")
