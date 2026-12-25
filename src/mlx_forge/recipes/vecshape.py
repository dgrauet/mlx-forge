"""VecShape conversion recipe.

Converts wushuang98/VecShape to MLX split format. VecShape generates a coarse
3D mesh from a single image and is the stage-1 generator of the Direct3D-V3
pipeline (see the direct3d-v3 recipe for the refinement cascade):

  - dit          — VecSetDiT, a velocity-prediction transformer over a set of
                   shape latents, conditioned on DINOv2 image tokens
  - vae_decoder  — ShapeVAEDecoder: a transformer over the latents plus the
                   `field` head that reads a signed scalar field at query points

Only the decoder half of the VAE is published; there is no encoder to convert.

Every parameter is a Linear weight, a bias or a norm vector — no convolution,
so nothing is transposed. Keys are kept verbatim: upstream loads both files
with `strict=True`, and the nn.Sequential indices (`ff.0/.2`,
`t_embedder.mlp.0/.2`, `field.outlayer.0/.1`) are part of those names.

Dtypes follow what upstream's pipeline does at load time (vecshape/pipeline.py):

  - dit: every nn.Linear is cast to float16 on CPU ("keep normalization
    weights in FP32 for autocast"), so Linear weights and biases are stored as
    float16 and LayerNorm / RMSNorm vectors stay float32.
  - vae_decoder: loaded as stored and only run under float16 autocast, so it
    is kept in float32.

Not converted:
  - The image encoder. model_index.json names facebook/dinov2-large; the pack
    references it rather than redistributing it.
  - The background remover (ZhengPeng7/BiRefNet), named in upstream's code.

Usage:
    mlx-forge convert vecshape
    mlx-forge convert vecshape --quantize --bits 8
    mlx-forge validate vecshape models/vecshape-mlx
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

REPO_ID = "wushuang98/VecShape"

DIT = "dit"
VAE_DECODER = "vae_decoder"
# Upstream's folder names, kept as component names.
COMPONENTS = [DIT, VAE_DECODER]

WEIGHT_FILES = [f"{comp}/model.safetensors" for comp in COMPONENTS]
COMPONENT_CONFIG_FILES = [f"{comp}/config.json" for comp in COMPONENTS]
MODEL_INDEX_FILE = "model_index.json"
# MIT: the notice must travel with copies of the weights. Shipped as a pipeline
# file rather than METADATA.license_file, which the project reserves for
# bespoke licences.
LICENSE_FILE = "LICENSE"

# torch.autocast("cuda", torch.float16) around every phase of upstream's pipeline.
AUTOCAST_DTYPE = "float16"
# What each component's tensors are stored as: see the module docstring.
WEIGHT_DTYPES: dict[str, dict[str, str]] = {
    DIT: {"linear": "float16", "norm": "float32"},
    VAE_DECODER: {"linear": "float32", "norm": "float32"},
}
_MX_DTYPES: dict[str, mx.Dtype] = {"float16": mx.float16, "float32": mx.float32}

# Hard-coded in upstream's vecshape/utils/image.py, not in any config file.
BACKGROUND_REMOVER = "ZhengPeng7/BiRefNet"

# Parameter counts in millions, used by --dry-run only: the DiT's total, the
# part of it --quantize touches, and the decoder's total.
_DIT_PARAMS_M = 3764
_DIT_QUANTIZED_PARAMS_M = 3687
_VAE_DECODER_PARAMS_M = 595

METADATA = RecipeMetadata(
    name="vecshape",
    source=REPO_ID,
    # The upstream weights repo declares MIT; the notice ships as a pipeline file.
    license="mit",
    quantization_scope=(
        "Linear weights of the DiT layers only (self/cross-attention, feed-forward and "
        "skip projections), leaving the latent and timestep embedders, the output "
        "projection, the norms and the whole VAE decoder untouched"
    ),
    links=["Upstream code: https://github.com/DreamTechAI/VecShape"],
)


# ---------------------------------------------------------------------------
# Key handling
# ---------------------------------------------------------------------------


def sanitize_key(key: str) -> str:
    """Upstream keys are the modules' state_dict() names and are kept verbatim."""
    return key


def is_norm_key(key: str) -> bool:
    """Whether a DiT key belongs to a LayerNorm / RMSNorm rather than a Linear.

    Every norm module of VecSetDiT is named `norm0..2`, `*_norm`; no Linear
    is. Not meant for the decoder, whose `field.outlayer.0` is a LayerNorm
    inside an nn.Sequential — the decoder is never cast, so it never needs it.
    """
    parts = key.split(".")
    return len(parts) >= 2 and "norm" in parts[-2]


def dit_tensor_count(config: dict) -> int:
    """Tensors in the DiT checkpoint, derived from dit/config.json.

    Mirrors VecSetDiT's constructor: layers past the middle one take a skip
    connection (skip_linear + skip_norm). Checked against the harvested
    upstream header in the test suite.
    """
    depth = config["depth"]
    per_layer = 24  # 3 norms, 2 attentions (7 each), feed-forward
    skip_layers = depth - depth // 2 - 1
    fixed = 2 + 4 + 2 + 2  # x_embedder, t_embedder, output_norm, out_proj
    return depth * per_layer + skip_layers * 4 + fixed


def vae_decoder_tensor_count(architecture: dict) -> int:
    """Tensors in the decoder checkpoint, derived from its `architecture` config."""
    per_block = 15  # 4 norms, packed QKV, attention output, feed-forward
    field = 24  # coordinate input, 6 norms, query, key_value, output, feed-forward, readout
    return architecture["depth"] * per_block + field + 2  # + x_embedder


def should_quantize(key: str, weight: mx.array) -> bool:
    """Quantize only Linear weights inside the DiT layers.

    Keys arrive prefixed with their component ("dit.layers.0..."). The VAE
    decoder is left alone: it is a quarter of the pack, and its field head picks
    keys by top-k over attention correlations, with nothing downstream to
    absorb quantization error.
    """
    if weight.ndim != 2 or not key.endswith(".weight"):
        return False
    component, _, bare_key = key.partition(".")
    if component != DIT or not bare_key.startswith("layers."):
        # x_embedder, t_embedder, out_proj, and everything in vae_decoder
        return False
    # layers.N.{self,cross}_attn.{query,key,value,output}, layers.N.ff.{0,2}, layers.N.skip_linear
    return not is_norm_key(bare_key)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def build_config(model_index: dict, dit: dict, vae_decoder: dict, *, source: str) -> dict:
    """Build output config.json: the pipeline index plus both components' upstream configs.

    Args:
        model_index: Upstream model_index.json.
        dit: Upstream dit/config.json (VecSetDiT constructor arguments).
        vae_decoder: Upstream vae_decoder/config.json (architecture, latent
            scale/shift, mesh extraction settings).
        source: Upstream repo the weights came from.

    Returns:
        The config dict written to config.json.
    """
    conditioning = model_index.get("conditioning", {})
    return {
        "pipeline": model_index.get("_class_name"),
        "source": source,
        # Upstream's root config.json holds only this pointer; kept so the
        # original index stays discoverable the same way.
        "model_index": MODEL_INDEX_FILE,
        "components": list(COMPONENTS),
        "autocast_dtype": AUTOCAST_DTYPE,
        "weight_dtypes": WEIGHT_DTYPES,
        # Not part of this pack: see the module docstring.
        "image_encoder": conditioning.get("model"),
        "background_remover": BACKGROUND_REMOVER,
        "conditioning": conditioning,
        "sampling": model_index.get("sampling", {}),
        DIT: dit,
        VAE_DECODER: vae_decoder,
    }


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def _banner(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def _target_dtype(component: str, key: str, weight: mx.array) -> mx.Dtype | None:
    """The stored dtype of one upstream tensor, or None to leave it as it is."""
    if not mx.issubdtype(weight.dtype, mx.floating):
        return None
    kind = "norm" if component == DIT and is_norm_key(key) else "linear"
    return _MX_DTYPES[WEIGHT_DTYPES[component][kind]]


def _convert_component(component: str, source_dir: Path, output_dir: Path) -> int:
    """Convert one component. Returns weight count."""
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
        dtype=lambda key, weight: _target_dtype(component, key, weight),
    )
    print(f"  Done: {count} weights saved in {time.monotonic() - t0:.1f}s")
    del weights
    gc.collect()
    mx.clear_cache()
    return count


def convert(args) -> None:
    """Convert the VecShape DiT and VAE decoder to MLX split format."""
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = default_output_dir("vecshape", quantize=args.quantize, bits=args.bits)

    if args.dry_run:
        _dry_run(args, output_dir)
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    small_files = [MODEL_INDEX_FILE, *COMPONENT_CONFIG_FILES, LICENSE_FILE]

    if args.source:
        source_dir = Path(args.source).expanduser()
        print(f"Using local source: {source_dir}")
    else:
        source_dir = source_download_dir(output_dir)
        print(f"Downloading {REPO_ID} (DiT + VAE decoder, FP32)...")
        download_hf_files(REPO_ID, small_files, source_dir)

    model_index = json.loads((source_dir / MODEL_INDEX_FILE).read_text())
    config = build_config(
        model_index,
        json.loads((source_dir / DIT / "config.json").read_text()),
        json.loads((source_dir / VAE_DECODER / "config.json").read_text()),
        source=REPO_ID,
    )

    # 1. Components, one at a time: each FP32 file is fetched just before use.
    total_weights = 0
    for component in COMPONENTS:
        if not args.source:
            download_hf_files(REPO_ID, [f"{component}/model.safetensors"], source_dir)
        total_weights += _convert_component(component, source_dir, output_dir)

    # 2. Pipeline files: per-component configs (flattened), the index, the MIT notice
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
        **METADATA.as_split_fields(),
    }

    # 4. Optional quantization (DiT only)
    if args.quantize:
        quantize_component(
            output_dir,
            DIT,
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
    print("=" * 60)
    print("DRY RUN — no files will be downloaded or written")
    print("=" * 60)

    print(f"\nSource:     {args.source or REPO_ID + ' (HuggingFace)'}")
    print(f"Output dir: {output_dir}")
    print("\nOutput files:")

    # 2 bytes per float16 parameter (the norms' float32 vectors are negligible);
    # a quantized weight costs `bits` per parameter plus a float16 scale and
    # bias per group.
    dit_mb = _DIT_PARAMS_M * 2.0
    dit_label = "float16 Linears, float32 norms"
    if args.quantize:
        per_param_bytes = args.bits / 8 + 4 / args.group_size
        dit_mb = (
            _DIT_PARAMS_M - _DIT_QUANTIZED_PARAMS_M
        ) * 2.0 + _DIT_QUANTIZED_PARAMS_M * per_param_bytes
        dit_label = f"int{args.bits}"
    vae_mb = _VAE_DECODER_PARAMS_M * 4.0
    print(f"  {DIT}.safetensors: ~{fmt_size(dit_mb)} ({dit_label})")
    print(f"  {VAE_DECODER}.safetensors: ~{fmt_size(vae_mb)} (float32, as upstream)")
    for component in COMPONENTS:
        print(f"  {component}_config.json")
    print(f"  config.json, {MODEL_INDEX_FILE}, {LICENSE_FILE}, split_model.json")

    print("\nReferenced, not converted:")
    print("  image encoder named in model_index.json (facebook/dinov2-large)")
    print(f"  background remover ({BACKGROUND_REMOVER})")

    if args.quantize:
        print(f"\nQuantization: int{args.bits}, group_size={args.group_size}")
        print("  Target: Linear weights of the DiT layers only")
        print("  Kept:   DiT embedders, output projection and norms; the VAE decoder")

    print(f"\nEstimated output size: ~{fmt_size(dit_mb + vae_mb)}")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _load_component(
    model_dir: Path, component: str, result: ValidationResult
) -> tuple[dict[str, mx.array], set[str]] | None:
    """Load a component and check its key prefix. Returns (weights, bare keys)."""
    path = model_dir / f"{component}.safetensors"
    if not path.exists():
        return None
    weights = load_safetensors(path)
    prefix = f"{component}."
    result.check(
        all(k.startswith(prefix) for k in weights),
        f"All keys have '{prefix}' prefix ({len(weights)})",
    )
    return weights, {k.removeprefix(prefix) for k in weights}


def _check_shapes(
    weights: dict[str, mx.array],
    prefix: str,
    shapes: dict[str, tuple[int, ...]],
    result: ValidationResult,
) -> None:
    for name, expected in shapes.items():
        tensor = weights.get(prefix + name)
        got = None if tensor is None else tuple(tensor.shape)
        result.check(got == expected, f"{name} is {expected} (got {got})")


def _validate_dit(
    model_dir: Path, config: dict, result: ValidationResult, is_quantized: bool
) -> None:
    """Validate the DiT against upstream's dit/config.json."""
    print(f"\n== {DIT} Weights ==")
    loaded = _load_component(model_dir, DIT, result)
    if loaded is None or not config:
        return
    weights, bare = loaded
    prefix = f"{DIT}."

    depth, width = config["depth"], config["width"]
    layers = count_layer_indices({k for k in bare if k.startswith("layers.")}, block_key="layers")
    result.check(layers == set(range(depth)), f"{depth} DiT layers (got {len(layers)})")

    skip_layers = {int(k.split(".")[1]) for k in bare if k.endswith(".skip_linear.bias")}
    expected_skips = set(range(depth // 2 + 1, depth))
    result.check(
        skip_layers == expected_skips,
        f"Skip connections on layers {depth // 2 + 1}..{depth - 1} (got {len(skip_layers)})",
    )

    hidden = int(width * config["mlp_ratio"])
    # Never quantized, so these shapes hold for every pack.
    shapes: dict[str, tuple[int, ...]] = {
        "x_embedder.weight": (width, config["latent_dim"]),
        "t_embedder.mlp.0.weight": (hidden, width),
        "out_proj.weight": (config["latent_dim"], width),
        "layers.0.self_attn.query_norm.weight": (width // config["heads"],),
    }
    if not is_quantized:
        shapes["layers.0.cross_attn.key.weight"] = (width, config["context_width"])
        shapes["layers.0.ff.0.weight"] = (hidden, width)
    _check_shapes(weights, prefix, shapes, result)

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
            f"Quantization covers exactly the DiT-layer Linears ({len(quantized)})",
        )
    else:
        result.check(not scales, "No quantization artefacts in an unquantized pack")
        expected = dit_tensor_count(config)
        result.check(
            len(bare) == expected, f"{expected} tensors, as the config implies (got {len(bare)})"
        )

    # Upstream's load-time cast: Linears in float16, norms left in float32.
    quant_parts = (".scales", ".biases")
    norm_off = [k for k in bare if is_norm_key(k) and weights[prefix + k].dtype != mx.float32]
    result.check(not norm_off, f"Norm vectors are float32 ({len(norm_off)} are not)")
    linear_off = [
        k
        for k in bare
        if not is_norm_key(k)
        and not k.endswith(quant_parts)
        and mx.issubdtype(weights[prefix + k].dtype, mx.floating)
        and weights[prefix + k].dtype != mx.float16
    ]
    result.check(not linear_off, f"Linear tensors are float16 ({len(linear_off)} are not)")

    print(f"  Total {DIT} parameters: {sum(v.size for v in weights.values()) / 1e9:.2f}B")
    del weights
    gc.collect()
    mx.clear_cache()


def _validate_vae_decoder(model_dir: Path, config: dict, result: ValidationResult) -> None:
    """Validate the VAE decoder against upstream's vae_decoder/config.json."""
    print(f"\n== {VAE_DECODER} Weights ==")
    loaded = _load_component(model_dir, VAE_DECODER, result)
    architecture = config.get("architecture")
    if loaded is None or not architecture:
        return
    weights, bare = loaded
    prefix = f"{VAE_DECODER}."

    depth, width = architecture["depth"], architecture["width"]
    blocks = count_layer_indices(
        {k for k in bare if k.startswith("transformer.")}, block_key="transformer"
    )
    result.check(blocks == set(range(depth)), f"{depth} decoder blocks (got {len(blocks)})")
    result.check(any(k.startswith("field.") for k in bare), "Field head present")

    # 3 coordinates, each as itself plus a sine and a cosine per frequency.
    fourier_dim = 3 * (2 * architecture["num_frequencies"] + 1)
    head_dim = width // architecture["heads"]
    _check_shapes(
        weights,
        prefix,
        {
            "x_embedder.weight": (width, architecture["latent_dim"]),
            "transformer.0.packed.weight": (3 * width, width),
            "transformer.0.query_norm.weight": (head_dim,),
            "field.coordinate_input.weight": (width, fourier_dim),
            "field.key_value.weight": (2 * width, width),
            "field.outlayer.1.weight": (1, width),
        },
        result,
    )

    result.check(not any(k.endswith(".scales") for k in bare), "The VAE decoder is never quantized")
    expected = vae_decoder_tensor_count(architecture)
    result.check(
        len(bare) == expected, f"{expected} tensors, as the config implies (got {len(bare)})"
    )
    off = [k for k, v in weights.items() if v.dtype != mx.float32]
    result.check(not off, f"All tensors are float32, as upstream ({len(off)} are not)")

    print(f"  Total {VAE_DECODER} parameters: {sum(v.size for v in weights.values()) / 1e9:.2f}B")
    del weights
    gc.collect()
    mx.clear_cache()


def validate(args) -> None:
    """Validate a converted VecShape model."""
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
    result.check(
        config.get("components") == COMPONENTS,
        f"Components are {COMPONENTS} (got: {config.get('components')})",
    )
    result.check(bool(config.get("image_encoder")), "Image encoder reference recorded")
    result.check(
        config.get("weight_dtypes") == WEIGHT_DTYPES, "Weight dtypes recorded as converted"
    )
    for component in COMPONENTS:
        copy_path = model_dir / f"{component}_config.json"
        if copy_path.exists():
            result.check(
                config.get(component) == json.loads(copy_path.read_text()),
                f"{component} in config.json matches its upstream config copy",
            )
    dit_config = config.get(DIT, {})
    architecture = config.get(VAE_DECODER, {}).get("architecture", {})
    if dit_config and architecture:
        result.check(
            dit_config.get("latent_dim") == architecture.get("latent_dim"),
            f"DiT and VAE decoder agree on latent_dim {dit_config.get('latent_dim')}",
        )

    _validate_dit(model_dir, dit_config, result, is_quantized)
    _validate_vae_decoder(model_dir, config.get(VAE_DECODER, {}), result)

    finish_validation(result)


# ---------------------------------------------------------------------------
# CLI argument registration
# ---------------------------------------------------------------------------


def add_convert_args(parser) -> None:
    """Add VecShape convert arguments to a parser."""
    add_source_arg(
        parser,
        help=(
            "Local copy of the upstream repo (model_index.json, LICENSE, dit/, "
            "vae_decoder/). Default: download"
        ),
    )
    add_common_convert_args(
        parser,
        output_default="./models/vecshape-mlx[-q<bits>]",
        quantize_help="Quantize the DiT layers after conversion (the VAE decoder is kept)",
        dry_run_help="Preview conversion plan without downloading or writing anything",
    )


def add_validate_args(parser) -> None:
    """Add VecShape validate arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Path to converted model directory")


def add_split_args(parser) -> None:
    """Add VecShape split arguments to a parser."""
    parser.add_argument("model_dir", type=str, help="Model directory")


def split(args) -> None:
    """No-op: upstream ships one file per component and conversion keeps it that way."""
    print("VecShape is already split by component during conversion.")
    print("No further splitting needed.")
