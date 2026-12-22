# Direct3D-V3

[wushuang98/Direct3D-V3](https://huggingface.co/wushuang98/Direct3D-V3) — image-to-3D geometry by diffusion directly on SDF voxels, with no VAE. A coarse mesh is refined through a cascade of three sparse diffusion transformers, one per voxel resolution (512³, 1024³, 1536³), each conditioned on DINOv3 features of the reference image.

> MLX Forge converts the three cascade denoisers in a single pass: shape_transformers_512, shape_transformers_1024, shape_transformers_1536. The image encoder is **referenced**, not converted — see [Not converted](#not-converted).

Status: **Experimental** — the 1.1 pack is consumed by the [Direct3D-V3-mlx](https://github.com/dgrauet/Direct3D-V3-mlx) port; the 1.0 pack and quantized packs have not been run through it.

## Quick Start

```bash
# Convert the first release (~15 GB of FP32 denoisers to download)
mlx-forge convert direct3d-v3

# Convert the 1.1 retrain (wushuang98/Direct3D-V3-1.1, ~18 GB)
mlx-forge convert direct3d-v3 --variant 1.1

# Convert + quantize the transformer blocks of the three stages
mlx-forge convert direct3d-v3 --quantize --bits 8

# Preview what will happen
mlx-forge convert direct3d-v3 --dry-run

# Validate
mlx-forge validate direct3d-v3 models/direct3d-v3-mlx
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--variant` | `1.0` | Upstream release: `1.0` (`wushuang98/Direct3D-V3`) or `1.1` (`wushuang98/Direct3D-V3-1.1`) |
| `--source` | download | Local copy of the upstream repo; refused if it does not match `--variant` |
| `--output` | `models/direct3d-v3[-1.1]-mlx[-q<bits>]` | Output directory |
| `--quantize` | off | Quantize the transformer blocks of the three denoisers |
| `--bits` | `8` | Quantization bits |
| `--group-size` | `64` | Quantization group size |
| `--dry-run` | off | Preview plan without downloading or writing |

## Variants

Upstream publishes each release in its own repository, and the recipe follows: one pack per release.

| | `1.0` | `1.1` |
|---|---|---|
| Upstream repo | `wushuang98/Direct3D-V3` | `wushuang98/Direct3D-V3-1.1` |
| Transformer blocks | 17 | 22 |
| Decoder hidden size | 8 | 4 |
| Parameters per stage | 1.25B | 1.52B |
| Tensors per stage | 526 | 664 |
| Inference dtype | float16 (upstream default) | bfloat16 (`inference_dtype` in `model_index.json`) |
| Output directory | `models/direct3d-v3-mlx` | `models/direct3d-v3-1.1-mlx` |

Upstream's inference code defaults to 1.1 since 2026-12-11. The conversion is not hard-coded to either: block counts, widths and the output dtype are read from the release's own config files. The block count and dtype above are only used to check the label: `convert` refuses a `--source` that is not the release `--variant` names, and `validate` fails a pack whose contents contradict its `version`.

## Architecture

```
 wushuang98/Direct3D-V3[-1.1]
 ├── shape_transformers_512/model.safetensors   (FP32) ─► shape_transformers_512.safetensors
 ├── shape_transformers_1024/model.safetensors  (FP32) ─► shape_transformers_1024.safetensors
 ├── shape_transformers_1536/model.safetensors  (FP32) ─► shape_transformers_1536.safetensors
 ├── shape_transformers_*/config.json                  ─► shape_transformers_*_config.json (verbatim)
 ├── model_index.json                                  ─► copied (names the image encoder)
 ├── config.json                                       ─► superseded by the generated config.json
 └── LICENSE                                           ─► copied (MIT notice)
```

Each stage is a `SparseDiT` over the occupied voxel patches of the previous stage's mesh:

- `x_embedder` — Linear over a flattened SDF patch (`in_channels × patch_size³` = 512 values per token).
- `t_embedder` — sinusoidal timestep embedding through a two-layer MLP.
- `blocks.N` — windowed self-attention (`attn1`, half the heads on a shifted window, 3D RoPE, RMS-normed Q/K), cross-attention on the image tokens (`attn2`, `context_dim` 5120), MLP, adaLN modulation. Blocks past the middle one take a U-ViT skip connection (`skip_linear`, `skip_norm`).
- `decoder` — a `PixelAttentionDecoder` that turns each token back into `patch_size³` SDF values: per-voxel features of width `decoder_hidden_size`, mixed through a compact projection, window attention and a per-voxel MLP.

The three stages share one architecture and one key set; they differ in `window_size` / `shift_window` (32/16, 64/32, 96/48) and, for the 512 stage, `mc_threshold`.

`config.json` carries the pipeline class, the release, the inference dtype, the image-encoder reference and a `stages` table: each resolution maps to its component plus that stage's full upstream config (`denoiser`, `sampling`, `image_size`, `mc_threshold`).

## Key mapping

None. Upstream loads each checkpoint with `strict=True` against `SparseDiT.state_dict()`, so the names are the module tree itself and are kept verbatim under the component prefix (`shape_transformers_512.blocks.0.attn1.to_q.weight`). The `nn.Sequential` indices in `adaLN_modulation.1` and `t_embedder.mlp.0` / `.2` are part of those names.

Every parameter is a Linear weight, a bias or a norm vector. There is no convolution, so nothing is transposed.

## Dtype

Upstream stores FP32 and casts every tensor to the pipeline's dtype when loading (`load_denoiser`). The recipe applies that same cast at conversion time: `inference_dtype` from `model_index.json`, or float16 when the key is absent, which is upstream's own fallback and the case of the first release. Upstream evaluates its norms in float32 regardless of the weight dtype; a port should do the same.

## Not converted

- **Image encoder** — `model_index.json` names `facebook/dinov3-vith16plus-pretrain-lvd1689m`, a gated repo under the DINOv3 licence. The pack records the reference (`config.json` → `image_encoder`) instead of redistributing it. Upstream concatenates the normed outputs of blocks 4, 8, 16 and 32 (1-based) into the conditioning tokens — 4 × 1280 = 5120, the denoisers' `context_dim`. That list lives in upstream's code (`DINO_FEATURE_LAYERS`), not in a config file, so it is recorded as `image_encoder_feature_layers`.
- **VecShape** — the stage-1 coarse mesh generator lives in its own repo (`wushuang98/VecShape`) and has its own recipe: [vecshape](vecshape.md).
- `assets/` — example inputs for the demo.

## Licence

MIT, as both upstream repos declare. The pack ships upstream's `LICENSE` next to the weights, checked by `validate`.

## Quantization

Only Linear weights inside `blocks.N`: self- and cross-attention `to_q` / `to_k` / `to_v` / `out_proj`, both MLP Linears and `skip_linear` — about 70% of each stage's parameters. The patch and timestep embedders, the adaLN modulations, the norms and the whole decoder stay in half precision: the decoder writes SDF values directly, with no VAE downstream to absorb quantization error.

The scope is unvalidated against a reference: no quantized pack has been compared with upstream's output yet.
