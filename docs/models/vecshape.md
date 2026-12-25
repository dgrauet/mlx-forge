# VecShape

[wushuang98/VecShape](https://huggingface.co/wushuang98/VecShape) — single-image coarse mesh generation: a diffusion transformer denoises a set of shape latents conditioned on DINOv2 features of the image, and a VAE decoder turns those latents into a signed scalar field from which the mesh is extracted. It is the stage-1 generator of the [Direct3D-V3](direct3d-v3.md) pipeline, which refines its output.

> MLX Forge converts both published sub-models in a single pass: dit, vae_decoder. The image encoder and the background remover are **referenced**, not converted — see [Not converted](#not-converted).

Status: **Experimental** — the unquantized pack is consumed by the [VecShape-mlx](https://github.com/dgrauet/VecShape-mlx) port; quantized packs have not been run through it.

## Quick Start

```bash
# Convert (~17 GB of FP32 weights to download)
mlx-forge convert vecshape

# Convert + quantize the DiT layers
mlx-forge convert vecshape --quantize --bits 8

# Preview what will happen
mlx-forge convert vecshape --dry-run

# Validate
mlx-forge validate vecshape models/vecshape-mlx
```

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` | download | Local copy of the upstream repo |
| `--output` | `models/vecshape-mlx[-q<bits>]` | Output directory |
| `--quantize` | off | Quantize the DiT layers (the VAE decoder is kept) |
| `--bits` | `8` | Quantization bits |
| `--group-size` | `64` | Quantization group size |
| `--dry-run` | off | Preview plan without downloading or writing |

## Architecture

```
 wushuang98/VecShape
 ├── dit/model.safetensors          (FP32, 15.1 GB) ─► dit.safetensors
 ├── vae_decoder/model.safetensors  (FP32, 2.4 GB)  ─► vae_decoder.safetensors
 ├── dit/config.json                                ─► dit_config.json (verbatim)
 ├── vae_decoder/config.json                        ─► vae_decoder_config.json (verbatim)
 ├── model_index.json                               ─► copied (conditioning + sampling defaults)
 ├── config.json                                    ─► superseded by the generated config.json
 └── LICENSE                                        ─► copied (MIT notice)
```

| | `dit` | `vae_decoder` |
|---|---|---|
| Upstream class | `VecSetDiT` | `ShapeVAEDecoder` |
| Parameters | 3.76B | 595M |
| Tensors | 658 | 326 |
| Width / heads / depth | 3072 / 24 / 25 | 1536 / 24 / 20 |

`dit` — velocity-prediction transformer over `num_latents` tokens of width `latent_dim` 64:

- `x_embedder` — Linear from the latent to the model width.
- `t_embedder` — sinusoidal timestep embedding through a two-layer MLP; the result is prepended to the sequence as one extra token.
- `layers.N` — self-attention, cross-attention on the image tokens (`context_width` 1024), feed-forward, each behind a LayerNorm (`norm0` / `norm1` / `norm2`). Query and key are RMS-normed per head. Layers past the middle one take a U-ViT skip connection (`skip_linear`, `skip_norm`).
- `output_norm`, `out_proj` — back to `latent_dim`.

`vae_decoder` — only the decoder half of the VAE is published:

- `x_embedder`, `transformer.N` — self-attention blocks over the latents; one `packed` Linear emits query, key and value together.
- `field` — the `GeoDecoder` head that reads the scalar field at query points: Fourier-embedded coordinates (`coordinate_input`), one cross-attention onto the shape features (`query`, `key_value`), feed-forward, and the `outlayer` readout (LayerNorm + Linear to one value).

`config.json` carries the pipeline class, the component list, the stored dtypes, the image-encoder and background-remover references, upstream's `conditioning` and `sampling` blocks, and each component's full upstream config under its own name (`dit`, `vae_decoder` — the latter with `architecture`, `latent_scale`, `latent_shift` and the `mesh` extraction settings).

## Key mapping

None. Upstream loads both files with `strict=True`, so the names are the module trees themselves and are kept verbatim under the component prefix (`dit.layers.0.self_attn.query.weight`, `vae_decoder.field.key_value.weight`). The `nn.Sequential` indices in `ff.0` / `ff.2`, `t_embedder.mlp.0` / `.2` and `field.outlayer.0` / `.1` are part of those names.

Every parameter is a Linear weight, a bias or a norm vector. There is no convolution, so nothing is transposed.

Two things a port must reproduce from upstream's code, since no weight transform can do it:

- **DiT attention is head-interleaved.** `Attention.unpack` concatenates the query / key / value projections along the feature axis, splits that into heads, then splits each head into the streams. A projection's output is therefore not `heads × head_dim` in the usual order; follow `vecshape/models/vecset_dit.py` exactly. Cross-attention does the same for key and value only.
- **Packed projections in the decoder.** `transformer.N.packed` yields `(heads, 3 × head_dim)` chunks split into query / key / value per head; `field.key_value` yields `(heads, 2 × head_dim)` chunks.

## Dtype

The recipe stores each component as upstream's pipeline holds it after loading (`vecshape/pipeline.py`):

- **`dit`** — upstream casts every `nn.Linear` to float16 and leaves the norms alone ("keep normalization weights in FP32 for autocast"). Linear weights and biases are stored as float16; LayerNorm and RMSNorm vectors stay float32.
- **`vae_decoder`** — loaded as stored and never cast, so it stays float32.

Upstream then runs every phase under `torch.autocast("cuda", torch.float16)`, recorded as `autocast_dtype` in `config.json`; the per-component storage is recorded as `weight_dtypes`.

## Not converted

- **Image encoder** — `model_index.json` names `facebook/dinov2-large` at 518 px. The pack records the reference (`config.json` → `image_encoder`, `conditioning`) instead of redistributing it. Upstream feeds the DiT the encoder's `last_hidden_state`, and zeros of the same shape as the unconditional branch.
- **Background remover** — `ZhengPeng7/BiRefNet`, hard-coded in upstream's `vecshape/utils/image.py`; recorded as `background_remover`.

## Licence

MIT, as the upstream weights repo declares. The pack ships upstream's `LICENSE` next to the weights, checked by `validate`.

Upstream's *code* repository additionally carries a `NOTICE`: the region attention in `vecshape/models/decoder.py` and the hierarchical grid evaluation in `vecshape/utils/mesh.py` are adapted from FlashVDM and stay under the Tencent Hunyuan FlashVDM Community License. That concerns a port of the inference code, not these weights, and the notice is not part of the weights repo.

## Quantization

Only Linear weights inside `dit.layers.N`: self- and cross-attention `query` / `key` / `value` / `output`, both feed-forward Linears and `skip_linear` — about 98% of the DiT's parameters. The latent and timestep embedders, the output projection and the norms keep their dtype.

The VAE decoder is never quantized: it is about a quarter of the unquantized pack, and its field head selects keys by top-k over attention correlations, with nothing downstream to absorb the error.

The scope is unvalidated against a reference: no quantized pack has been compared with upstream's output yet.
