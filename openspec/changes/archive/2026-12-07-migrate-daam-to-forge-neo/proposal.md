# Proposal

## Why

The DAAM extension imports `ldm.*`, `sgm.*`, and `modules.sd_hijack_*` modules that no longer exist in forge-neo, so the script cannot import or run. Forge-neo replaced the old model architecture with `ForgeDiffusionEngine`, `ClipEngine` text processing, and a new `CrossAttention` module. This change makes the DAAM attention-heatmap script work again against forge-neo for SD 1.5 and SDXL models.

## What Changes

- **BREAKING** Remove all `ldm.*`, `sgm.*`, `modules.sd_hijack_clip`, and `modules.sd_hijack_open_clip` imports. These modules do not exist in forge-neo.
- Use the forge-neo text processing engine (`ClipEngine`) for prompt tokenization and parsing instead of the old `FrozenCLIPEmbedder` / `FrozenOpenCLIPEmbedder` / `GeneralConditioner` embedder objects.
- Drop the OpenCLIP code path. Forge-neo always uses the standard CLIP tokenizer, so only the standard-CLIP path remains.
- Access the UNet via `p.sd_model.forge_objects.unet.model.diffusion_model` instead of `p.sd_model.model.diffusion_model`.
- Rewrite the cross-attention hook (`UNetCrossAttentionHooker._forward` / `_hooked_attention`) to match the new `CrossAttention.forward(x, context=None, value=None, mask=None, transformer_options={})` signature, and replace the removed `self.scale` attribute with `self.dim_head ** -0.5`.
- Compute the cross-attention context size per model: SD 1.5 uses `calc_context_size(n)`, SDXL uses `2 * calc_context_size(n)` because its cross-attention context concatenates the clip_l and clip_g encodings.
- Update `PromptAnalyzer` to accept a `ClipEngine` and derive its `tokens`, `multipliers`, `fixes`, and `used_custom_terms` from the new chunk-based API.

## Capabilities

### New Capabilities
- `daam-forge-neo`: DAAM attention-heatmap tracing runs against forge-neo diffusion engines for SD 1.5 and SDXL, producing per-word attention heatmaps from the new text processing engine and UNet cross-attention modules.

### Modified Capabilities
- (none) No existing specs exist for this project.

## Impact

- `scripts/daam_script.py`: main script entry, embedder/tokenizer selection, UNet access, context size.
- `scripts/daam/trace.py`: hook classes and forward signature, model/UNet access, type annotations.
- `scripts/daam/utils.py`: `PromptAnalyzer` and token merge helpers, removal of dead imports.
- `scripts/daam/hook.py`: already migrated; no change expected.
- Dependencies: removes reliance on `ldm`, `sgm`, `open_clip`, `sd_hijack_*`. No new dependencies.
