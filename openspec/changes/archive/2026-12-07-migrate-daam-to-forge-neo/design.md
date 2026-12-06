# Design

## Context

The DAAM extension currently depends on the A1111 model architecture: `ldm.*` modules, `sgm.*` modules, and `modules.sd_hijack_*` embedder wrappers. Forge-neo removed all of these. The relevant forge-neo surfaces (see proposal.md for motivation):

- Text processing: a `ClipEngine` on the engine. For SD 1.5 it is `p.sd_model.text_processing_engine`; for SDXL it is `p.sd_model.text_processing_engine_l`. It exposes `tokenize(texts)`, `tokenize_line(line)`, and `process_texts(texts)`, and holds `.tokenizer`, `.id_start`, `.id_end`.
- Text encoder / tokenizer objects: `p.sd_model.forge_objects.clip.cond_stage_model.clip_l` (an `IntegratedCLIP`) and `p.sd_model.forge_objects.clip.tokenizer.clip_l`. SDXL also has `clip_g`.
- UNet: `p.sd_model.forge_objects.unet.model.diffusion_model` (an `IntegratedUNet2DConditionModel`). This path is already used by other forge-neo scripts (refiner, slg, sd_samplers_common).
- Cross-attention: `backend.nn.unet.CrossAttention` with `forward(x, context=None, value=None, mask=None, transformer_options={})`. It has `to_q`, `to_k`, `to_v`, `to_out`, `heads`, `dim_head`. It does NOT have a `scale` attribute; the attention scale is `dim_head ** -0.5`.
- Model type flags: `p.sd_model.is_sd1` and `p.sd_model.is_sdxl`.

The hook module (`scripts/daam/hook.py`) is already migrated and locates `attn2` (cross-attention) blocks in the new UNet.

## Goals / Non-Goals

**Goals:**
- Make the DAAM script import and run on forge-neo for SD 1.5 and SDXL.
- Keep the observable behavior (per-word attention heatmaps) unchanged.
- Preserve the attention-capture semantics of the existing hook.

**Non-Goals:**
- Support for non-CLIP models (Flux, Wan, Qwen, etc.) — those use different text encoders and are out of scope.
- Changing the attention-capture algorithm or the heatmap visualization.
- Refactoring unrelated parts of the extension.

## Decisions

### Decision 1: Use `ClipEngine` as the tokenizer/parsing source
Use the engine's `ClipEngine` (`text_processing_engine` for SD 1.5, `text_processing_engine_l` for SDXL) for tokenization and prompt parsing.

**Rationale:** `ClipEngine` already wraps the correct tokenizer and provides `tokenize_line` and `tokenize` with signatures matching the old embedder, so `PromptAnalyzer` changes minimally. It also handles the textual-inversion chunking that the old embedder did.

**Alternatives considered:**
- Access `forge_objects.clip.cond_stage_model.clip_l` and `forge_objects.clip.tokenizer.clip_l` directly. Rejected: would duplicate the tokenizer/parsing logic and lose the chunking the engine already performs.

### Decision 2: Access the UNet via `forge_objects.unet.model.diffusion_model`
Replace every `p.sd_model.model.diffusion_model` with `p.sd_model.forge_objects.unet.model.diffusion_model`.

**Rationale:** This is the established forge-neo path, already used by refiner.py, slg.py, and sd_samplers_common.py.

**Alternatives considered:**
- Keep `p.sd_model.model.diffusion_model`. Rejected: that attribute does not exist on the forge-neo engine.

### Decision 3: Rewrite the cross-attention hook to the new forward signature
Change `UNetCrossAttentionHooker._forward` to `def _forward(hk_self, self, x, context=None, value=None, mask=None, transformer_options={})`. Compute the value projection as `self.to_v(value if value is not None else context)`, and replace `self.scale` with `self.dim_head ** -0.5`.

**Rationale:** The block calls `attn2(n, context=..., value=..., transformer_options=...)`; the old signature would raise `TypeError`. The new `CrossAttention` has no `scale` attribute, so the scale must be derived from `dim_head`.

**Alternatives considered:**
- Wrap the old forward and adapt arguments. Rejected: more code and more error surface than matching the signature directly.

### Decision 4: Compute context size per model
SD 1.5: `context_size = calc_context_size(n)`. SDXL: `context_size = 2 * calc_context_size(n)`.

**Rationale:** The SDXL cross-attention context is `torch.cat([cond_l, cond_g], dim=2)` (see `backend/diffusion_engine/sdxl.py`), doubling the token count. The hook identifies cross-attention by matching `attn_slice.shape[-1] == context_size`, so the size must match the real context length.

**Alternatives considered:**
- Drop the context-size check and rely on the locator (which only locates `attn2`). Rejected: keeps the change minimal and preserves the existing capture semantics; the check also filters out attention with a different context length (e.g., negative prompts).

### Decision 5: `PromptAnalyzer` takes a `ClipEngine`
Change `PromptAnalyzer.__init__` to accept a `ClipEngine`. Derive `tokens`, `multipliers`, and `fixes` from the chunks returned by `tokenize_line`, and derive `used_custom_terms` from the chunk fixes (embedding names). Drop `is_open_clip` and `is_sdxl` (never read). Adapt `process_text` to use `process_texts` or remove it if unused.

**Rationale:** The engine provides the same `tokenize_line`/`tokenize` API; the only difference is that `process_text` is now `process_texts` with a chunk-based return value.

## Risks / Trade-offs

- [SDXL context length assumption] → The hook's cross-attention detection depends on the context size matching the real context length. Mitigation: verify against a real SDXL model during implementation; the context length is `2 * ceil(n/75) * 77` per the engine code.
- [Tokenizer vocabulary differences] → The old embedder may have used a slightly different CLIP tokenizer than the forge-neo `IntegratedCLIP`. Mitigation: the forge-neo tokenizer is the standard CLIP tokenizer; verify that word token positions align with the captured attention during a test run.
- [Negative-prompt attention capture] → The hook captures attention for both positive and negative prompts. Mitigation: pre-existing behavior; the context-size check and batch indexing already separate them; not changed by this migration.
- [OpenCLIP removal] → Users relying on OpenCLIP-based models lose DAAM support. Mitigation: documented as a breaking change in the proposal; forge-neo does not use OpenCLIP.

## Migration Plan

1. Update imports in `daam_script.py`, `trace.py`, and `utils.py` to remove `ldm`/`sgm`/`sd_hijack_*`.
2. Wire the text processing engine and UNet access in `daam_script.py`.
3. Rewrite the cross-attention hook signature and scale in `trace.py`.
4. Update `PromptAnalyzer` in `utils.py`.
5. Run the script against an SD 1.5 model, then an SDXL model, and verify heatmaps appear for the requested words.

Rollback: revert the extension files with git; the old imports only work on A1111, not forge-neo, so rollback returns to the non-functional-on-forge-neo state.

## Open Questions

- None. The model surface, tokenizer, and UNet path are all confirmed in the forge-neo codebase.
