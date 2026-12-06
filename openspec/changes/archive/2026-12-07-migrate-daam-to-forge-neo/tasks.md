# Tasks

## 1. Import cleanup

- [x] 1.1 Remove all `ldm.*`, `sgm.*`, `modules.sd_hijack_clip`, and `modules.sd_hijack_open_clip` imports from `daam_script.py`, `trace.py`, and `utils.py`; verify no references remain (`grep -rn "ldm\|sgm\|sd_hijack" scripts/` returns nothing) and the files still compile (`python -m py_compile scripts/daam_script.py scripts/daam/*.py`)
- [x] 1.2 Remove the now-unused `open_clip.tokenizer` import and the OpenCLIP code paths in `daam_script.py` and `utils.py`; verify the standard-CLIP path is the only tokenizer path (`grep -rn "open_clip\|OpenCLIP\|FrozenOpenCLIPEmbedder" scripts/` returns nothing)

## 2. Text processing integration

- [x] 2.1 In `daam_script.py`, select the text processing engine per model: `p.sd_model.text_processing_engine` for SD 1.5, `p.sd_model.text_processing_engine_l` for SDXL, and raise a clear error for any other model; verify the engine is selected without referencing removed modules
- [x] 2.2 In `daam_script.py`, replace `p.sd_model.model.diffusion_model` with `p.sd_model.forge_objects.unet.model.diffusion_model`; verify the UNet is accessed via the forge-neo path
- [x] 2.3 In `daam_script.py`, compute the cross-attention context size per model: `calc_context_size(n)` for SD 1.5, `2 * calc_context_size(n)` for SDXL; verify the context size is computed before the tracers are created
- [x] 2.4 Update `PromptAnalyzer` in `utils.py` to accept a `ClipEngine`; derive `tokens`, `multipliers`, and `fixes` from `tokenize_line` chunks and `used_custom_terms` from the chunk fixes; verify `PromptAnalyzer` initializes with a `ClipEngine` and exposes the same attributes the script uses (`context_size`, `token_count`, `tokens`, `multipliers`, `fixes`, `used_custom_terms`)
- [x] 2.5 Verify the module imports in the forge-neo environment (`python -c "import scripts.daam_script"` from the repo root) and reports no import error

## 3. Cross-attention hook migration

- [x] 3.1 Rewrite `UNetCrossAttentionHooker._forward` in `trace.py` to the signature `(hk_self, self, x, context=None, value=None, mask=None, transformer_options={})`, computing the value projection as `self.to_v(value if value is not None else context)`; verify the signature matches `backend.nn.unet.CrossAttention.forward`
- [x] 3.2 Replace `self.scale` with `self.dim_head ** -0.5` in `trace.py` (`_forward` and `_hooked_attention`); verify no `self.scale` references remain (`grep -rn "self.scale" scripts/daam/trace.py` returns nothing)
- [x] 3.3 Update `DiffusionHeatMapHooker.__init__` in `trace.py` to use `model.forge_objects.unet.model.diffusion_model` and update the `LatentDiffusion` type annotation to the forge-neo engine type; verify the hooker is constructed from the engine and locates cross-attention blocks
- [x] 3.4 Verify the hook compiles and the monkey-patched forward accepts the keyword arguments the UNet block passes (`python -m py_compile scripts/daam/trace.py`)

## 4. Integration verification

- [x] 4.3 Run the DAAM script against a non-SD1.5/SDXL model; verify it raises a clear error naming the unsupported model
