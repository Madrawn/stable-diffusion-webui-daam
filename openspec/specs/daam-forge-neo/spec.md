# daam-forge-neo Specification

## Purpose

Lets the DAAM attention-heatmap script run against forge-neo diffusion engines for SD 1.5 and SDXL models, producing per-word attention heatmaps.

## Requirements

### Requirement: Script loads on forge-neo
The DAAM script SHALL import and register its UI without referencing any `ldm`, `sgm`, or `sd_hijack_*` modules.

#### Scenario: Import on forge-neo
- **WHEN** the DAAM script is loaded in forge-neo
- **THEN** the module imports successfully and its UI is registered with no import error

### Requirement: Supported models
The script SHALL support SD 1.5 and SDXL models.

#### Scenario: Run with SD 1.5
- **WHEN** the script runs against an SD 1.5 model with a non-empty attention text list
- **THEN** it tokenizes the prompt, installs attention tracers, and produces heatmaps

#### Scenario: Run with SDXL
- **WHEN** the script runs against an SDXL model with a non-empty attention text list
- **THEN** it tokenizes the prompt, installs attention tracers, and produces heatmaps

### Requirement: Unsupported models are rejected
The script SHALL fail with a clear error when run against a model that is neither SD 1.5 nor SDXL.

#### Scenario: Run with unsupported model
- **WHEN** the script runs against a model that is not SD 1.5 or SDXL
- **THEN** it raises a clear error naming the unsupported model rather than silently doing nothing

### Requirement: Prompt tokenization
The script SHALL tokenize the prompt using the model's CLIP tokenizer from its text processing engine.

#### Scenario: Tokenize prompt
- **WHEN** the script processes a prompt
- **THEN** it produces a token list using the model's CLIP tokenizer and derives the token count from it

### Requirement: Cross-attention context size
The script SHALL use a cross-attention context size that matches the model's actual text context length, so that cross-attention blocks are correctly identified.

#### Scenario: SD 1.5 context size
- **WHEN** the script computes the context size for an SD 1.5 prompt of N tokens
- **THEN** the context size equals the number of 77-token CLIP chunks for N tokens

#### Scenario: SDXL context size
- **WHEN** the script computes the context size for an SDXL prompt of N tokens
- **THEN** the context size equals twice the number of 77-token CLIP chunks for N tokens, because the SDXL cross-attention context concatenates two encodings

### Requirement: Attention tracing
The script SHALL capture cross-attention from the UNet cross-attention blocks and record heatmaps per batch, factor, and layer.

#### Scenario: Capture cross-attention
- **WHEN** the UNet runs with the DAAM tracers active
- **THEN** cross-attention heatmaps are recorded for each cross-attention block and cleared on unhook

### Requirement: Word heatmaps
For each requested attention word, the script SHALL compute a word heat map and overlay it on the generated image.

#### Scenario: Compute word heat map
- **WHEN** the script computes the heat map for a requested word
- **THEN** it returns the aggregated attention for that word's token positions, or no heat map if the word is not present in the prompt

### Requirement: OpenCLIP support removed
The script SHALL NOT support OpenCLIP text encoders.

#### Scenario: No OpenCLIP path
- **WHEN** the script selects a text tokenizer
- **THEN** it uses only the standard CLIP tokenizer and does not reference any OpenCLIP tokenizer
