# memory.md — Institutional Knowledge for openvino-new-arch

**This file grows over time. Never delete content — only append and update.**
**After context compaction, this is the FIRST file Claude reads.**

---

## Workspace Layout

```
WORKSPACE_ROOT = /c/yueshen/openvino-poc-minicpm-sala   (or C:\yueshen\openvino-poc-minicpm-sala)
ENGINE_ROOT    = ${WORKSPACE_ROOT}/openvino-new-arch
HF_TRANSFORMS = ${WORKSPACE_ROOT}/transformers           (read-only reference)
PROFILE_DIR    = ${WORKSPACE_ROOT}/profile
DOCS_DIR       = ${WORKSPACE_ROOT}/docs
```

### Engine Paths (within openvino-new-arch/)

```
MODELING_SRC  = ${ENGINE_ROOT}/openvino.genai/src/cpp/src/modeling
MODELS_DIR    = ${MODELING_SRC}/models
LAYERS_DIR    = ${MODELING_SRC}/layers
OPS_DIR       = ${MODELING_SRC}/ops
WEIGHTS_DIR   = ${MODELING_SRC}/weights
LOADERS_DIR   = ${ENGINE_ROOT}/openvino.genai/src/cpp/src/loaders
ST_UTILS_DIR  = ${ENGINE_ROOT}/openvino.genai/src/cpp/src/safetensors_utils
TESTS_DIR     = ${MODELING_SRC}/tests
BUILD_DIR     = ${ENGINE_ROOT}/openvino.genai/build
BINARY_DIR    = ${BUILD_DIR}/samples/cpp/text_generation/RelWithDebInfo
GENAI_DLL_DIR = ${BUILD_DIR}/openvino_genai
OV_BIN_DIR    = ${ENGINE_ROOT}/openvino/bin/intel64/RelWithDebInfo
TBB_BIN_DIR   = ${ENGINE_ROOT}/openvino/temp/Windows_AMD64/tbb/bin
```

### HuggingFace Transformers Reference (within transformers/)

When analyzing a model's Python reference code, the `modeling_*.py` file imports from:
- `transformers/src/transformers/modeling_utils.py` — `PreTrainedModel` base class
- `transformers/src/transformers/modeling_outputs.py` — `BaseModelOutputWithPast`, etc.
- `transformers/src/transformers/cache_utils.py` — `Cache`, `DynamicCache` classes
- `transformers/src/transformers/modeling_attn_mask_utils.py` — attention mask construction
- `transformers/src/transformers/activations.py` — `ACT2FN` activation lookup

**Only read the specific files the target model imports from. Do NOT analyze all of transformers.**

---

## Framework Patterns Discovered

### Flow 1: Configuration
- **Config struct**: `ModelConfig` in `loaders/model_config.hpp` — format-agnostic, 60+ fields
- **Factory methods**: `ModelConfig::from_hf_json(config_path)` for safetensors, `ModelConfig::from_gguf(metadata)` for GGUF *[Updated: 2026-03-14 — was incorrectly documented as `from_json()`]*
- **Architecture detection**: `from_hf_json()` reads `"architectures"` array (pattern-matched in priority order: DFlashDraft → Qwen3Next → Qwen3Moe → Qwen3 → Qwen2 → Llama → Mistral → SmolLM3) and `"model_type"` as fallback
- **Architecture normalization**: `ModelBuilder::normalize_arch_name()` strips non-alphanumeric and lowercases (e.g., "Qwen3ForCausalLM" → "qwen3forcausallm")
- **Second config**: `HFConfig` in `safetensors_utils/hf_config.hpp` — used ONLY by legacy path when `OV_GENAI_USE_MODELING_API=0` *[Updated: 2026-03-14 — path was wrong, was `loaders/hf_config.hpp`]*
- **Config flow**: `LoaderRegistry::get_loader_for_path()` auto-detects format → loader creates `ModelConfig` → `ModelBuilder::build(config, source, finalizer)` dispatches
- **Key**: if adding a new architecture string, check both ModelConfig parser AND any if/else chains that check architecture
- *[Discovered: 2026-02-12, MiniCPM-SALA session; Updated: 2026-03-14]*

### Flow 2: Weight Loading
- **Format**: safetensors (primary via `SafetensorsLoader`), GGUF (secondary via `GGUFLoader`). Auto-detected by `LoaderRegistry`
- **Zero-copy**: SafetensorsData with mmap — weights stay on disk, mapped into memory, `MmapHolder` + `TensorMmapInfo` in `safetensors_utils/safetensors_loader.hpp`. Controlled by `OV_GENAI_USE_ZERO_COPY` env var (default enabled when `OV_GENAI_USE_MODELING_API=1`) *[Updated: 2026-03-14]*
- **Weight access API**: NOT `ctx().weight()` — actual flow is: `Module::register_parameter(name)` creates `WeightParameter` → `WeightSource::get_tensor(canonical_name)` loads raw tensor → `WeightFinalizer::finalize()` applies quantization → `WeightParameter::bind(tensor)` attaches to graph node *[Updated: 2026-03-14 — old API description was incorrect]*
- **Weight name mapping**: HF format `model.layers.0.x` → canonical `model.layers[0].x` via `WeightNameMapper` in `loaders/weight_name_mapper.cpp`
- **In-flight quantization**: happens during weight loading, controlled by CLI args (int4_sym, int4_asym, int8_sym, int8_asym) with group_size parameter, `QuantizationConfig` (INT4_SYM/ASYM, INT8_SYM/ASYM) + `QuantizationSelector` (per-weight decision: size thresholds, include/exclude patterns, layer ranges, type-based flags). Env vars: `OV_GENAI_INFLIGHT_QUANT_MODE`, `_GROUP_SIZE`, `_BACKUP_MODE`, `_INCLUDE`, `_EXCLUDE`, `_LAYER_RANGE`, `_MIN_SIZE`, `_MAX_SIZE`, `_VERBOSE`
- **Separate dispatch**: `safetensors_utils/safetensors_modeling.cpp` (lines 564-667) has its OWN if/else chain for architecture dispatch (7 models), independent of `ModelBuilder` registry (4 models). **BOTH must know about new models.** *[Updated: 2026-03-14 — file was `safetensors_modeling.cpp` not `safetensors_loader.cpp`]*
- **Weight manifest**: `model.safetensors.index.json` maps weight names to shard files
- *[Discovered: 2026-02-12, MiniCPM-SALA session; Updated: 2026-03-14]*

### Flow 3: Graph Construction
- **Tensor type**: `ov::genai::modeling::Tensor` — wraps OpenVINO IR nodes
- **Builder context**: `BuilderContext` in `modeling/builder_context.hpp` — provides weight access, op context, name management
- **Op composition**: functional style — `ops::linear(input, weight)` returns Tensor
- **State management**: `ov::op::util::Variable` + `ReadValue` / `Assign` for KV cache and recurrent state; register sinks via `ctx().register_sink(assign_node)`
- **TensorIterator**: for recurrence loops (linear attention), create loop body as `ov::Model`, wrap in `TensorIterator`
- **Friendly names**: use `ctx().set_name()` on tensors for IR debugging
- *[Discovered: 2026-02-11, initial analysis session]*

### Flow 4: Registration
- **Registry**: `ModelBuilder` singleton in `loaders/model_builder.hpp` — static map of {normalized_arch_string → builder_function}
- **Method**: `register_architecture()` (NOT `register_builder()` — that was documented incorrectly) *[Updated: 2026-03-14]*
- **Pattern** (lambda IIFE, not simple assignment):
  ```cpp
  // AFTER closing model namespace, AFTER #include "loaders/model_builder.hpp"
  namespace {
  std::shared_ptr<ov::Model> build_foo_model(const ModelConfig&, WeightSource&, WeightFinalizer&) { ... }
  static bool foo_registered = []() {
      ov::genai::loaders::ModelBuilder::instance().register_architecture("foo", build_foo_model);
      return true;
  }();
  }
  ```
- **Registered models** (via ModelBuilder, as of 2026-03-14): `qwen3`, `qwen3_next` (also `qwen3next`), `smollm3`, `dflash`
- **ALSO registered** (via `safetensors_modeling.cpp` if/else): `qwen3`, `qwen3_moe`, `qwen3_next`, `smollm3`, `youtu_llm`, `qwen3_5_moe`, `qwen3_5`
- **CRITICAL**: registration MUST be in anonymous namespace AFTER closing the model namespace
- **GOTCHA (MSVC)**: static initializers can be stripped by linker. CMake uses `file(GLOB_RECURSE)` to include all .cpp files, which helps, but match the exact lambda pattern used by working models.
- **Include path**: `#include "loaders/model_builder.hpp"` — NOT `"modeling/model_builder.hpp"`
- **Note**: `REGISTER_ARCHITECTURE` macro exists in `model_builder.hpp` but is NOT used by any model — all use explicit lambda pattern
- *[Discovered: 2026-02-12; Updated: 2026-03-14]*

### Flow 5: Execution
- **Sample app**: `samples/cpp/text_generation/greedy_causal_lm.cpp`
- **Binary location**: `${BINARY_DIR}/greedy_causal_lm.exe`
- **CLI**: `greedy_causal_lm.exe <MODEL_DIR> "<PROMPT>" [DEVICE=GPU] [NUM_WARMUP=1] [NUM_ITER=3] [MAX_NEW_TOKENS=100] [COMPRESSION_MODE] [GROUP_SIZE] [BACKUP_MODE]` *[Updated: 2026-03-14 — BACKUP_RATIO and CONTEXT_LEN do NOT exist in this sample]*
- **Pipeline flow**: `LLMPipeline(model_path, device)` → `StatefulLLMPipeline` or `ContinuousBatchingAdapter` → `generate()` → tokenize → inference loop (prefill→decode) → detokenize
- **Environment variables**:
  - `OV_GENAI_USE_MODELING_API=1` — use C++ Modeling API path (not legacy)
  - `OV_GENAI_USE_ZERO_COPY=1` — enable zero-copy mmap (default on when MODELING_API=1)
  - `OV_GENAI_USE_UNIFIED_LOADER=1` — enable unified multi-format loader
  - `OV_GPU_VERBOSE=N` — GPU plugin debug (NOT in GenAI codebase — it's an OpenVINO GPU plugin var) *[Updated: 2026-03-14]*
  - `ENABLE_DEBUG_CAPS=ON` — must be set in CMake for debug env vars to work
- **Other samples**: `benchmark_genai.cpp` (perf), `multinomial_causal_lm.cpp` (stochastic), `beam_search_causal_lm.cpp`, `speculative_decoding_lm.cpp`, `chat_sample.cpp`, `structured_output_generation.cpp`
- **PATH required**: `${OV_BIN_DIR}:${TBB_BIN_DIR}:${GENAI_DLL_DIR}` must be in PATH
- *[Discovered: 2026-02-12; Updated: 2026-03-14]*

---

## Available Components Inventory

### Layers (in `${LAYERS_DIR}/`)
| Layer | File | Purpose |
|-------|------|---------|
| RMSNorm | rms_norm.hpp/cpp | RMS normalization — `forward(x)` and `forward(x, residual)` returning pair. Check variant: `x*w` vs `x*(1+w)` |
| FP32LayerNorm | layer_norm.hpp/cpp | LayerNorm in FP32, optional bias via `elementwise_affine` flag |
| VocabEmbedding | vocab_embedding.hpp/cpp | Token embedding lookup (torch.nn.functional.embedding) |
| LMHead | lm_head.hpp/cpp | Final projection to vocab. Supports `tie_to(other_param)` for weight sharing. Has prefill variant `forward(x, cu_seqlens_q)` |

### Core Ops (in `${OPS_DIR}/ops.hpp`)
| Op | Signature | Notes |
|----|-----------|-------|
| ops::linear | (x, weight) → output | x @ weight.T |
| ops::matmul | (a, b, ta=false, tb=false) → output | General matrix multiply |
| ops::silu | (x) → output | SiLU (Swish) activation |
| ops::rms | (x, weight, eps) → output | RMS normalization |
| ops::concat | (tensors, axis) → output | Concatenation |
| ops::split | (data, num_splits, axis) → pair | Split into 2 parts |
| ops::slice | (data, start, stop, step, axis) → output | Tensor slicing |
| ops::gather | (data, indices, axis) → output | Gather along axis |
| ops::where | (cond, then, else) → output | Conditional selection |
| ops::range | (stop, start, step, type) → output | Range generation |
| ops::reduce_mean | (x, axis, keepdim) → output | Mean reduction |
| ops::reduce_sum | (x, axis/axes, keepdim) → output | Sum reduction |
| ops::greater_equal | (a, b) → output | Element-wise comparison |
| ops::less_equal | (a, b) → output | Element-wise comparison |
| ops::convert | (x, dst_type) → output | Type conversion |
| ops::sin / ops::cos | (x) → output | Trigonometric |
| ops::linear_attention | (q,k,v,beta,g,state) → (output, new_state) | GatedDeltaNet — NOT simple GLA |
| ops::moe3gemm_fused_compressed | (...) → output | Fused MoE with 3 GEMMs, compressed weights |
| ops::constant | (tensor) → Tensor | Wrap ov::Tensor as constant |
| ops::const_scalar/const_vec | (ctx, value) → Node | Create constant nodes (cached) |

### NN Ops (in `${OPS_DIR}/nn.hpp`) *[Added: 2026-03-14]*
| Op | Signature | Notes |
|----|-----------|-------|
| nn::conv1d | (input, weight, [bias], strides, pads, dilations, groups) | 1D convolution |
| nn::conv2d | (input, weight, [bias], strides, pads, dilations) | 2D convolution |
| nn::conv3d | (input, weight, [bias], strides, pads, dilations) | 3D convolution |
| nn::causal_conv3d | (input, weight, [bias], strides, padding, dilations) | Causal 3D conv |
| nn::conv_transpose1d | (input, weight, [bias], strides, pads, output_pad, dilations, groups) | Transposed 1D conv |
| nn::layer_norm | (input, weight, [bias], eps, axis) | Layer normalization |
| nn::group_norm | (input, weight, [bias], num_groups, eps) | Group normalization |
| nn::batch_norm | (input, gamma, beta, mean, var, eps) | Batch normalization |
| nn::gelu | (input, approximate=true) | GELU activation |
| nn::relu | (input) | ReLU activation |
| nn::sigmoid | (input) | Sigmoid activation |
| nn::tanh_activation | (input) | Tanh activation |
| nn::adaptive_avg_pool1d | (input, output_size) | Adaptive average pooling 1D |
| nn::avg_pool1d / max_pool1d | (input, kernel, stride, pad) | Fixed-size pooling 1D |
| nn::upsample_nearest | (input, scale_h, scale_w) | 2D nearest upsample |
| nn::upsample_nearest_3d | (input, scale_t, scale_h, scale_w) | 3D nearest upsample |

### LLM Ops (in `${OPS_DIR}/llm.hpp`)
| Op | Signature | Notes |
|----|-----------|-------|
| llm::rope_cos_sin | (positions, head_dim, theta, policy) → (cos, sin) | Generate RoPE tables |
| llm::apply_rope | (x, cos, sin, head_dim, policy) → output | Apply RoPE rotation |
| llm::apply_rope_interleave | (x, cos, sin, head_dim, policy) → output | Interleaved RoPE |
| llm::rope_tail | (cos_or_sin, q) → output | Extract RoPE for query seq |
| llm::repeat_kv | (x, num_heads, num_kv_heads, head_dim) → output | Expand KV for GQA |
| llm::sdpa | (q, k, v, scale, softmax_axis, mask, causal, policy) → output | Scaled dot-product attention |
| llm::build_kv_causal_mask | (q, k) → output | Causal mask for KV cache |
| llm::build_kv_causal_mask_with_attention | (q, k, attn_mask) → output | Causal + padding mask |
| llm::causal_mask_from_seq_len | (seq_len) → output | Mask from sequence length |
| llm::causal_mask | (scores) → output | Apply causality to scores |
| llm::pad_to_head_dim / slice_to_head_dim | (x, head_dim, target) | Head dimension adjustment |
| rope::mrope_interleaved | (freqs, sections) → output | Multi-RoPE for VL models |

### KV Cache Ops (in `${OPS_DIR}/kv_cache.hpp`)
| Op | Signature | Notes |
|----|-----------|-------|
| append_kv_cache | (keys, values, beam_idx, num_kv_heads, head_dim, prefix, ctx) → (K, V) | Stateful KV append |

### Tensor Utilities (in `${OPS_DIR}/tensor_ops.hpp`) *[Added: 2026-03-14]*
| Op | Signature | Notes |
|----|-----------|-------|
| tensor::repeat | (x, repeats) → output | Repeat along each axis |
| tensor::tile | (x, repeats) → output | Tile across axes |
| tensor::stack | (xs, axis) → output | Stack along new axis |
| tensor::split | (input, num_or_sizes, axis) → vector | Split into parts |
| tensor::masked_scatter | (input, mask, updates) → output | Scatter where mask true |
| tensor::masked_add | (input, mask, updates) → output | Add where mask true |
| tensor::masked_fill | (input, mask, value) → output | Fill where mask true |
| tensor::pad | (input, pads_begin, pads_end, value) → output | Pad tensor |
| tensor::flip | (input, axis) → output | Flip along axis |

### Shape Utilities (in `${OPS_DIR}/shape.hpp`) *[Added: 2026-03-14]*
| Op | Signature | Notes |
|----|-----------|-------|
| shape::of | (tensor) → Node | Get dynamic shape |
| shape::dim | (tensor, axis) → Node | Get one dimension |
| shape::make | (dims...) → Node | Construct dynamic shape |
| shape::broadcast_to | (tensor, shape) → Tensor | Broadcast to target |
| shape::axis_i64 | (axis) → Node | Axis as constant |

### Tensor Class Methods (in `${OPS_DIR}/tensor.hpp`)
Core methods: `to(type)`, `pow(exp)`, `mean(axis)`, `rsqrt()`, `sin()`, `cos()`, `exp()`, `log()`, `tanh()`, `softmax(axis)`, `reshape(shape)`, `permute(order)`, `transpose(order)`, `unsqueeze(axis)`, `squeeze(axis)`. Operators: `+`, `-`, `*`, `/` (tensor-tensor and tensor-scalar).

**Note**: `ops::linear_attention()` implements GatedDeltaNet specifically. Simple GLA (ALiBi slopes, no conv1d, no delta rule) is a DIFFERENT algorithm and needs custom implementation via TensorIterator.

---

## Pitfalls & Lessons Learned

### P1: MSVC Static Registration Stripping
**Problem:** `static bool registered = [](){ ModelBuilder::instance().register_architecture(...); return true; }();` can be stripped by MSVC linker if no external symbol references the translation unit.
**Symptom:** "Unsupported model architecture" at runtime even though code compiles fine.
**Fix:** Match the EXACT lambda IIFE pattern used by working models (qwen3, smollm3, qwen3_next, dflash). CMake uses `file(GLOB_RECURSE)` which auto-includes new .cpp files.
*[2026-02-12; Updated: 2026-03-14 — corrected method name and pattern]*

### P2: Include Path Confusion
**Wrong:** `#include "modeling/model_builder.hpp"`
**Right:** `#include "loaders/model_builder.hpp"`
**Symptom:** `error C1083: Cannot open include file`
*[2026-02-12]*

### P3: Dual Dispatch Chains
**Problem:** Both `ModelBuilder` (static registry in `loaders/model_builder.cpp`) AND `safetensors_modeling.cpp` (if/else chain in `safetensors_utils/safetensors_modeling.cpp` lines 564-667) need to know about new architectures. These are INDEPENDENT dispatch systems. Updating only one causes failures.
**Fix:** Always check both when adding a new model. As of 2026-03-14: ModelBuilder has 4 models, safetensors_modeling has 7.
*[2026-02-12; Updated: 2026-03-14 — corrected file locations]*

### P4: RMSNorm Variant
**Problem:** Some models use `output * weight`, others `output * (1.0 + weight)`. Architecturally identical, numerically very different.
**Detection:** Check actual weight values — if near 0, it's the additive `(1+w)` variant. If near 1, multiplicative `w`.
**Models:** Qwen3Next and Qwen3.5 use `(1+w)`. Standard RMSNorm uses `w`.
*[2026-02-12]*

### P5: Linear Attention Variants Are NOT Interchangeable
- `ops::linear_attention()` = GatedDeltaNet (has conv1d + delta rule + beta)
- Simple GLA = ALiBi-style decay slopes, no conv1d, no delta rule
- Lightning Attention = specific GLA variant
**Rule:** Always verify which linear attention algorithm the target model uses before assuming existing ops work.
*[2026-02-12]*

### P6: Path Confusion After Context Compaction
**Problem:** After compaction, Claude may forget paths or assume wrong project root.
**Fix:** First action after compaction: read CLAUDE.md → memory.md. Never recreate files — check existence first.
*[2026-02-12]*

### P7: Windows/MSYS2 Path Translation
- Bash: `/c/yueshen/...`
- Windows: `C:\yueshen\...`
- DLL paths in PATH: use MSYS2 forward-slash format
*[2026-02-12]*

### P8: Long Python Scripts in MSYS2 Bash
**Problem:** Mixed quotes in long inline Python break in MSYS2.
**Fix:** Write to a .py file, then run it.
*[2026-02-12]*

### P9: Context Length Padding
**Problem:** With CONTEXT_LEN parameter, real tokens can be drowned in padding. Model sees full context_len sequence but only a few tokens are real.
**Fix:** Understand how the framework handles padding and attention masking.
*[2026-02-12]*

### P10: Residual Depth Scaling
**Problem:** MiniCPM-style `scale_depth / sqrt(num_layers)` is applied to BOTH attention and MLP outputs, not just one.
**Fix:** Read Python reference carefully — trace where the scale factor is applied in the decoder layer.
*[2026-02-12]*

### P11: HF Transformers Import Tracing
**Problem:** Model Python code imports from `transformers` (base classes, cache utils, attention masks). Without reading those base classes, the model's forward() logic is incomplete.
**Fix:** Trace imports from the model's `modeling_*.py` into `transformers/src/transformers/`. Only read the specific files imported — do NOT analyze all of transformers.
**Key files usually needed:** `modeling_utils.py`, `cache_utils.py`, `modeling_attn_mask_utils.py`, `activations.py`
*[2026-03-14]*

### P12: Weight Access API Doesn't Exist as Documented
**Problem:** memory.md previously documented `ctx().weight("model.layers.N.self_attn.q_proj.weight")` as the weight access API. This API does NOT exist.
**Actual flow:** `Module::register_parameter(name)` → during loading: `WeightSource::get_tensor(canonical_name)` → `WeightFinalizer::finalize()` → `WeightParameter::bind(tensor)`.
**In model code:** Register via `register_parameter("q_proj.weight")` in constructor, access via `param.value()` in forward.
*[2026-03-14]*

### P13: Two Independent Model Dispatch Systems
**Problem:** There are TWO completely independent dispatch systems, not just "dual dispatch chains":
1. `ModelBuilder` registry (`loaders/model_builder.cpp`) — used by unified loader path (4 models registered)
2. `safetensors_modeling.cpp` if/else chain (`safetensors_utils/safetensors_modeling.cpp`) — used by modeling API path (7 models)
**When adding a model:** Must be added to BOTH systems. The safetensors_modeling path is what `OV_GENAI_USE_MODELING_API=1` actually uses.
*[2026-03-14]*

### P14: nn::sigmoid Namespace
**Problem:** `nn::sigmoid()` is in `ov::genai::modeling::ops::nn`, not `ov::genai::modeling::nn`. Inside `models` namespace, must use `ops::nn::sigmoid(x)`.
*[2026-03-15]*

### P15: GLOB_RECURSE Requires CMake Re-run
**Problem:** Build system uses `file(GLOB_RECURSE)` which is evaluated at CMake configure time. Adding new .cpp files requires `cmake ..` re-run before building.
**Symptom:** LNK2019 unresolved external symbol for functions defined in new files.
*[2026-03-15]*

### P16: ModelConfig Lacks model_dir
**Problem:** `ModelConfig` struct (used by ModelBuilder path) does not have a `model_dir` field. Models with complex configs (mixer_types, custom fields) that need JSON parsing cannot use ModelBuilder registration. Use safetensors_modeling.cpp dispatch instead (matches qwen3_5 pattern).
*[2026-03-15]*

### P17: Assign Needs opset13 Include
**Problem:** `ov::opset13::Assign` requires `#include <openvino/opsets/opset13.hpp>`. The generic `<openvino/op/ops.hpp>` does not include opset13.
*[2026-03-15]*

### P18: Triple Dispatch — Outer Allowlist in safetensors_modeling.cpp
**Problem:** Beyond the two dispatch systems (ModelBuilder + safetensors if/else chain), there is a THIRD gate: the outer routing function in safetensors_modeling.cpp (~line 994) has a hardcoded allowlist of model_types that can use the modeling API path. Models NOT in this list fall through to legacy or error — even if the inner dispatch branch exists.
**Fix:** Must add `model_type == "new_model"` to the outer if-condition, AND add the inner dispatch branch.
*[2026-03-15]*

### P19: Verify Weight Shapes from Safetensors, Not Python
**Problem:** Phase 1 analysis documented q_norm/k_norm weights as [4096] based on Python `MiniCPMRMSNorm(hidden_size)`. Actual safetensors data showed [128] (head_dim). The model code likely uses a different constructor than what the analysis assumed.
**Symptom:** Shape mismatch error at graph validation: `Multiply [?,?,4096] * Convert [128]`.
**Rule:** Always verify weight shapes from the actual .safetensors file header (8-byte little-endian header_size, then JSON header), not from Python source code annotations.
*[2026-03-15]*

---

## Reference Model Notes

### qwen3 (standard transformer reference) *[Verified: 2026-03-14]*
- Clean standard transformer: dense attention (GQA), RoPE, SwiGLU MLP, RMSNorm
- Config: `Qwen3DenseConfig` — hidden_size, num_attention_heads, num_key_value_heads, head_dim, intermediate_size, rope_theta, attention_bias, tie_word_embeddings
- Classes: `Qwen3Attention` → `Qwen3MLP` → `Qwen3DecoderLayer` → `Qwen3Model` → `Qwen3ForCausalLM`
- Key patterns: `Module::register_parameter()` for weights, `ops::append_kv_cache()` for KV state, accumulated residual passing between layers
- Attention: Q/K/V projections → optional per-head RMSNorm → RoPE → KV cache append → `repeat_kv()` for GQA → SDPA → merge → O projection
- MLP: SwiGLU = `silu(gate(x)) * up(x)` → `down(...)`
- Decoder layer: Pre-norm residual architecture with fused add+norm via `RMSNorm::forward(x, residual)`
- Builder variants: `create_qwen3_dense_model` (full with cache), `create_qwen3_text_encoder_model` (no cache), `create_qwen3_embedding_model` (embed only), `create_qwen3_lm_head_model` (head only), `create_qwen3_dflash_target_model` (selective layers)
- Runtime hints: `kv_cache_precision=f16`, `activations_scale_factor=8.0f`
- Location: `${MODELS_DIR}/qwen3/`

### qwen3_5 (hybrid attention reference) *[Verified: 2026-03-14]*
- Hybrid model: dense attention (SDPA) + GatedDeltaNet linear attention layers
- Config: `Qwen3_5TextModelConfig` — all qwen3 fields + `layer_types[]` array ("full_attention"/"linear_attention"), `full_attention_interval=4`, linear attention params (conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128, linear_num_key_heads=16, linear_num_value_heads=32), optional MoE params, optional mRoPE for vision
- Default layer pattern: linear, linear, linear, **full**, linear, linear, linear, **full**, ... (every 4th is dense)
- Dense layers (`Qwen3_5Attention`): partial RoPE (~25% of head_dim), per-head RMSNorm on Q/K, **sigmoid gating** on output
- Linear layers (`Qwen3_5GatedDeltaNet`): **two state types** — conv state [B, conv_dim, 4] and recurrent state [B, num_v_heads, K_dim, V_dim] (always f32). Two execution paths: fused `ops::linear_attention()` (default) or `TensorIterator` manual recurrence (env `OV_GENAI_USE_LINEAR_ATTENTION_OP=0`)
- Linear attention equation: `S[t+1] = S[t] * exp(g[t]) + k[t] ⊗ (beta[t] * (v[t] - <S[t]|k[t]>))`; `y[t] = <S[t+1]|q[t]>`
- MLP: standard SwiGLU or `Qwen3_5SparseMoeBlock` (MoE) per layer
- State management: KV cache for dense layers, `ov::op::util::Variable` + `ReadValue`/`Assign` for conv and recurrent states
- Weight mapping rules handle HF prefix variations: `model.language_model.layers.N.` → `model.layers[N].`
- Location: `${MODELS_DIR}/qwen3_5/` (files: `modeling_qwen3_5_text.hpp/cpp`, `modeling_qwen3_5_moe.hpp`, `processing_qwen3_5.hpp`)

---

## Model Index

| Model | Docs | Status | Notes |
|-------|------|--------|-------|
| minicpm_sala | docs/minicpm-sala/ | Phase 4 complete (2026-03-15) | 9.5B hybrid: 8 sparse + 24 linear. FP32 + INT4 semantic tests pass on GPU. 5.3 tok/s FP32, 15.5 tok/s INT4. Bugs fixed: triple dispatch allowlist (P18), QK norm weight shape [128] not [4096] (P19). |

---

## Engine Feature Index

| Feature | Docs | Status | Notes |
|---------|------|--------|-------|
