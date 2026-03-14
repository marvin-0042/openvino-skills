# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working in this workspace.

## Workspace Structure

```
openvino-poc-minicpm-sala/         ← workspace root (this level)
├── openvino-new-arch/             ← inference engine source (model C++ code goes here)
│   └── openvino.genai/src/cpp/src/
│       ├── modeling/              ← core framework (models/, layers/, ops/, weights/, tests/)
│       ├── loaders/               ← config parsing, weight loading, model registry
│       └── safetensors_utils/     ← safetensors loading, architecture dispatch, HF config
├── transformers/                  ← HuggingFace transformers source (read-only reference)
├── profile/                       ← profiling data
├── memory.md                      ← framework knowledge (READ AFTER CONTEXT COMPACTION)
├── docs/                          ← per-model and per-feature documentation
└── .claude/skills/                ← SKILL.md and PLAN.md
```

### Key Source Paths

All relative to `openvino-new-arch/openvino.genai/src/cpp/src/`:

| Path | Purpose |
|------|---------|
| `modeling/models/<name>/` | Model implementations (hpp + cpp) |
| `modeling/layers/` | Reusable layers (RMSNorm, LayerNorm, VocabEmbedding, LMHead) |
| `modeling/ops/` | Operation library (linear, sdpa, rope, kv_cache, nn, tensor, shape) |
| `modeling/weights/` | Weight loading, quantization config/selector |
| `modeling/tests/` | Google Test unit tests (70+ files) |
| `loaders/model_builder.hpp` | Static registry: architecture string → builder function |
| `loaders/model_config.hpp` | Config parser (`from_hf_json()`), architecture detection |
| `loaders/safetensors/` | Safetensors file loading, mmap, weight source |
| `safetensors_utils/safetensors_modeling.cpp` | **THREE dispatch gates** for modeling API (see below) |
| `safetensors_utils/hf_config.hpp` | HFConfig for legacy path |

## Architecture: 5-Flow Pipeline

Every model goes through these flows. When adding or debugging a model, trace which flow is involved:

```
Config → Weights → Graph → Registration → Execution
```

1. **Configuration**: `ModelConfig::from_hf_json()` reads `config.json` → `"architectures"` or `"model_type"` → selects builder
2. **Weight Loading**: Safetensors (zero-copy mmap) or GGUF → in-flight quantization → `Module::register_parameter()` + `WeightSource` + `WeightFinalizer` API
3. **Graph Construction**: Functional ops (`ops::linear()`, `ops::llm::sdpa()`) build OpenVINO IR DAG
4. **Registration**: `ModelBuilder::instance().register_architecture("arch", build_fn)` via lambda IIFE in anonymous namespace
5. **Execution**: `greedy_causal_lm.exe` drives prefill → decode token loop

**Critical — TRIPLE dispatch (not just dual):** When adding a new model, THREE places must know about it:
1. `safetensors_modeling.cpp` **outer allowlist** (~line 994): gates which model_types can use the modeling API path at all
2. `safetensors_modeling.cpp` **inner dispatch** (~line 564): routes to the specific model builder
3. `ModelBuilder` **registry** (if using unified loader path — optional for complex models that parse JSON directly)

Missing ANY of the three → "Unsupported model architecture" error.

## Quick Reference

### Build
```bash
# Incremental rebuild (after code changes)
cmake --build openvino-new-arch/openvino.genai/build --config RelWithDebInfo -j24

# Build only tests
cmake --build openvino-new-arch/openvino.genai/build --config RelWithDebInfo --target test_modeling_api -j24

# CMake re-run (REQUIRED after adding new .cpp files — GLOB_RECURSE caches at configure time)
cd openvino-new-arch/openvino.genai/build && cmake .. && cd ../../..
```

CMake flags of note: `ENABLE_SAFETENSORS`, `ENABLE_GGUF`, `ENABLE_DEBUG_CAPS`, `ENABLE_TESTS`

### Test
```bash
# Run all modeling API tests
openvino-new-arch/openvino.genai/build/src/cpp/src/modeling/tests/RelWithDebInfo/test_modeling_api.exe

# Run tests for specific model
test_modeling_api.exe --gtest_filter="<ModelName>*"
```

### E2E Inference
```bash
# Setup (required before running any executable)
export OV_ROOT="/c/yueshen/openvino-poc-minicpm-sala/openvino-new-arch"
export PATH="${OV_ROOT}/openvino/bin/intel64/RelWithDebInfo:${OV_ROOT}/openvino/temp/Windows_AMD64/tbb/bin:${OV_ROOT}/openvino.genai/build/openvino_genai:$PATH"
export OV_GENAI_USE_MODELING_API=1
export OV_GENAI_USE_ZERO_COPY=1

# Run (GPU 1 1 100 = 1 warmup, 1 measured, 100 tokens)
export EXE="${OV_ROOT}/openvino.genai/build/samples/cpp/text_generation/RelWithDebInfo/greedy_causal_lm.exe"
${EXE} "<MODEL_DIR>" "<PROMPT>" GPU 1 1 100 [int4_asym] [128]
```

### Environment Variables
| Variable | Purpose |
|----------|---------|
| `OV_GENAI_USE_MODELING_API=1` | Use C++ Modeling API path (not legacy) |
| `OV_GENAI_USE_ZERO_COPY=1` | Enable zero-copy mmap weight loading (default on when MODELING_API=1) |
| `OV_GENAI_USE_UNIFIED_LOADER=1` | Enable unified multi-format loader |
| `OV_GPU_VERBOSE=N` | GPU plugin debug (1=info, 3=trace, 4=trace_detail) — OpenVINO GPU plugin var, not GenAI |
| `ENABLE_DEBUG_CAPS=ON` | Must be set in CMake for debug env vars to work |

### Git Protocol (two repos)
```
Code (merges to team upstream):
  cd openvino-new-arch/ && git add/commit
  Branch: minicpm-sala (or per-model branch)
  Push after Phase 5 E2E passes

Docs (personal repo):
  cd /c/yueshen/openvino-poc-minicpm-sala/ && git add/commit
  Branch: claude-code-skills
```

## Adding a New Model — Checklist

1. **Analyze**: Read model's `modeling_*.py` + `config.json`. Verify weight shapes from actual .safetensors binary header (NOT from Python annotations — P19). Trace HF imports into `transformers/src/transformers/` (only the specific files used).
2. **Design**: Produce interface contract, dependency graph, and pseudocode using actual framework API from memory.md. Save to `docs/<model>/design.md`.
3. **Create files**: `modeling/models/<name>/modeling_<name>.hpp` and `.cpp`
4. **Config parsing**: For models with custom fields (mixer_types, scaling params, etc.), use `from_json_file()` static method to parse config.json directly (same pattern as qwen3_5). `ModelConfig` only has standard fields.
5. **Implement**: Use existing ops (`ops::linear`, `ops::llm::sdpa`, `ops::llm::apply_rope`). Pattern-match from reference models. Use `ops::nn::sigmoid()` (NOT `nn::sigmoid` — P14).
6. **Register — THREE places** (P18):
   a. `safetensors_modeling.cpp` **outer allowlist** (~line 994): add `model_type == "<name>"` to the if-condition
   b. `safetensors_modeling.cpp` **inner dispatch** (~line 564): add if/else branch calling your builder
   c. `ModelBuilder::instance().register_architecture()` via lambda IIFE — optional if using `from_json_file()` (ModelConfig lacks model_dir — P16)
7. **CMake re-run**: After adding new .cpp files, run `cmake ..` in build dir (GLOB_RECURSE caches at configure time — P15)
8. **Build**: `cmake --build ... -j24` — fix errors, commit each fix
9. **Test**: Semantic verification first (E2E with FP32), then INT4, then onion-peel if needed

### Reference Models for Pattern-Matching
- **qwen3** — Standard transformer (GQA, RoPE, SwiGLU, RMSNorm). Start here.
- **qwen3_5** — Hybrid model (sparse + linear attention, TensorIterator, recurrent state, `from_json_file()`). Use for hybrid architectures or models with custom config fields.

## Reference Code
- **Model Python code**: typically under model weights directory (e.g., `C:\yueshen\models\<ModelName>\modeling_*.py`)
- **HF Transformers base classes**: `transformers/src/transformers/` — trace imports from model's Python code to understand base classes (attention utils, cache, modeling outputs)
- **Do NOT analyze all of transformers** — only the specific files the target model imports from

## Framework Knowledge
See: **memory.md** — patterns, components, 19 pitfalls (READ THIS AFTER CONTEXT COMPACTION)

## Skills & Plan
See: **.claude/skills/SKILL.md** — reasoning strategies + discovery checklists
See: **.claude/skills/PLAN.md** — phased workflow with prompts and git commit checkpoints

## Active Work
| Model | Branch | Status |
|-------|--------|--------|
| minicpm_sala | minicpm-sala | Phase 5 complete — E2E functional, pushed |
