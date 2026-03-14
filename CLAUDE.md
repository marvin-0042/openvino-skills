# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working in this workspace.

## Workspace Structure

```
openvino-poc-minicpm-sala/         ← workspace root (this level)
├── openvino-new-arch/             ← inference engine source (model C++ code goes here)
│   └── openvino.genai/src/cpp/src/
│       ├── modeling/              ← core framework (models/, layers/, ops/, weights/, tests/)
│       └── loaders/               ← config parsing, weight loading, model registry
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
| `modeling/ops/` | Operation library (linear, sdpa, rope, kv_cache, activations) |
| `modeling/weights/` | Weight loading, quantization config/selector |
| `modeling/tests/` | Google Test unit tests (70+ files) |
| `loaders/model_builder.hpp` | Static registry: architecture string → builder function |
| `loaders/model_config.hpp` | Config parser, architecture detection from config.json |
| `loaders/safetensors/` | Safetensors file loading, mmap, weight source |
| `../safetensors_utils/safetensors_modeling.cpp` | Architecture dispatch for modeling API (if/else chain, 7 models) |

## Architecture: 5-Flow Pipeline

Every model goes through these flows. When adding or debugging a model, trace which flow is involved:

```
Config → Weights → Graph → Registration → Execution
```

1. **Configuration**: `ModelConfig::from_json()` reads `config.json` `"architectures"` field → selects builder
2. **Weight Loading**: Safetensors (zero-copy mmap) or GGUF → in-flight quantization → `ctx().weight("name")` API
3. **Graph Construction**: Functional ops (`ops::linear()`, `ops::llm::sdpa()`) build OpenVINO IR DAG
4. **Registration**: `ModelBuilder::register_builder("arch_string", build_fn)` in anonymous namespace
5. **Execution**: `greedy_causal_lm.exe` drives prefill → decode token loop

**Critical**: Flows 2 and 4 have **dual dispatch** — both `ModelBuilder` registry AND `safetensors_loader.cpp` if/else chain must know about new architectures.

## Quick Reference

### Build
```bash
# Incremental rebuild (after code changes)
cmake --build openvino-new-arch/openvino.genai/build --config RelWithDebInfo -j24

# Build only tests
cmake --build openvino-new-arch/openvino.genai/build --config RelWithDebInfo --target test_modeling_api -j24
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
# Setup PATH (required before running any executable)
export PATH="openvino-new-arch/openvino/bin/intel64/RelWithDebInfo:openvino-new-arch/openvino/temp/Windows_AMD64/tbb/bin:openvino-new-arch/openvino.genai/build/openvino_genai:$PATH"
export OV_GENAI_USE_MODELING_API=1
export OV_GENAI_USE_ZERO_COPY=1

# Run
openvino-new-arch/openvino.genai/build/samples/cpp/text_generation/RelWithDebInfo/greedy_causal_lm.exe "<MODEL_DIR>" "<PROMPT>" GPU 0 1 <MAX_TOKENS> [int4_asym] [128]
```

### Environment Variables
| Variable | Purpose |
|----------|---------|
| `OV_GENAI_USE_MODELING_API=1` | Use C++ Modeling API path (not legacy) |
| `OV_GENAI_USE_ZERO_COPY=1` | Enable zero-copy mmap weight loading |
| `OV_GPU_VERBOSE=N` | GPU debug logging (1=info, 3=trace, 4=trace_detail) |
| `ENABLE_DEBUG_CAPS=ON` | Must be set in CMake for debug env vars to work |

### Git Protocol
- `[WIP]` commit after each meaningful change (in openvino-new-arch/)
- Only source/test files — never binaries or build outputs
- Don't push until told to

## Adding a New Model — Checklist

1. **Analyze**: Read model's `modeling_*.py` + `config.json`. Trace HF imports into `transformers/src/transformers/` (only the specific files used).
2. **Create files**: `modeling/models/<name>/modeling_<name>.hpp` and `.cpp`
3. **Implement**: Use existing ops (`ops::linear`, `ops::llm::sdpa`, `ops::llm::apply_rope`). Pattern-match from reference models.
4. **Register**: In `.cpp`, add `ModelBuilder::instance().register_architecture("arch", build_fn)` via lambda IIFE in anonymous namespace AFTER closing the model namespace. Include `"loaders/model_builder.hpp"` (NOT `"modeling/..."`).
5. **Update safetensors_modeling**: Add architecture to the if/else dispatch in `safetensors_utils/safetensors_modeling.cpp` (lines 564-667).
6. **Add to CMake**: Add `.cpp` to `modeling/CMakeLists.txt` source list (MSVC strips unreferenced static initializers).
7. **Test**: Add unit tests in `modeling/tests/`, build with `--target test_modeling_api`.

### Reference Models for Pattern-Matching
- **qwen3** — Standard transformer (GQA, RoPE, SwiGLU, RMSNorm). Start here.
- **qwen3_5** — Hybrid model (sparse + linear attention, TensorIterator, recurrent state). Use for hybrid architectures.

## Reference Code
- **Model Python code**: typically under model weights directory (e.g., `C:\yueshen\models\<ModelName>\modeling_*.py`)
- **HF Transformers base classes**: `transformers/src/transformers/` — trace imports from model's Python code to understand base classes (attention utils, cache, modeling outputs)
- **Do NOT analyze all of transformers** — only the specific files the target model imports from

## Framework Knowledge
See: **memory.md** — patterns, components, pitfalls (READ THIS AFTER CONTEXT COMPACTION)

## Skills & Plan
See: **.claude/skills/SKILL.md** — reasoning strategies + discovery checklists
See: **.claude/skills/PLAN.md** — phased workflow with prompts

## Active Work
<!-- Update this section as work progresses -->
