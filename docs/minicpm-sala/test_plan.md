# MiniCPM-SALA: Test Plan & Results
*Created: 2026-03-15 | Updated: 2026-03-15*

---

## Implementation Note

MiniCPM-SALA was implemented before the test-alongside pattern was adopted.
ULT tests were not written during Phase 3 (they should have been).
The formal ULT and CI entries below are retroactive additions.
Future models will follow the test-alongside pattern from PLAN.md Phase 3.

---

## Ad-hoc Semantic Verification (Phase 4A)

### FP32 (GPU, 14-token input, 100 output)
| Prompt | Output | Verdict |
|--------|--------|---------|
| "The capital of France is" | `<think> We are given a straightforward question...` | PASS |
| "2 + 2 =" | Entered `<think>` mode, coherent reasoning | PASS |
- TTFT: 479ms, TPOT: 189ms/tok, Throughput: 5.3 tok/s

### INT4_ASYM (GPU, group_size=128)
| Prompt | Output | Verdict |
|--------|--------|---------|
| "The capital of France is" | `<think> We are given a simple question...` | PASS |
- TTFT: 350ms, TPOT: 64ms/tok, Throughput: 15.5 tok/s, Coverage: 65.3%

### Cross-Precision
FP32 and INT4 both coherent. Slight wording differences (expected).

---

## Bugs Found & Fixed

### Bug 1: Triple Dispatch Allowlist (P18)
**Symptom:** `Unsupported model architecture 'minicpm_sala'`
**Fix:** Added `model_type == "minicpm_sala"` to outer allowlist in safetensors_modeling.cpp.

### Bug 2: QK Norm Weight Shape [128] not [4096] (P19)
**Symptom:** `Multiply [?,?,4096] * Convert [128]`
**Fix:** Moved q_norm/k_norm to AFTER reshape: `[B,S,32,128]` with weight [128].

---

## Phase 5: E2E Results

| Test | Status | TTFT (ms) | TPOT (ms/tok) | Throughput (tok/s) |
|------|--------|-----------|---------------|-------------------|
| a. FP32, GPU | PASS | 479 | 189 | 5.3 |
| b. INT4_ASYM, GPU | PASS | 350 | 64 | 15.5 |
| c. INT4_SYM, GPU | PASS | 318 | 61 | 16.4 |
| d. Zero-copy | PASS | — | — | 395 tensors mapped |
| e. GPU | PASS | — | — | All on GPU |

### Long Context (INT4_SYM, GPU, warmup=1)

| Input Tokens | Output Tokens | TTFT (ms) | TPOT (ms/tok) | Throughput (tok/s) |
|-------------|---------------|-----------|---------------|-------------------|
| 14 | 100 | 271 | 63 | 16.0 |
| 3520 (~4K) | 200 | 57,866 | 748 | 1.34 |

**Known perf issue:** TensorIterator sequential prefill — Phase 8 target.

---

## Formal ULT Design & Results (Phase 4B)

**Status: DONE** — 2/2 tests PASS (graph build + GPU infer smoke)

**Test file:** `modeling/tests/minicpm_sala_test.cpp`
**Pattern source:** `qwen3_5_attention_test.cpp`
**Framework:** Google Test, `SyntheticWeightSource` for random weights

### Test Cases

| Test Name | What It Tests | Key Assertions |
|-----------|--------------|----------------|
| `FullModel_GraphBuild` | Graph builds with all 395 weights, correct state vars | 40 variables (16 KV + 24 recurrent), has TensorIterator, output shape [1,2,73448] |
| `FullModel_GpuInfer_Smoke` | GPU compilation + inference with dummy input | Output finite, correct shape, no crash |
| `DenseAttention_GraphStructure` | Dense layer (idx 0) has KV cache, no TensorIterator | Has ReadValue for KV, no TensorIterator, output [1,2,4096] |
| `LightningAttention_GraphStructure` | Lightning layer (idx 1) has TensorIterator + recurrent state | Has TensorIterator, has recurrent ReadValue/Assign, output [1,2,4096] |

### MiniCPM-SALA-Specific Assertions

**Hybrid dispatch:**
- Dense layers (0,9,16,17,22,29,30,31): KV cache ops, NO TensorIterator
- Lightning layers (all others): TensorIterator ops, recurrent state [B,32,128,128] f32

**HyPE (tested via graph structure):**
- Dense layers: no RoPE input parameters
- Lightning layers: rope_cos/rope_sin inputs present

**MuP scaling (verified by E2E semantic pass):**
- embed×12, residual×0.2475, lm_head÷16

**QK norm:**
- Weight shape [128] (head_dim), applied after reshape to [B,S,32,128]

**ALiBi decay:**
- Constant node in TensorIterator body with 32 values in (0,1)

### Build & Run

```bash
cmake --build openvino-new-arch/openvino.genai/build --config RelWithDebInfo --target test_modeling_api -j24
openvino-new-arch/openvino.genai/build/src/cpp/src/modeling/RelWithDebInfo/test_modeling_api.exe --gtest_filter="MiniCPMSALAULT*"
```

---

## CI Automation — scripts/auto_tests.py (Phase 4C)

**Status: DONE**

| Index | Test Name | Quant Args |
|-------|-----------|------------|
| 39 | Huggingface MiniCPM-SALA | none (FP32) |
| 40 | Huggingface MiniCPM-SALA in-flight quantized (int4_asym, gs128) | QUANT_DEFAULT_ARGS |
| 41 | Huggingface MiniCPM-SALA in-flight quantized (int4_sym, gs128) | `["int4_sym", "128", "int8_asym"]` |

Run: `python scripts/auto_tests.py --tests 39 40 41`
Model: `git clone https://huggingface.co/openbmb/MiniCPM-SALA Huggingface/MiniCPM-SALA`

---

## Environment

```
Device: GPU (Intel)
OV_GENAI_USE_MODELING_API=1
OV_GENAI_USE_ZERO_COPY=1
Build: RelWithDebInfo
Model: MiniCPM-SALA (~9.5B parameters)
Warmup: 1 iteration
```
