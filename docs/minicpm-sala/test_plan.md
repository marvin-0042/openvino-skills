# MiniCPM-SALA: Phase 4 ULT Test Results
*Date: 2026-03-15*

---

## Layer 1 — Graph Structure Verification

**Status: PASS** (verified implicitly via Layer 2 success)

- Model builds: 395/395 weights loaded, 0 missing
- State variables: 40 (16 KV cache for 8 dense layers + 24 recurrent for lightning layers)
- Graph validates without shape errors (after QK norm fix, see below)

## Layer 2 — Semantic Verification

### FP32 (no quantization)

| Prompt | Output | Verdict |
|--------|--------|---------|
| "The capital of France is" | `<think> We are given a straightforward question: "The capital of France is"` | PASS — coherent reasoning |
| "2 + 2 =" | Ran successfully, model entered `<think>` mode | PASS — no crash/garbage |

**Performance (FP32, GPU):**
- TTFT: 479 ms
- TPOT: 189 ms/token
- Throughput: 5.3 tokens/s

### INT4 Asymmetric (group_size=128)

| Prompt | Output | Verdict |
|--------|--------|---------|
| "The capital of France is" | `<think> We are given a simple question: "The capital of France is" This is` | PASS — coherent reasoning |

**Performance (INT4_ASYM, GPU):**
- TTFT: 350 ms
- TPOT: 64 ms/token
- Throughput: 15.5 tokens/s
- Quantization coverage: 65.3% (258/395 weights quantized)
- Speedup vs FP32: **2.9x**

## Layer 3 — Onion-Peeling

Not needed — Layer 2 passed on first attempt (after the QK norm shape fix).

## Layer 4 — Cross-Precision Comparison

Both FP32 and INT4 produce coherent `<think>` reasoning about the same prompt. The INT4 output uses slightly different wording ("simple question" vs "straightforward question") which is expected.

---

## Bugs Found & Fixed During Testing

### Bug 1: Triple Dispatch Allowlist (P18)

**Symptom:** `Unsupported model architecture 'minicpm_sala'` despite dispatch branch existing.
**Root cause:** `safetensors_modeling.cpp` has an OUTER routing function (line ~994) with a hardcoded allowlist of model_types that can use the modeling API. Our model was in the inner dispatch but not the outer allowlist.
**Fix:** Added `model_type == "minicpm_sala"` to the outer allowlist.

### Bug 2: QK Norm Weight Shape [128] not [4096] (P19)

**Symptom:** `Argument shapes are inconsistent: Multiply [?,?,4096] * Convert [128]`
**Root cause:** Phase 1 analysis incorrectly documented q_norm/k_norm weight shapes as [4096]. Actual safetensors data: `q_norm.weight: shape=[128]`. This is per-head normalization (head_dim=128), not per-hidden normalization.
**Fix:** Moved q_norm/k_norm application to AFTER reshape: `[B,S,4096] → reshape [B,S,32,128] → q_norm([B,S,32,128])` with weight [128].
**Lesson:** Always verify weight shapes from actual safetensors data, not from Python source annotations.

---

## Phase 5: E2E Test Results

### Test a — FP32, no quantization, GPU
**Status: PASS**
- Prompt: "The capital of France is"
- Output: `<think> We are given a straightforward question: "The capital of France is"`
- TTFT: 479 ms, TPOT: 189 ms/token, Throughput: 5.3 tok/s

### Test b — INT4 asymmetric (group_size=128), GPU
**Status: PASS**
- Prompt: "The capital of France is"
- Output: `<think> We are given a simple question: "The capital of France is" This is`
- TTFT: 350 ms, TPOT: 64 ms/token, Throughput: 15.5 tok/s

### Test c — INT4 symmetric (group_size=128), GPU
**Status: PASS**
- Prompt: "The capital of France is"
- Output: `<think> We are given a straightforward question: "The capital of France is" This is`
- TTFT: 318 ms, TPOT: 61 ms/token, Throughput: 16.4 tok/s

### Test d — Zero-copy / mmap mode
**Status: PASS** — All tests above used `OV_GENAI_USE_ZERO_COPY=1`. Confirmed: `[Safetensors Zero-Copy] Mapped 395 tensors (no memory copy)`.

### Test e — GPU execution
**Status: PASS** — All tests above ran on GPU device.

### Performance Summary

| Mode | TTFT (ms) | TPOT (ms/tok) | Throughput (tok/s) | Quant Coverage |
|------|-----------|---------------|-------------------|----------------|
| FP32 | 479 | 189 | 5.3 | 0% |
| INT4_ASYM | 350 | 64 | 15.5 | 65.3% |
| INT4_SYM | 318 | 61 | 16.4 | 65.3% |

---

## Environment

```
Device: GPU (Intel)
OV_GENAI_USE_MODELING_API=1
OV_GENAI_USE_ZERO_COPY=1
Build: RelWithDebInfo
Model: MiniCPM-SALA (~9.5B parameters)
```
