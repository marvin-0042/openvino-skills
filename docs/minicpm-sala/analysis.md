# MiniCPM-SALA: Phase 1 Analysis
*Date: 2026-03-14*

---

## 1. Config Analysis

**Source**: `/c/yueshen/models/MiniCPM-SALA/config.json`
**Architecture**: `MiniCPMSALAForCausalLM`
**model_type**: `minicpm_sala`

### Core Dimensions

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `hidden_size` | int | 4096 | Model width |
| `num_hidden_layers` | int | 32 | Total decoder layers |
| `intermediate_size` | int | 16384 | MLP expansion (4x hidden) |
| `head_dim` | int | 128 | Per-head dimension |
| `vocab_size` | int | 73448 | Vocabulary size |
| `max_position_embeddings` | int | 524288 | 512K context length |

### Attention Config (Dense / MiniCPM4 layers)

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `num_attention_heads` | int | 32 | Query heads |
| `num_key_value_heads` | int | 2 | KV heads (GQA ratio 16:1) |
| `attention_bias` | bool | false | No bias in Q/K/V/O projections |
| `attn_use_rope` | bool | **false** | Dense layers do NOT use RoPE (HyPE: NoPE) |
| `attn_use_output_gate` | bool | true | Sigmoid gating on attention output |
| `qk_norm` | bool | true | (Used by lightning layers only) |

### Lightning Attention Config (Linear layers)

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `lightning_nh` | int | 32 | Number of heads |
| `lightning_nkv` | int | 32 | KV heads (MHA, no GQA — expanded from GQA via HALO) |
| `lightning_head_dim` | int | 128 | Per-head dimension |
| `lightning_scale` | string | `"1/sqrt(d)"` | Scale = 1/sqrt(128) ≈ 0.0884 |
| `lightning_use_rope` | bool | **true** | Lightning layers DO use RoPE (HyPE) |

### Hybrid Layer Dispatch

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `mixer_types` | array[32] | See below | Per-layer attention type |

```
Layer:  0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
Type:  [S] [L] [L] [L] [L] [L] [L] [L] [L] [S] [L] [L] [L] [L] [L] [L]

Layer: 16  17  18  19  20  21  22  23  24  25  26  27  28  29  30  31
Type:  [S] [S] [L] [L] [L] [L] [S] [L] [L] [L] [L] [L] [L] [S] [S] [S]

S = "minicpm4" (sparse/dense attention) — 8 layers: 0, 9, 16, 17, 22, 29, 30, 31
L = "lightning-attn" (linear attention)  — 24 layers: all others
Ratio: 75% linear, 25% sparse
```

### Sparse Attention Config (InfLLMv2)

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `sparse_config.kernel_size` | int | 32 | Compression kernel (mean-pool stride) |
| `sparse_config.kernel_stride` | int | 16 | Compression stride |
| `sparse_config.block_size` | int | 64 | Block granularity |
| `sparse_config.window_size` | int | 2048 | Local sliding window |
| `sparse_config.topk` | int | 64 | Global top-k blocks |
| `sparse_config.init_blocks` | int | 1 | Initial dense blocks |
| `sparse_config.dense_len` | int | 8192 | Below this → dense attention |
| `sparse_config.use_nope` | bool | false | No NoPE-specific handling |

### Scaling (MuP — Maximal Update Parametrization)

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `scale_emb` | int | 12 | Embedding scale: `embed_tokens(ids) * 12` |
| `scale_depth` | float | 1.4 | Residual scale: `res + out * (1.4 / sqrt(32))` ≈ `res + out * 0.2475` |
| `dim_model_base` | int | 256 | LM head scale: `lm_head(hidden / 16)` |

### Position Encoding

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `rope_theta` | float | 10000.0 | Standard RoPE base frequency |

**HyPE (Hybrid Position Encoding)**: Lightning layers use RoPE. MiniCPM4 (dense) layers use NoPE (no position encoding).

### Normalization

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `rms_norm_eps` | float | 1e-6 | RMSNorm epsilon |
| `use_output_norm` | bool | true | Lightning layers have o_norm after attention |
| `use_output_gate` | bool | true | Both layer types have output gating |

### Other

| Field | Type | Value | Purpose |
|-------|------|-------|---------|
| `hidden_act` | string | `"silu"` | MLP activation |
| `tie_word_embeddings` | bool | false | Separate embed and lm_head weights |
| `torch_dtype` | string | `"bfloat16"` | Native dtype |
| `bos_token_id` | int | 1 | BOS token |
| `eos_token_id` | array | [2, 73440] | Dual EOS |

---

## 2. Weight Analysis

**Source**: `/c/yueshen/models/MiniCPM-SALA/model.safetensors.index.json`
**Total tensors**: 401
**Total parameters**: ~9.5B
**Shards**: 4 files

### Weight Patterns by Component

#### Embedding & Output Head (3 weights)
```
model.embed_tokens.weight          [73448, 4096]
model.norm.weight                  [4096]
lm_head.weight                     [73448, 4096]
```

#### Per-Layer Normalization (all 32 layers, uniform)
```
model.layers.N.input_layernorm.weight           [4096]
model.layers.N.post_attention_layernorm.weight   [4096]
```

#### MLP (all 32 layers, uniform)
```
model.layers.N.mlp.gate_proj.weight    [16384, 4096]
model.layers.N.mlp.up_proj.weight      [16384, 4096]
model.layers.N.mlp.down_proj.weight    [4096, 16384]
```

#### Dense Attention (MiniCPM4) — Layers 0, 9, 16, 17, 22, 29, 30, 31
```
model.layers.N.self_attn.q_proj.weight    [4096, 4096]     (32 heads * 128 dim)
model.layers.N.self_attn.k_proj.weight    [256, 4096]      (2 KV heads * 128 dim)
model.layers.N.self_attn.v_proj.weight    [256, 4096]      (2 KV heads * 128 dim)
model.layers.N.self_attn.o_proj.weight    [4096, 4096]
model.layers.N.self_attn.o_gate.weight    [4096, 4096]     ← output gate (sigmoid)
```
5 attention weights per dense layer. **No q_norm, k_norm, o_norm, z_proj.**

#### Lightning Attention — Layers 1-8, 10-15, 18-21, 23-28
```
model.layers.N.self_attn.q_proj.weight    [4096, 4096]     (32 heads * 128 dim)
model.layers.N.self_attn.q_norm.weight    [128]             ← per-head RMSNorm on Q [CORRECTED: was [4096]]
model.layers.N.self_attn.k_proj.weight    [4096, 4096]     (32 KV heads * 128 dim — MHA!)
model.layers.N.self_attn.k_norm.weight    [128]             ← per-head RMSNorm on K [CORRECTED: was [4096]]
model.layers.N.self_attn.v_proj.weight    [4096, 4096]     (32 KV heads * 128 dim — MHA!)
model.layers.N.self_attn.o_proj.weight    [4096, 4096]
model.layers.N.self_attn.o_norm.weight    [4096]            ← RMSNorm on output (before gate)
model.layers.N.self_attn.z_proj.weight    [4096, 4096]     ← output gate projection (sigmoid)
```
8 attention weights per lightning layer. **Has q_norm, k_norm, o_norm, z_proj. No o_gate.**

### Key Differences: Dense vs Lightning Weights

| Weight | Dense (MiniCPM4) | Lightning |
|--------|-----------------|-----------|
| q_proj | [4096, 4096] | [4096, 4096] |
| k_proj | **[256, 4096]** (2 KV heads) | **[4096, 4096]** (32 KV heads) |
| v_proj | **[256, 4096]** (2 KV heads) | **[4096, 4096]** (32 KV heads) |
| o_proj | [4096, 4096] | [4096, 4096] |
| o_gate | **[4096, 4096]** | absent |
| q_norm | absent | **[4096]** |
| k_norm | absent | **[4096]** |
| o_norm | absent | **[4096]** |
| z_proj | absent | **[4096, 4096]** |

---

## 3. Architecture Decomposition

### 3.1 Overall Structure

```
Input IDs
  ↓
VocabEmbedding × scale_emb (= 12)
  ↓
[For each of 32 decoder layers]:
  ├─ Input LayerNorm (RMSNorm, x*w variant)
  ├─ [DISPATCH by mixer_types[layer_idx]]:
  │   ├─ "minicpm4" → Dense/Sparse Attention (NoPE, GQA 32:2, o_gate)
  │   └─ "lightning-attn" → Linear Attention (RoPE, MHA 32:32, q/k_norm, o_norm, z_proj gate)
  ├─ Residual: hidden = residual + attn_out * (1.4 / sqrt(32))
  ├─ Post-Attention LayerNorm (RMSNorm)
  ├─ MLP (SwiGLU)
  └─ Residual: hidden = residual + mlp_out * (1.4 / sqrt(32))
  ↓
Final LayerNorm (RMSNorm)
  ↓
LM Head: lm_head(hidden / 16)
  ↓
Logits
```

### 3.2 Attention — Dense/Sparse (MiniCPM4)

**Type**: Grouped Query Attention (32 Q heads, 2 KV heads)
**Position encoding**: **NONE (NoPE)** — HyPE design
**Output gating**: `attn_output * sigmoid(o_gate(hidden_states))`
**Sparse behavior**: When seq_len > dense_len (8192), uses InfLLMv2 sparse attention with key compression and top-k block selection. Below dense_len: standard dense SDPA.

**Forward**:
```
Q = q_proj(x).reshape(B, S, 32, 128).permute(0,2,1,3)     # [B, 32, S, 128]
K = k_proj(x).reshape(B, S, 2, 128).permute(0,2,1,3)      # [B, 2, S, 128]
V = v_proj(x).reshape(B, S, 2, 128).permute(0,2,1,3)      # [B, 2, S, 128]
# NO RoPE applied (attn_use_rope=false)
K = repeat_kv(K, 16)                                        # [B, 32, S, 128]
V = repeat_kv(V, 16)                                        # [B, 32, S, 128]
attn = softmax(Q @ K^T / sqrt(128) + mask) @ V              # [B, 32, S, 128]
attn = attn.permute(0,2,1,3).reshape(B, S, 4096)
attn = attn * sigmoid(o_gate(x))                             # output gating
return o_proj(attn)
```

### 3.3 Attention — Lightning (Linear/GLA)

**Type**: Simple GLA (Gated Linear Attention) with ALiBi decay slopes
**Position encoding**: **RoPE** (lightning_use_rope=true)
**QK normalization**: RMSNorm on Q and K per-head
**Output normalization**: RMSNorm on attention output
**Output gating**: `o_norm(attn_output) * sigmoid(z_proj(hidden_states))`

**Forward**:
```
Q = q_proj(x).reshape(B, S, 32, 128)                        # [B, S, 32, 128]
K = k_proj(x).reshape(B, S, 32, 128)                        # [B, S, 32, 128] (MHA: 32 KV heads!)
V = v_proj(x).reshape(B, S, 32, 128)                        # [B, S, 32, 128]
Q = q_norm(Q)                                                 # per-head RMSNorm
K = k_norm(K)                                                 # per-head RMSNorm
Q, K = apply_rope(Q, K, cos, sin, position_ids)              # RoPE applied
# No repeat_kv needed — MHA (32:32)
slopes = _build_slope_tensor(32) * (-1.0)                    # ALiBi slopes [32]
Q, K, V = cast_to_f32(Q, K, V)
o, state = simple_gla(Q, K, V, g_gamma=slopes, scale=1/sqrt(128), initial_state=prev_state)
o = o.reshape(B, S, 4096)
o = o_norm(o)                                                 # RMSNorm on output
o = o * sigmoid(z_proj(x))                                    # output gate
return o_proj(o)
```

**GLA Recurrence** (per head, per timestep):
```
gamma = exp(slope)                       # Fixed per-head decay (ALiBi)
S[t] = gamma * S[t-1] + k[t]^T ⊗ v[t]  # State update: [head_dim, head_dim]
y[t] = (q[t] @ S[t]) * scale            # Query state: [head_dim]
```

**State shape**: `[batch, 32, 128, 128]` per lightning layer (32 heads, 128×128 matrix)

**ALiBi slope computation** (for 32 heads):
```python
slopes = [2^(-(2^(-(log2(32)-3))) * 2^(-(2^(-(log2(32)-3)))) ^ i) for i in range(32)]
# Geometric sequence starting at 2^(-1/4) with ratio 2^(-1/4)
```

### 3.4 Normalization

**Type**: RMSNorm, **x*w variant** (NOT x*(1+w))
```
norm(x) = x * rsqrt(mean(x^2) + eps) * weight
```
Where `eps = 1e-6`, computation done in float32 internally.

**Locations**:
- `input_layernorm` — pre-attention norm (all layers)
- `post_attention_layernorm` — pre-MLP norm (all layers)
- `norm` — final output norm
- `q_norm`, `k_norm` — per-head QK norm (lightning layers only)
- `o_norm` — output norm (lightning layers only)

### 3.5 Position Encoding (HyPE)

**Hybrid Position Encoding** — different per layer type:
- **Dense (MiniCPM4) layers**: NO position encoding (NoPE)
- **Lightning layers**: Standard RoPE with theta=10000.0

This is a key design from the HALO paper: RoPE is compatible with linear attention's recurrent form, while NoPE avoids position encoding conflicts in dense attention that could hurt length generalization.

### 3.6 MLP

**Type**: SwiGLU (same for all 32 layers)
```
output = down_proj(silu(gate_proj(x)) * up_proj(x))
```
**Shapes**: `[4096] → [16384] → [4096]`

### 3.7 Scaling Factors (MuP)

Three scaling points:
1. **Embedding**: `embed_tokens(ids) * 12`
2. **Residual depth**: `residual + output * (1.4 / sqrt(32))` applied to BOTH attention and MLP outputs
3. **LM head**: `lm_head(hidden / (4096 / 256))` = `lm_head(hidden / 16)`

### 3.8 Special Features Summary

| Feature | Dense (MiniCPM4) | Lightning |
|---------|-----------------|-----------|
| Attention type | Softmax SDPA (with InfLLMv2 sparse for long ctx) | Simple GLA (linear recurrent) |
| Position encoding | **NoPE** | **RoPE** (theta=10000) |
| Q/K normalization | No | Yes (RMSNorm) |
| Output normalization | No | Yes (RMSNorm) |
| Output gating | `sigmoid(o_gate(x))` | `sigmoid(z_proj(x))` |
| KV heads | 2 (GQA) | 32 (MHA) |
| K/V weight shape | [256, 4096] | [4096, 4096] |
| State type | KV cache (grows with seq) | Fixed recurrent state [32, 128, 128] |
| Complexity | O(n²) / O(n·k) sparse | O(n) |

---

## 4. Reference Materials

### 4.1 HALO (Hybrid Attention via Layer Optimization)

**Paper**: arXiv:2601.22156 ("Hybrid Linear Attention Done Right")

**Key contribution**: Converts a pretrained Transformer to hybrid (attention + linear) using only 2.3B tokens (<0.01% of pretraining data). Three stages:

1. **Hidden State Alignment**: Per-layer MSE: `L = MSE(Y_teacher(l), RNN(l)(X(l-1)))` — independently trains each RNN layer to match teacher attention output
2. **Knowledge Distillation**: End-to-end KL divergence: `L = D_KL(f_original || f_hybrid)` with frozen teacher
3. **Long-context finetuning**: Extended context with smaller learning rate

**Layer selection** — importance score for keeping attention layers:
```
s_i = [max(R) - R(M(i))] / [max(C) - C(M(i)) + epsilon]
```
R = recall performance, C = commonsense reasoning. Layers with highest score kept as attention.

**Design rationale**: "Lightning Attention provides the best balance between commonsense reasoning and length generalization" vs Mamba2, GLA, GDN, RWKV-7.

### 4.2 HyPE (Hybrid Position Encoding)

RoPE in linear/RNN layers, NoPE in attention layers. This avoids position encoding conflicts that cause severe length generalization failures when mixing attention types.

### 4.3 InfLLMv2 (Sparse Attention)

**Paper**: arXiv:2509.24663

Dense-sparse switchable: below `dense_len` (8192) uses standard dense SDPA. Above: key compression via mean-pooling → block selection via top-k → local sliding window.

**Block selection**: `I(i) = I_init ∪ I_local(i) ∪ I_topk(i)` — initial tokens + sliding window + top-k blocks. Parameter-free (no learned compression).

Claims: 4x faster than dense while retaining 98.1% performance.

### 4.4 Performance Claims

- 3.5x inference speed vs Qwen3-8B at 256K tokens
- First 9B model processing 1M tokens on consumer RTX 5090
- KV cache under 6GB for million-token inference
- ~9.5B parameters (expanded from 8B base via GQA→MHA in linear layers)

---

## 5. Component Mapping

### Reusable As-Is from Framework

| Component | Framework Item | Notes |
|-----------|---------------|-------|
| RMSNorm (x*w) | `layers/rms_norm.hpp` | Standard variant, exact match |
| VocabEmbedding | `layers/vocab_embedding.hpp` | Need to add `* scale_emb` after |
| LMHead | `layers/lm_head.hpp` | Need to add `/ 16` scaling before |
| ops::linear | `ops/ops.hpp` | For all projections |
| ops::silu | `ops/ops.hpp` | MLP activation |
| ops::llm::rope_cos_sin | `ops/llm.hpp` | RoPE for lightning layers |
| ops::llm::apply_rope | `ops/llm.hpp` | RoPE for lightning layers |
| ops::llm::repeat_kv | `ops/llm.hpp` | GQA expansion for dense layers |
| ops::llm::sdpa | `ops/llm.hpp` | Dense attention (within dense_len) |
| ops::llm::build_kv_causal_mask_with_attention | `ops/llm.hpp` | Causal masking for dense layers |
| ops::append_kv_cache | `ops/kv_cache.hpp` | KV cache for dense layers |

### Needs Modification

| Component | What Changes | Approach |
|-----------|-------------|----------|
| Embedding scaling | `embed * 12` | Multiply after VocabEmbedding::forward() |
| LM head scaling | `lm_head(x / 16)` | Divide input before LMHead::forward() |
| Residual depth scaling | `res + out * 0.2475` | Apply scale factor in decoder layer |
| Output gating (dense) | `attn * sigmoid(o_gate(x))` | New weight + sigmoid op in attention |
| Output gating (lightning) | `o_norm(o) * sigmoid(z_proj(x))` | New weight + norm + sigmoid in attention |

### Completely New Implementation Needed

| Component | Algorithm | Complexity | Priority |
|-----------|-----------|------------|----------|
| **Simple GLA** | Linear attention with ALiBi decay: `S[t] = gamma * S[t-1] + k^T ⊗ v; y = q @ S` | Medium — TensorIterator + Variable state | **P0 — core** |
| **ALiBi slope computation** | Geometric slope tensor per head | Low — const computation | P0 |
| **Per-head QK RMSNorm** | RMSNorm applied at head dimension | Low — reuse RMSNorm on reshaped tensor | P0 |
| **Hybrid dispatcher** | Per-layer routing based on mixer_types | Low — if/else in decoder | P0 |
| **InfLLMv2 sparse attention** | Key compression + top-k block selection for long ctx | **High** — complex sparse ops | **P1 — deferred** |

### Implementation Strategy for GLA

**Cannot use `ops::linear_attention()`** — that implements GatedDeltaNet (conv1d + delta rule + beta), which is a DIFFERENT algorithm. Simple GLA has:
- **No conv1d** pre-processing
- **No delta rule** (no beta, no memory query)
- **Fixed ALiBi decay** slopes instead of learned gates
- Simpler recurrence: `S[t] = gamma * S[t-1] + outer(k[t], v[t])`

**Approach**: Implement via `TensorIterator` (same pattern as qwen3_5's linear attention fallback) with:
- Body: multiply state by decay, add outer product of k and v, query with q
- State variable: `[batch, 32, 128, 128]` per lightning layer (always f32)
- Sliced inputs: q, k, v along sequence dim
- No merged inputs except state (decay is constant per head)

### InfLLMv2 Sparse Attention — Deferred

For initial implementation, **use standard dense SDPA** for MiniCPM4 layers (correct for seq_len ≤ 8192). The InfLLMv2 sparse optimization is a **performance feature** for long context, not a correctness requirement for short sequences. It can be added in a later phase.

---

## 6. External Dependencies

The Python code imports from:
- `transformers`: PreTrainedModel, ACT2FN, Cache, DynamicCache, attention mask utils
- `fla`: Flash Linear Attention library (`chunk_simple_gla`, `fused_recurrent_simple_gla`) — the GLA algorithm
- `einops`: tensor rearrangement
- `infllm_v2`: InfLLMv2 sparse attention operators (deferred)
- `flash_attn`: Flash Attention v2 (not needed — framework has SDPA)

---

## 7. Key Implementation Risks

1. **GLA recurrence accuracy**: The TensorIterator implementation must match `chunk_simple_gla` numerically. Test with known inputs.
2. **ALiBi slopes**: Must be exact — even small errors compound across sequence length.
3. **Scaling factors**: Three MuP scaling points (embed, residual, lm_head) must all be present. Missing any one → garbage output.
4. **HyPE correctness**: Dense layers must NOT apply RoPE. Lightning layers MUST apply RoPE. Swapping → catastrophic failure.
5. **Weight shape mismatch**: Dense layers have [256, 4096] K/V (GQA), lightning have [4096, 4096] (MHA). The hybrid dispatcher must select correct projection dims.
6. **Float32 accumulation**: GLA state update must use float32 (same as qwen3_5 recurrent state). Using f16 → divergence.
