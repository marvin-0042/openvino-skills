# MiniCPM-SALA: Phase 2 Design
*Date: 2026-03-15*

---

## 1. Interface Contract

### 1.1 Config Struct

```cpp
struct MiniCPMSALAConfig {
    // Core dimensions
    std::string architecture = "minicpm_sala";
    int32_t hidden_size = 4096;
    int32_t num_hidden_layers = 32;
    int32_t num_attention_heads = 32;        // Q heads (both layer types)
    int32_t num_key_value_heads = 2;         // KV heads for dense layers (GQA 32:2)
    int32_t head_dim = 128;                  // Per-head dimension
    int32_t intermediate_size = 16384;       // MLP expansion (4x)
    int32_t vocab_size = 73448;
    int32_t max_position_embeddings = 524288;

    // Normalization
    float rms_norm_eps = 1e-6f;

    // Position encoding
    float rope_theta = 10000.0f;

    // Activation
    std::string hidden_act = "silu";

    // Embedding
    bool tie_word_embeddings = false;

    // MuP scaling
    int32_t scale_emb = 12;                  // embed_tokens(ids) * 12
    float scale_depth = 1.4f;                // residual scaling numerator
    int32_t dim_model_base = 256;            // lm_head divisor: hidden_size / dim_model_base = 16

    // Hybrid dispatch — 32 entries: "minicpm4" (dense) or "lightning-attn" (linear)
    std::vector<std::string> mixer_types;

    // Lightning attention config
    int32_t lightning_nh = 32;               // Lightning Q heads (MHA)
    int32_t lightning_nkv = 32;              // Lightning KV heads (MHA, no GQA)
    int32_t lightning_head_dim = 128;

    // Layer feature flags
    bool attn_use_rope = false;              // Dense layers: NoPE (HyPE)
    bool lightning_use_rope = true;          // Lightning layers: RoPE (HyPE)
    bool attn_use_output_gate = true;        // Dense: o_gate sigmoid gating
    bool qk_norm = true;                    // Lightning: per-head QK RMSNorm
    bool use_output_norm = true;             // Lightning: o_norm after attention
    bool use_output_gate = true;             // Lightning: z_proj sigmoid gating

    // Computed helpers
    float depth_scale_factor() const {
        return scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
        // = 1.4 / sqrt(32) ≈ 0.2475
    }
    float lm_head_scale() const {
        return static_cast<float>(hidden_size) / static_cast<float>(dim_model_base);
        // = 4096 / 256 = 16.0
    }
    bool is_dense_layer(int32_t idx) const {
        return idx < static_cast<int32_t>(mixer_types.size()) && mixer_types[idx] == "minicpm4";
    }

    // Parse from config.json (like Qwen3_5Config::from_json_file)
    static MiniCPMSALAConfig from_json_file(const std::filesystem::path& model_dir);
};
```

**Config source mapping** (JSON field → struct field):

| JSON Field | Struct Field | Notes |
|-----------|-------------|-------|
| `hidden_size` | `hidden_size` | Direct |
| `num_hidden_layers` | `num_hidden_layers` | Direct |
| `num_attention_heads` | `num_attention_heads` | Direct |
| `num_key_value_heads` | `num_key_value_heads` | Dense GQA only |
| `head_dim` | `head_dim` | Direct |
| `intermediate_size` | `intermediate_size` | Direct |
| `vocab_size` | `vocab_size` | Direct |
| `max_position_embeddings` | `max_position_embeddings` | Direct |
| `rms_norm_eps` | `rms_norm_eps` | Direct |
| `rope_theta` | `rope_theta` | Direct |
| `hidden_act` | `hidden_act` | Direct |
| `tie_word_embeddings` | `tie_word_embeddings` | Direct |
| `scale_emb` | `scale_emb` | MuP |
| `scale_depth` | `scale_depth` | MuP |
| `dim_model_base` | `dim_model_base` | MuP |
| `mixer_types` | `mixer_types` | Array of 32 strings |
| `lightning_nh` | `lightning_nh` | Direct |
| `lightning_nkv` | `lightning_nkv` | Direct |
| `lightning_head_dim` | `lightning_head_dim` | Direct |
| `attn_use_rope` | `attn_use_rope` | HyPE: false for dense |
| `lightning_use_rope` | `lightning_use_rope` | HyPE: true for linear |
| `attn_use_output_gate` | `attn_use_output_gate` | Direct |
| `qk_norm` | `qk_norm` | Direct |
| `use_output_norm` | `use_output_norm` | Direct |
| `use_output_gate` | `use_output_gate` | Direct |

### 1.2 Class Hierarchy

```
MiniCPMSALAConfig (struct, no base)
    ↕ used by all classes

MiniCPMSALADenseAttention : Module
    ├─ Weights: q_proj, k_proj, v_proj, o_proj, o_gate (5 params)
    ├─ State: KV cache via ops::append_kv_cache
    └─ Forward: (hidden[B,S,4096], beam_idx[B], attn_mask) → [B,S,4096]

MiniCPMSALALightningAttention : Module
    ├─ Weights: q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, o_norm, z_proj (8 params)
    ├─ State: Recurrent [B,32,128,128] f32 via Variable/ReadValue/Assign
    └─ Forward: (hidden[B,S,4096], beam_idx[B], rope_cos, rope_sin) → [B,S,4096]

MiniCPMSALAMLP : Module
    ├─ Weights: gate_proj, up_proj, down_proj (3 params)
    └─ Forward: (x[B,S,4096]) → [B,S,4096]

MiniCPMSALADecoderLayer : Module
    ├─ Sub-modules: input_layernorm (RMSNorm), post_attention_layernorm (RMSNorm)
    ├─ Sub-modules: dense_attn_ (unique_ptr) OR lightning_attn_ (unique_ptr)
    ├─ Sub-modules: mlp_
    └─ Forward: (hidden[B,S,4096], beam_idx[B], rope_cos, rope_sin,
    │            attn_mask*, residual?) → (output[B,S,4096], residual[B,S,4096])

MiniCPMSALAModel : Module
    ├─ Sub-modules: embed_tokens (VocabEmbedding), layers[32] (DecoderLayer), norm (RMSNorm)
    └─ Forward: (input_ids[B,S], position_ids[B,S], beam_idx[B], attn_mask[B,S])
    │           → hidden[B,S,4096]

MiniCPMSALAForCausalLM : Module
    ├─ Sub-modules: model_ (MiniCPMSALAModel), lm_head_ (LMHead)
    └─ Forward: (input_ids[B,S], position_ids[B,S], beam_idx[B], attn_mask[B,S])
                → logits[B,S,73448]
```

**Constructor signatures:**

```cpp
// All constructors follow: (BuilderContext& ctx, std::string name, config, Module* parent)
MiniCPMSALADenseAttention(BuilderContext& ctx, const std::string& name,
                           const MiniCPMSALAConfig& cfg, Module* parent = nullptr);

MiniCPMSALALightningAttention(BuilderContext& ctx, const std::string& name,
                               const MiniCPMSALAConfig& cfg, int32_t layer_idx,
                               Module* parent = nullptr);

MiniCPMSALAMLP(BuilderContext& ctx, const std::string& name,
                const MiniCPMSALAConfig& cfg, Module* parent = nullptr);

MiniCPMSALADecoderLayer(BuilderContext& ctx, const std::string& name,
                         const MiniCPMSALAConfig& cfg, int32_t layer_idx,
                         Module* parent = nullptr);

MiniCPMSALAModel(BuilderContext& ctx, const MiniCPMSALAConfig& cfg,
                  Module* parent = nullptr);

MiniCPMSALAForCausalLM(BuilderContext& ctx, const MiniCPMSALAConfig& cfg,
                        Module* parent = nullptr);
```

### 1.3 Weight Mapping Table

#### Global Weights (3)

| Weight Name | Shape | Class | Used As |
|------------|-------|-------|---------|
| `model.embed_tokens.weight` | [73448, 4096] | MiniCPMSALAModel | VocabEmbedding lookup |
| `model.norm.weight` | [4096] | MiniCPMSALAModel | Final RMSNorm |
| `lm_head.weight` | [73448, 4096] | MiniCPMSALAForCausalLM | LMHead projection |

#### Per-Layer Shared Weights (all 32 layers, 5 weights each = 160)

| Weight Pattern | Shape | Class | Used As |
|---------------|-------|-------|---------|
| `model.layers.N.input_layernorm.weight` | [4096] | DecoderLayer | Pre-attention RMSNorm |
| `model.layers.N.post_attention_layernorm.weight` | [4096] | DecoderLayer | Pre-MLP RMSNorm |
| `model.layers.N.mlp.gate_proj.weight` | [16384, 4096] | MLP | SwiGLU gate |
| `model.layers.N.mlp.up_proj.weight` | [16384, 4096] | MLP | SwiGLU up |
| `model.layers.N.mlp.down_proj.weight` | [4096, 16384] | MLP | SwiGLU down |

#### Dense Attention Weights (8 layers: 0,9,16,17,22,29,30,31 — 5 weights each = 40)

| Weight Pattern | Shape | Class | Used As |
|---------------|-------|-------|---------|
| `model.layers.N.self_attn.q_proj.weight` | [4096, 4096] | DenseAttention | Q projection (32 heads) |
| `model.layers.N.self_attn.k_proj.weight` | [256, 4096] | DenseAttention | K projection (2 KV heads) |
| `model.layers.N.self_attn.v_proj.weight` | [256, 4096] | DenseAttention | V projection (2 KV heads) |
| `model.layers.N.self_attn.o_proj.weight` | [4096, 4096] | DenseAttention | Output projection |
| `model.layers.N.self_attn.o_gate.weight` | [4096, 4096] | DenseAttention | Sigmoid output gate |

#### Lightning Attention Weights (24 layers: all others — 8 weights each = 192)

| Weight Pattern | Shape | Class | Used As |
|---------------|-------|-------|---------|
| `model.layers.N.self_attn.q_proj.weight` | [4096, 4096] | LightningAttention | Q projection (32 heads) |
| `model.layers.N.self_attn.k_proj.weight` | [4096, 4096] | LightningAttention | K projection (32 KV heads MHA) |
| `model.layers.N.self_attn.v_proj.weight` | [4096, 4096] | LightningAttention | V projection (32 KV heads MHA) |
| `model.layers.N.self_attn.o_proj.weight` | [4096, 4096] | LightningAttention | Output projection |
| `model.layers.N.self_attn.q_norm.weight` | [4096] | LightningAttention | RMSNorm on Q (pre-reshape) |
| `model.layers.N.self_attn.k_norm.weight` | [4096] | LightningAttention | RMSNorm on K (pre-reshape) |
| `model.layers.N.self_attn.o_norm.weight` | [4096] | LightningAttention | RMSNorm on attn output |
| `model.layers.N.self_attn.z_proj.weight` | [4096, 4096] | LightningAttention | Sigmoid output gate |

**Total: 3 + 160 + 40 + 192 = 395** (+ 6 sparse_config weights not loaded = 401 in manifest)

### 1.4 State Management Plan

| Variable ID | Shape | Type | Layer Type | Created | Read | Updated | Sink |
|------------|-------|------|-----------|---------|------|---------|------|
| KV cache (×8 dense layers, 2 vars each) | K: [B,2,S_total,128], V: same | model dtype | Dense | `ops::append_kv_cache` auto | Each forward | Append each step | Auto |
| `recurrent_state.{idx}` (×24 lightning layers) | [B, 32, 128, 128] | **f32 always** | Lightning | `broadcast_to(const_scalar(0.0f), shape)` → `ReadValue` | Start of forward | End of TensorIterator | `Assign` → `ctx().register_sink()` |

**State variable counts:**
- Dense: 8 layers × 2 (K+V) = 16 KV cache variables (managed by `ops::append_kv_cache`)
- Lightning: 24 layers × 1 recurrent = 24 recurrent state variables (managed manually)
- **Total: 40 state variables**

**Beam search support:** After `ReadValue`, apply `ops::gather(state, beam_idx, 0)` to reorder states for beam search.

### 1.5 Invariants

1. `mixer_types.size() == num_hidden_layers == 32`
2. Dense layers (mixer_types[i] == "minicpm4"): NoPE, GQA 32:2, KV cache, o_gate sigmoid
3. Lightning layers (mixer_types[i] == "lightning-attn"): RoPE, MHA 32:32, recurrent state, q/k_norm, o_norm, z_proj sigmoid
4. **All three MuP scaling factors must be present**: embed×12, residual×0.2475, lm_head÷16
5. **GLA recurrent state always f32** regardless of model compute dtype
6. **RMSNorm variant: `x * w`** (NOT `x * (1+w)`) — framework's standard RMSNorm matches
7. **QK norm weight shape [4096]** — applied on flat [B,S,4096] BEFORE reshape to heads
8. **ALiBi gamma constants** — precomputed at graph construction, constant per head, do not change across timesteps

---

## 2. Dependency Graph

### 2.1 Build Order

```
MiniCPMSALAConfig                    ← Parse from JSON
    ↓
MiniCPMSALADenseAttention            ← Uses: ops::linear, ops::llm::sdpa, ops::llm::repeat_kv,
│                                           ops::append_kv_cache, nn::sigmoid, RMSNorm (layers/)
│                                           build_kv_causal_mask_with_attention
MiniCPMSALALightningAttention        ← Uses: ops::linear, ops::rms, ops::llm::apply_rope,
│                                           ops::llm::rope_cos_sin, nn::sigmoid,
│                                           TensorIterator, Variable, ReadValue, Assign,
│                                           ops::const_scalar, shape::broadcast_to, shape::make
MiniCPMSALAMLP                       ← Uses: ops::linear, ops::silu
    ↓
MiniCPMSALADecoderLayer              ← Uses: RMSNorm (layers/), hybrid dispatch
    ↓
MiniCPMSALAModel                     ← Uses: VocabEmbedding (layers/), ops::llm::rope_cos_sin
    ↓
MiniCPMSALAForCausalLM               ← Uses: LMHead (layers/)
    ↓
build_minicpm_sala_model()           ← Builder function
    ↓
Registration (ModelBuilder + safetensors_modeling)
    ↓
CMakeLists.txt update
```

### 2.2 Test Order

```
1. Build verification      → Compiles with zero errors
2. Shape verification      → [B,S,vocab_size] output, all finite
3. Semantic verification   → "The capital of France is" → "Paris" in top-k (FP32)
4. Onion-peeling           → Per-layer shape and NaN checks
5. Cross-precision         → FP32 vs INT4 top-1 agreement
6. E2E pipeline            → greedy_causal_lm.exe runs end-to-end
```

### 2.3 Component Dependencies

| Class | Framework Layers | Framework Ops | OpenVINO Core |
|-------|-----------------|---------------|---------------|
| DenseAttention | — | `ops::linear`, `ops::llm::sdpa`, `ops::llm::repeat_kv`, `ops::llm::build_kv_causal_mask_with_attention`, `ops::append_kv_cache` | `ov::op::v0::Sigmoid` |
| LightningAttention | — | `ops::linear`, `ops::rms`, `ops::llm::apply_rope`, `ops::const_scalar`, `shape::make`, `shape::broadcast_to` | `ov::op::v0::Sigmoid`, `ov::op::v0::TensorIterator`, `ov::op::util::Variable`, `ov::op::v6::ReadValue`, `ov::opset13::Assign`, `ov::op::v0::Parameter`, `ov::op::v0::Result`, `ov::op::v0::Squeeze`, `ov::op::v0::Unsqueeze`, `ov::op::v0::Constant`, `ov::op::v1::Multiply`, `ov::op::v1::Add`, `ov::op::v1::ReduceSum` |
| MLP | — | `ops::linear`, `ops::silu` | — |
| DecoderLayer | `RMSNorm` | — | — |
| Model | `VocabEmbedding` | `ops::llm::rope_cos_sin` | — |
| ForCausalLM | `LMHead` | — | — |

---

## 3. Critical Path Pseudocode

> **Convention**: All pseudocode uses actual framework API from memory.md.
> `register_parameter("name")` returns `WeightParameter&`, accessed via `.value()` in forward.
> Shapes use symbolic dims: B=batch, S=seq_len, H=hidden=4096, NH=32, HD=128.

### 3.1 MiniCPMSALADenseAttention

```
Constructor(ctx, "self_attn", cfg, parent):
    num_heads_ = 32
    num_kv_heads_ = 2
    head_dim_ = 128
    scaling_ = 1.0f / sqrt(128.0f)
    q_proj_ = &register_parameter("q_proj.weight")
    k_proj_ = &register_parameter("k_proj.weight")
    v_proj_ = &register_parameter("v_proj.weight")
    o_proj_ = &register_parameter("o_proj.weight")
    o_gate_ = &register_parameter("o_gate.weight")

Forward(hidden_states[B,S,4096], beam_idx[B], attention_mask*):
    # Projections
    q = ops::linear(hidden_states, q_proj_->value())           # [B, S, 4096]
    k = ops::linear(hidden_states, k_proj_->value())           # [B, S, 256]
    v = ops::linear(hidden_states, v_proj_->value())           # [B, S, 256]

    # Reshape to heads + permute to [B, H, S, D]
    q = q.reshape({0, 0, 32, 128}).permute({0, 2, 1, 3})      # [B, 32, S, 128]
    k = k.reshape({0, 0, 2, 128}).permute({0, 2, 1, 3})       # [B, 2, S, 128]
    v = v.reshape({0, 0, 2, 128}).permute({0, 2, 1, 3})       # [B, 2, S, 128]

    # NO RoPE — HyPE: dense layers use NoPE

    # KV cache
    cache_prefix = full_path()
    (k_cached, v_cached) = ops::append_kv_cache(k, v, beam_idx,
                                                 2, 128, cache_prefix, ctx())
    # k_cached: [B, 2, S_total, 128], v_cached: same

    # GQA expansion
    k_expanded = ops::llm::repeat_kv(k_cached, 32, 2, 128)    # [B, 32, S_total, 128]
    v_expanded = ops::llm::repeat_kv(v_cached, 32, 2, 128)    # [B, 32, S_total, 128]

    # Attention
    policy = &ctx().op_policy()
    mask = ops::llm::build_kv_causal_mask_with_attention(q, k_expanded, *attention_mask)
    attn = ops::llm::sdpa(q, k_expanded, v_expanded, scaling_, 3, &mask, false, policy)
                                                                # [B, 32, S, 128]

    # Merge heads
    merged = attn.permute({0, 2, 1, 3}).reshape({0, 0, 4096})  # [B, S, 4096]

    # Output gating: merged * sigmoid(o_gate(input))
    gate = ops::linear(hidden_states, o_gate_->value())        # [B, S, 4096]
    gate_sig = Tensor(make_shared<ov::op::v0::Sigmoid>(gate.output()), op_ctx)
    gated = merged * gate_sig                                   # [B, S, 4096]

    # Output projection
    return ops::linear(gated, o_proj_->value())                 # [B, S, 4096]
```

### 3.2 MiniCPMSALALightningAttention

```
Constructor(ctx, "self_attn", cfg, layer_idx, parent):
    layer_idx_ = layer_idx
    num_heads_ = 32       # lightning_nh (MHA)
    head_dim_ = 128       # lightning_head_dim
    eps_ = cfg.rms_norm_eps
    scale_ = 1.0f / sqrt(128.0f)

    q_proj_ = &register_parameter("q_proj.weight")
    k_proj_ = &register_parameter("k_proj.weight")
    v_proj_ = &register_parameter("v_proj.weight")
    o_proj_ = &register_parameter("o_proj.weight")
    q_norm_ = &register_parameter("q_norm.weight")
    k_norm_ = &register_parameter("k_norm.weight")
    o_norm_ = &register_parameter("o_norm.weight")
    z_proj_ = &register_parameter("z_proj.weight")

    # Precompute ALiBi decay factors (constant, embedded in graph)
    gamma_ = compute_alibi_gamma(32)   # vector<float>, 32 values in (0, 1)

Forward(hidden_states[B,S,4096], beam_idx[B], rope_cos, rope_sin):
    op_ctx = ctx().op_context()

    # === Projections ===
    q = ops::linear(hidden_states, q_proj_->value())           # [B, S, 4096]
    k = ops::linear(hidden_states, k_proj_->value())           # [B, S, 4096]
    v = ops::linear(hidden_states, v_proj_->value())           # [B, S, 4096]

    # === QK Normalization ===
    # q_norm weight is [4096] — apply BEFORE reshape (on flat hidden dim)
    q = ops::rms(q, q_norm_->value(), eps_)                    # [B, S, 4096]
    k = ops::rms(k, k_norm_->value(), eps_)                    # [B, S, 4096]

    # === Reshape to heads ===
    q = q.reshape({0, 0, 32, 128})                             # [B, S, 32, 128]
    k = k.reshape({0, 0, 32, 128})                             # [B, S, 32, 128]
    v = v.reshape({0, 0, 32, 128})                             # [B, S, 32, 128]

    # === RoPE (HyPE: lightning layers use RoPE) ===
    # apply_rope expects [B, H, S, D] format
    q = q.permute({0, 2, 1, 3})                                # [B, 32, S, 128]
    k = k.permute({0, 2, 1, 3})                                # [B, 32, S, 128]

    policy = &ctx().op_policy()
    q = ops::llm::apply_rope(q, rope_cos, rope_sin, 128, policy)
    k = ops::llm::apply_rope(k, rope_cos, rope_sin, 128, policy)

    # Back to [B, S, H, D] for TensorIterator slicing along axis=1
    q = q.permute({0, 2, 1, 3})                                # [B, S, 32, 128]
    k = k.permute({0, 2, 1, 3})                                # [B, S, 32, 128]

    # === Cast to f32 for recurrence ===
    q = q.to(ov::element::f32)
    k = k.to(ov::element::f32)
    v = v.to(ov::element::f32)

    # === Recurrent state setup ===
    batch = shape::dim(hidden_states, 0)
    recurrent_shape = shape::make({batch,
        ops::const_vec(op_ctx, {32}),
        ops::const_vec(op_ctx, {128}),
        ops::const_vec(op_ctx, {128})})
    recurrent_init = shape::broadcast_to(
        Tensor(ops::const_scalar(op_ctx, 0.0f), op_ctx), recurrent_shape)

    state_prefix = "recurrent_state." + to_string(layer_idx_)
    recurrent_info = VariableInfo{PartialShape{-1, 32, 128, 128}, f32, state_prefix}
    recurrent_var = make_shared<Variable>(recurrent_info)
    recurrent_read = make_shared<ReadValue>(recurrent_init.output(), recurrent_var)
    recurrent_cached = ops::gather(Tensor(recurrent_read, op_ctx), beam_idx, 0)

    # === TensorIterator for GLA recurrence ===
    body = build_simple_gla_body(32, 128, scale_, gamma_)   # See §3.2.1

    ti = make_shared<TensorIterator>()
    ti->set_body(body)

    # Sliced inputs: iterate over sequence dim (axis=1)
    ti->set_sliced_input(body_q, q.output(), 0, 1, 1, -1, 1)
    ti->set_sliced_input(body_k, k.output(), 0, 1, 1, -1, 1)
    ti->set_sliced_input(body_v, v.output(), 0, 1, 1, -1, 1)

    # Merged input: recurrent state (carried across iterations)
    ti->set_merged_input(body_state, recurrent_cached.output(), body_state_result)

    # Outputs
    recurrent_final = ti->get_iter_value(body_state_result, -1)
    attn_output = ti->get_concatenated_slices(body_y_result, 0, 1, 1, -1, 1)
                                                                # [B, S, 32, 128]

    # === Store state ===
    recurrent_assign = make_shared<Assign>(recurrent_final, recurrent_var)
    ctx().register_sink(recurrent_assign)

    # === Reshape, normalize, gate, project ===
    attn_output = attn_output.reshape({0, 0, 4096})            # [B, S, 4096]
    attn_output = ops::rms(attn_output, o_norm_->value(), eps_) # [B, S, 4096]
    gate = ops::linear(hidden_states, z_proj_->value())        # [B, S, 4096]
    gate_sig = Tensor(make_shared<ov::op::v0::Sigmoid>(gate.output()), op_ctx)
    attn_output = attn_output * gate_sig                        # [B, S, 4096]

    return ops::linear(attn_output, o_proj_->value())           # [B, S, 4096]
```

#### 3.2.1 Simple GLA TensorIterator Body

**Algorithm per timestep per head:**
```
S[t] = gamma * S[t-1] + outer(k[t], v[t])
y[t] = (q[t] @ S[t]) * scale
```

Where gamma is a FIXED ALiBi decay constant per head (NOT learned, NOT per-timestep).

```
build_simple_gla_body(num_heads=32, head_dim=128, scale, gamma_values):
    # Parameters: single timestep inputs
    q_t = Parameter(f32, {-1, 1, 32, 128})     # [B, 1, H, K]
    k_t = Parameter(f32, {-1, 1, 32, 128})     # [B, 1, H, K]
    v_t = Parameter(f32, {-1, 1, 32, 128})     # [B, 1, H, V]
    state_t = Parameter(f32, {-1, 32, 128, 128})  # [B, H, K, V]

    axis_seq = Constant(i64, {1}, {1})

    # Squeeze sequence dim: [B, 1, H, D] → [B, H, D]
    q_s = Squeeze(q_t, axis_seq)               # [B, 32, 128]
    k_s = Squeeze(k_t, axis_seq)               # [B, 32, 128]
    v_s = Squeeze(v_t, axis_seq)               # [B, 32, 128]

    # Gamma: constant ALiBi decay per head [1, 32, 1, 1]
    gamma_const = Constant(f32, {1, 32, 1, 1}, gamma_values)

    # State decay: S = gamma * S[t-1]
    state_decay = Multiply(state_t, gamma_const, NUMPY)   # [B, 32, 128, 128]

    # Outer product: k^T ⊗ v = k_col * v_row
    k_col = Unsqueeze(k_s, Constant(i64, {1}, {-1}))      # [B, 32, 128, 1]
    v_row = Unsqueeze(v_s, Constant(i64, {1}, {-2}))       # [B, 32, 1, 128]
    outer = Multiply(k_col, v_row, NUMPY)                  # [B, 32, 128, 128]

    # State update: S[t] = gamma * S[t-1] + outer(k, v)
    state_new = Add(state_decay, outer, NUMPY)             # [B, 32, 128, 128]

    # Query state: y = q @ S * scale
    # y_v = sum_k(q_k * S_kv) for each v dimension
    q_exp = Unsqueeze(q_s, Constant(i64, {1}, {-1}))       # [B, 32, 128, 1]
    y_prod = Multiply(state_new, q_exp, NUMPY)             # [B, 32, 128, 128]
    y_sum = ReduceSum(y_prod,
                      Constant(i64, {1}, {-2}), false)     # [B, 32, 128]

    # Scale
    scale_const = Constant(f32, {}, {scale})
    y_scaled = Multiply(y_sum, scale_const, NUMPY)         # [B, 32, 128]

    # Restore sequence dim
    y_out = Unsqueeze(y_scaled, axis_seq)                  # [B, 1, 32, 128]

    # Build body model
    state_result = Result(state_new)
    y_result = Result(y_out)
    body = Model(
        outputs={state_result.output(0), y_result.output(0)},
        params={q_t, k_t, v_t, state_t}
    )
    return body
```

**ALiBi gamma computation** (at graph construction time, in constructor):
```cpp
std::vector<float> compute_alibi_gamma(int num_heads) {
    // For power-of-2 num_heads:
    // start = 2^(-(2^-(log2(n) - 3)))
    // slopes[i] = start^(i+1) for i in 0..n-1
    // gamma[i] = exp(-slopes[i])
    float start = std::pow(2.0f, -(std::pow(2.0f,
        -(std::log2(static_cast<float>(num_heads)) - 3.0f))));
    std::vector<float> gamma(num_heads);
    for (int i = 0; i < num_heads; ++i) {
        float slope = std::pow(start, static_cast<float>(i + 1));
        gamma[i] = std::exp(-slope);
    }
    return gamma;
}
// For 32 heads: gamma[0] ≈ 0.431, gamma[31] ≈ 0.996
// Head 0 decays fastest (short memory), head 31 slowest (long memory)
```

### 3.3 MiniCPMSALAMLP

```
Constructor(ctx, "mlp", cfg, parent):
    gate_proj_ = &register_parameter("gate_proj.weight")
    up_proj_   = &register_parameter("up_proj.weight")
    down_proj_ = &register_parameter("down_proj.weight")

Forward(x[B,S,4096]):
    gate = ops::linear(x, gate_proj_->value())                 # [B, S, 16384]
    up   = ops::linear(x, up_proj_->value())                   # [B, S, 16384]
    act  = ops::silu(gate) * up                                # [B, S, 16384]
    return ops::linear(act, down_proj_->value())                # [B, S, 4096]
```

### 3.4 MiniCPMSALADecoderLayer

```
Constructor(ctx, "layers.{idx}", cfg, layer_idx, parent):
    layer_type_ = cfg.mixer_types[layer_idx]
    depth_scale_ = cfg.depth_scale_factor()   # 1.4 / sqrt(32) ≈ 0.2475

    input_layernorm_ = RMSNorm(ctx, "input_layernorm", cfg.rms_norm_eps, this)
    post_attention_layernorm_ = RMSNorm(ctx, "post_attention_layernorm", cfg.rms_norm_eps, this)
    mlp_ = MiniCPMSALAMLP(ctx, "mlp", cfg, this)

    if (cfg.is_dense_layer(layer_idx)):
        dense_attn_ = make_unique<MiniCPMSALADenseAttention>(ctx, "self_attn", cfg, this)
    else:
        lightning_attn_ = make_unique<MiniCPMSALALightningAttention>(
            ctx, "self_attn", cfg, layer_idx, this)

Forward(hidden_states[B,S,4096], beam_idx[B],
        rope_cos, rope_sin, attention_mask*,
        residual: optional<Tensor>):

    # Pre-attention norm (fused add+norm if residual exists)
    if (residual.has_value()):
        (normed, next_residual) = input_layernorm_.forward(hidden_states, *residual)
    else:
        normed = input_layernorm_.forward(hidden_states)
        next_residual = hidden_states

    # Hybrid attention dispatch
    if (layer_type_ == "minicpm4"):
        attn_out = dense_attn_->forward(normed, beam_idx, attention_mask)
    else:
        attn_out = lightning_attn_->forward(normed, beam_idx, rope_cos, rope_sin)

    # Depth-scaled attention output for fused post-norm
    attn_scaled = attn_out * depth_scale_                      # [B, S, 4096]

    # Post-attention norm (fused: residual + attn_scaled → norm)
    (normed2, next_residual2) = post_attention_layernorm_.forward(attn_scaled, next_residual)

    # MLP
    mlp_out = mlp_.forward(normed2)

    # Depth-scaled MLP output (for next layer's fused add+norm)
    mlp_scaled = mlp_out * depth_scale_                        # [B, S, 4096]

    return (mlp_scaled, next_residual2)
```

**Residual flow verification:**
```
After fused post-norm: next_residual2 = next_residual + attn_scaled
                                      = residual + attn_out * depth_scale ✓
Next layer input_layernorm fused: new_residual = next_residual2 + mlp_scaled
                                               = (residual + attn*scale) + mlp*scale ✓
```

### 3.5 MiniCPMSALAModel

```
Constructor(ctx, cfg, parent=nullptr):
    cfg_ = cfg
    embed_tokens_ = VocabEmbedding(ctx, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size, this)
    for i in 0..31:
        layers_.emplace_back(ctx, "model.layers[" + to_string(i) + "]", cfg, i, this)
    norm_ = RMSNorm(ctx, "model.norm", cfg.rms_norm_eps, this)

Forward(input_ids[B,S], position_ids[B,S], beam_idx[B], attention_mask[B,S]):
    # Embedding with MuP scaling
    hidden = embed_tokens_.forward(input_ids)                  # [B, S, 4096]
    hidden = hidden * static_cast<float>(cfg_.scale_emb)       # × 12

    # RoPE tables (computed once, shared by all lightning layers)
    policy = &ctx().op_policy()
    (rope_cos, rope_sin) = ops::llm::rope_cos_sin(
        position_ids, 128, cfg_.rope_theta, policy)

    # Layer loop
    optional<Tensor> residual = nullopt
    for i in 0..31:
        (hidden, residual) = layers_[i].forward(
            hidden, beam_idx, rope_cos, rope_sin,
            &attention_mask, residual)

    # Final norm (fuses last mlp_scaled + residual)
    hidden = norm_.forward(hidden, *residual).first            # [B, S, 4096]

    return hidden
```

### 3.6 MiniCPMSALAForCausalLM

```
Constructor(ctx, cfg, parent=nullptr):
    cfg_ = cfg
    model_ = MiniCPMSALAModel(ctx, cfg, this)
    lm_head_ = LMHead(ctx, "lm_head", cfg.vocab_size, cfg.hidden_size, this)
    if (cfg.tie_word_embeddings):
        lm_head_.tie_to(model_.embed_tokens().weight_param())

Forward(input_ids[B,S], position_ids[B,S], beam_idx[B], attention_mask[B,S]):
    hidden = model_.forward(input_ids, position_ids, beam_idx, attention_mask)
                                                                # [B, S, 4096]
    # MuP LM head scaling: divide by (hidden_size / dim_model_base) = 16
    hidden = hidden / cfg_.lm_head_scale()                     # ÷ 16

    return lm_head_.forward(hidden)                             # [B, S, 73448]
```

### 3.7 Builder Function & Registration

#### 3.7.1 Builder Function

```cpp
// In modeling_minicpm_sala.cpp, AFTER namespace close

namespace {

std::shared_ptr<ov::Model> build_minicpm_sala_model(
    const ov::genai::loaders::ModelConfig& config,
    ov::genai::modeling::weights::WeightSource& weight_source,
    ov::genai::modeling::weights::WeightFinalizer& weight_finalizer)
{
    using namespace ov::genai::modeling;
    using namespace ov::genai::modeling::models;

    // Parse full config from JSON (like qwen3_5)
    // ModelConfig only has standard fields; we need mixer_types, scale_*, lightning_*
    auto cfg = MiniCPMSALAConfig::from_json_file(config.model_dir);

    BuilderContext ctx;
    MiniCPMSALAForCausalLM model(ctx, cfg);

    // Load weights
    weights::LoadOptions options;
    options.allow_missing = false;
    options.allow_unmatched = true;     // sparse_config weights won't be loaded
    options.report_missing = true;
    options.report_unmatched = false;
    weights::load_model(model, weight_source, weight_finalizer, options);

    // Create input parameters
    auto input_ids = ctx.parameter("input_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto attention_mask = ctx.parameter("attention_mask", ov::element::i64, ov::PartialShape{-1, -1});
    auto position_ids = ctx.parameter("position_ids", ov::element::i64, ov::PartialShape{-1, -1});
    auto beam_idx = ctx.parameter("beam_idx", ov::element::i32, ov::PartialShape{-1});

    // Set tensor names
    input_ids.output().get_node()->output(0).set_names({"input_ids"});
    attention_mask.output().get_node()->output(0).set_names({"attention_mask"});
    position_ids.output().get_node()->output(0).set_names({"position_ids"});
    beam_idx.output().get_node()->output(0).set_names({"beam_idx"});

    // Forward pass
    auto logits = model.forward(input_ids, position_ids, beam_idx, attention_mask);

    // Build OV model
    auto result = std::make_shared<ov::op::v0::Result>(logits.output());
    result->output(0).set_names({"logits"});
    auto ov_model = ctx.build_model({result->output(0)});

    // Runtime hints
    ov_model->set_rt_info(ov::element::f16,
        {"runtime_options", ov::hint::kv_cache_precision.name()});
    ov_model->set_rt_info(8.0f,
        {"runtime_options", ov::hint::activations_scale_factor.name()});

    return ov_model;
}

} // anonymous namespace
```

#### 3.7.2 ModelBuilder Registration (in modeling_minicpm_sala.cpp)

```cpp
// Lambda IIFE in anonymous namespace, AFTER build function
static bool minicpm_sala_registered = []() {
    ov::genai::loaders::ModelBuilder::instance().register_architecture(
        "minicpm_sala", build_minicpm_sala_model);
    return true;
}();
```

**Note:** `model_type` in config.json is `"minicpm_sala"`. If `ModelConfig::from_hf_json()` falls back to model_type, this registration will match. If it pattern-matches on `"architectures": ["MiniCPMSALAForCausalLM"]`, we may need to add a pattern. Verify during Phase 3.

#### 3.7.3 Safetensors Modeling Dispatch (in safetensors_modeling.cpp)

Add after the qwen3_5 block (before the `else` error):

```cpp
    } else if (hf_config.model_type == "minicpm_sala") {
        auto cfg = ov::genai::modeling::models::MiniCPMSALAConfig::from_json_file(model_dir);
        ov_model = ov::genai::modeling::models::create_minicpm_sala_model(
            cfg, source, finalizer);
    } else {
        throw std::runtime_error("Unsupported model architecture ...");
    }
```

Also add header include:
```cpp
#include "modeling/models/minicpm_sala/modeling_minicpm_sala.hpp"
```

#### 3.7.4 CMakeLists.txt

Add to `modeling/CMakeLists.txt` source list:
```cmake
models/minicpm_sala/modeling_minicpm_sala.cpp
```

---

## 4. Design Notes & Open Questions

### 4.1 QK Norm Weight Shape [4096]

The q_norm/k_norm weights are [4096], not [128]. In qwen3, QK norm weights are [128] (per-head, applied after reshape to [B,H,S,128]). For MiniCPM-SALA, [4096] weights must be applied on flat [B,S,4096] BEFORE reshape. This means normalization is over the full 4096-dim vector, not per-head.

**Decision**: Apply `ops::rms(q, q_norm_weight, eps)` on [B,S,4096], then reshape. Verify against Python code during Phase 3 if results look wrong.

### 4.2 InfLLMv2 Sparse Attention — Deferred

Dense layers use standard SDPA for now (correct for seq_len ≤ 8192). InfLLMv2 sparse optimization deferred to Phase 7+. No code for it in this design.

### 4.3 config.json Parsing

MiniCPM-SALA's config has non-standard fields (mixer_types, scale_emb, lightning_*, etc.) that HFConfig/ModelConfig don't model. Use `from_json_file()` static method to parse config.json directly (same pattern as qwen3_5's `Qwen3_5Config::from_json_file(model_dir)`). Requires a JSON parser — check what qwen3_5 uses.

### 4.4 Weight Name Mapping

HF safetensors use dot notation: `model.layers.0.self_attn.q_proj.weight`
Framework canonical uses brackets: `model.layers[0].self_attn.q_proj.weight`

The `WeightNameMapper` handles this automatically. No custom mapping rules needed (unlike qwen3_5 which had `language_model` prefix variants).

### 4.5 Position IDs Shape

Qwen3 uses `position_ids` with shape [B, S] (2D). Qwen3_5 uses [3, B, S] (3D, for mRoPE with 3 sections). MiniCPM-SALA uses standard RoPE → use 2D [B, S] format (same as qwen3).

---

## 5. File Plan

```
modeling/models/minicpm_sala/
├── modeling_minicpm_sala.hpp     # Config struct + all class declarations
└── modeling_minicpm_sala.cpp     # All implementations + builder + registration
```

Header includes needed:
```cpp
// modeling_minicpm_sala.hpp
#include "modeling/module.hpp"
#include "modeling/builder_context.hpp"
#include "modeling/layers/rms_norm.hpp"
#include "modeling/layers/vocab_embedding.hpp"
#include "modeling/layers/lm_head.hpp"
#include "modeling/ops/ops.hpp"
#include "modeling/ops/llm.hpp"
#include "modeling/ops/kv_cache.hpp"
#include "modeling/ops/nn.hpp"       // for sigmoid
#include "modeling/ops/shape.hpp"
#include "modeling/weights/weight_parameter.hpp"
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <optional>

// modeling_minicpm_sala.cpp (additional)
#include "loaders/model_builder.hpp"
#include "modeling/weights/weight_loader.hpp"
#include <openvino/op/ops.hpp>       // TensorIterator, Variable, ReadValue, Assign
```
