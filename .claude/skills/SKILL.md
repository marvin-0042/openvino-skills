# SKILL.md — Adding New Models & Engine Features to openvino-new-arch
# Unified Edition: V2 Reasoning Framework + V1 Prior Knowledge Bootstrap
#
# Level 1 (Brain): Framework-agnostic reasoning strategies — survives codebase changes
# Level 2 (Hands): Structured discovery checklists — adapts to whatever the code actually says
# Prior knowledge from MiniCPM-SALA sessions is seeded into memory.md, not hardcoded here

---

## Level 1 — The Brain: Reasoning Strategies

These reasoning principles are framework-agnostic. They teach HOW an inference engine
expert thinks. They survive across model architecture changes, framework refactors,
and even porting to a different engine.

### 1.1 Mental Model: What an Inference Engine Does

An inference engine transforms a trained model (weights + architecture description) into
efficient computation on target hardware. Every engine has five subsystems:

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐    ┌────────────┐    ┌───────────┐
│ Configuration│───▸│Weight Loading │───▸│ Graph Building │───▸│ Compilation│───▸│ Execution │
│ (what model) │    │ (get tensors)│    │ (math as DAG) │    │ (optimize) │    │ (run it)  │
└─────────────┘    └──────────────┘    └───────────────┘    └────────────┘    └───────────┘
```

**When analyzing any framework, trace these 5 flows. When re-analyzing after updates,
identify WHICH flows changed.**

### 1.2 The Five Flows: Tracing Through Any Framework

For each flow, the **discovery strategy** tells you what to search for.
The **reasoning** tells you what to think about once you find it.

#### Flow 1: Configuration
**What it does:** Reads a config file and produces typed parameters that control graph construction.
**Discovery strategy:**
- Search for: `config`, `from_json`, `parse`, `architecture`, `model_type`
- Find the struct/class holding model hyperparameters (hidden_size, num_layers, etc.)
- Trace: config file → parser → struct → where consumed

**Reasoning questions:**
- How does the framework decide WHICH model to build? (architecture string? model_type?)
- Is there one config format or multiple?
- Are some fields computed from others? (head_dim = hidden_size / num_heads)
- What happens when a field is missing? (defaults? error?)

#### Flow 2: Weight Loading
**What it does:** Gets weight tensors from files into memory where the graph builder can use them.
**Discovery strategy:**
- Search for: `safetensors`, `gguf`, `load_weight`, `mmap`, `zero_copy`
- Find the weight-access API (e.g., `get_weight("name")` or `ctx.weight("name")`)
- Trace: weight file → loader → named tensor map → graph builder consumption

**Reasoning questions:**
- What formats supported? (safetensors, GGUF, etc.)
- Lazy or eager loading? (mmap/zero-copy vs read-all)
- When does quantization happen? (pre-quantized? in-flight during load? dynamic at runtime?)
- Does the loader have its OWN architecture dispatch? (common: loader has if/else chain separate from graph builder)

#### Flow 3: Graph Construction
**What it does:** Composes mathematical ops into a compute graph (DAG) representing the model.
**Discovery strategy:**
- Find the directory where model implementations live (search for known model names)
- Read 2 implementations: one simple (standard transformer), one complex (hybrid/MoE)
- Identify: Tensor abstraction, available ops, composition pattern, state management

**Reasoning questions:**
- What is the fundamental abstraction? (symbolic tensor? eager tensor? IR node?)
- How do ops compose? (functional? builder pattern? method chaining?)
- How is state managed across inference steps? (explicit variables? framework magic?)
- What ops already exist? (inventory before building new ones)

#### Flow 4: Registration
**What it does:** Connects architecture strings in config to builder functions.
**Discovery strategy:**
- Search for: `register`, `factory`, `builder`, `dispatch`, `supported`
- Find the map: {architecture_string → builder_function}
- Check for static initialization patterns

**Reasoning questions:**
- Automatic (static init) or manual (explicit map population)?
- Can registration be lost? (C++ linker can strip unreferenced static initializers)
- ONE registration point or MULTIPLE? (config parser + graph builder + weight loader may each have own)
- How many GATES exist before the dispatch? (some frameworks have an outer routing allowlist that must ALSO include the new model before it reaches the dispatch — P18)
- How to verify it worked?

#### Flow 5: Execution
**What it does:** Compiles graph for target device, runs token-by-token generate loop.
**Discovery strategy:**
- Find sample apps / pipeline code that runs end-to-end
- Trace: load model → compile → generate loop (prefill → decode → decode → ...)

**Reasoning questions:**
- Entry point for E2E inference? (sample app? Pipeline class?)
- How does the generate loop work?
- Runtime knobs? (device, quantization mode, context length)
- Environment variables / feature flags?

### 1.3 How to Decompose Any Model Architecture

Every transformer-family model composes these building blocks.
When studying a new model, classify each:

#### Attention — the core differentiator
| Pattern | Signature Clue | State Type | Complexity |
|---------|---------------|------------|------------|
| Dense MHA/GQA/MQA | `q_proj, k_proj, v_proj, o_proj` | KV cache grows with seq | O(n²) |
| Sliding window | Same + `sliding_window` config | Bounded KV cache | O(n·w) |
| Sparse (InfLLM-v2) | Selection/routing logic | Sparse index + KV subset | O(n·k) |
| Linear/recurrent | `q_norm, k_norm, z_proj, o_norm` | Fixed-size recurrent state | O(n) |
| Hybrid | `mixer_types` or `layer_types` array | Mixed per layer | Mixed |

**For hybrid models:** look for a per-layer type array in config. Different layer types
have different weights (different projections, different norms).

#### Normalization
| Pattern | Clue | Watch For |
|---------|------|-----------|
| RMSNorm | weight shape [hidden_size], no bias | `x * w` vs `x * (1+w)` variant — check weight values |
| LayerNorm | weight + bias [hidden_size] | `elementwise_affine` flag |
| Pre-norm | Norm BEFORE attn/MLP | Most modern models |
| Residual accumulation | Norm takes (hidden, residual) pair | Separate residual stream |
| Per-head norm | weight shape [head_dim] not [hidden_size] | Applied AFTER reshape to heads, not before (P19) |

**Critical:** `x * w` vs `x * (1+w)` — invisible in diagrams, causes totally wrong output.
Check: if weights are near 0 → additive (1+w) variant. If near 1 → multiplicative (w) variant.

#### Position Encoding
| Type | Where Applied | Config Clues |
|------|--------------|-------------|
| RoPE | Applied to Q, K before attention | `rope_theta`, `rope_scaling` |
| ALiBi | Added to attention scores | `alibi_slopes` or computed from num_heads |
| NoPE | Nowhere | Absence of position config for those layers |
| HyPE | Different per layer type | `attn_use_rope` / `lightning_use_rope` flags |

#### MLP
| Type | Structure | Signature |
|------|-----------|-----------|
| SwiGLU | `silu(gate(x)) * up(x)` → `down(...)` | `gate_proj, up_proj, down_proj` |
| GeGLU | `gelu(gate(x)) * up(x)` → `down(...)` | Same projections, GELU |
| Standard | `act(W1·x)` → `W2·...` | `fc1, fc2` |
| MoE | Router → top-k experts → combine | `gate, experts[N].{w1,w2,w3}` |

#### Python Reference Code & HF Transformers Base Classes
When reading a model's `modeling_*.py`, it imports from HuggingFace `transformers`:
- **Base class**: `PreTrainedModel` — defines weight loading, config handling, `forward()` signature
- **Cache**: `DynamicCache`, `Cache` — KV cache management (what shapes, how updated)
- **Attention mask utils**: how causal mask is constructed, padding mask interaction
- **Activations**: `ACT2FN` lookup table — maps string ("silu") to function

**Only trace the imports the target model actually uses.** Do NOT read all of transformers.
The goal: understand what the base class provides so you know what the model's `forward()`
inherits vs overrides.

#### Special Features
- Embedding scaling: `embed * scale_emb`
- Residual depth scaling: `output * (scale / sqrt(N))` per layer
- Output gating: `output * sigmoid(gate_proj(input))`
- Tied embeddings: LM head shares weights with embedding
- MoE routing: top-k expert selection per token
- Conv1d pre-processing in some linear attention variants

### 1.4 Using Reference Materials (Papers, Blogs)

When you have a paper or technical blog about the target model, extract:

**Mathematical specification** — the equations:
- Attention computation formula (including any decay, gating, scaling)
- State update rules (for recurrent/linear attention)
- Normalization formulas (especially non-standard variants)
- Activation functions and gating mechanisms

**Design rationale** — WHY, not just WHAT:
- Why this attention type for these layers? (efficiency vs quality tradeoff)
- Why this position encoding? (length generalization, training cost)
- What problem does each innovation solve?

**The Python code tells you WHAT. The paper tells you WHY. Both matter.**
WHY is critical for debugging — when output is wrong, knowing the intent helps
identify which code deviates from mathematical specification.

Save extracted paper knowledge in `docs/{model}/analysis.md` under a
"Reference Materials" section with direct quotes of key equations and
rationale statements.

### 1.5 Reasoning About New Engine Capabilities

When adding a new inference capability (not just a new model):

**New attention kernel** (FlashAttention, PagedAttention):
1. What math does it compute? (same as dense attention, more efficiently)
2. What is the interface contract? (inputs → outputs must match what it replaces)
3. Where does it plug in? (replace existing attention op)
4. What state management changes? (page tables, tiling metadata)

**New decoding strategy** (speculative decoding, Medusa heads):
1. What changes in the generate loop? (not the model — how it's called)
2. What additional components needed? (draft model, verification heads)
3. What is the acceptance/rejection logic?
4. How does state management change?

**New quantization scheme** (FP8, AWQ, GPTQ):
1. When are weights quantized? (offline, in-flight, dynamic)
2. What is the dequantization math?
3. What kernels consume quantized format natively?
4. Where in weight loading flow does it happen?

**New architecture pattern** (MoE, SSM/Mamba, hybrid):
1. What new state types? (routing cache, SSM state, conv state)
2. What new ops needed? (top-k routing, selective scan)
3. How does it compose with existing components?
4. What memory/compute tradeoffs?

### 1.6 Design Thinking: Before Writing Code

**Always produce two artifacts before implementation:**

**Interface contract** — WHAT exists and WHAT it promises:
- Config struct: every field, type, default
- Class hierarchy: constructor and forward signatures
- Tensor shapes: input/output for every layer (parameterized)
- Weight mapping: name pattern → class → shape → usage
- State lifecycle: when created, read, updated, consumed
- Invariants: what must always be true

**Dependency graph** — build order and test order:
- Which components must exist before others
- Which existing components are reused / wrapped / replaced
- Critical path through implementation

**When the target model has no close reference in the framework:**
If no existing model shares the same attention/state mechanism:
1. The paper's equations become the PRIMARY spec (not reference code)
2. Design pseudocode must be derived from math, not pattern-matched
3. Identify the MINIMAL new op needed — what is the irreducible kernel?
4. Build and test that new op FIRST (standalone, before the full model)
5. Then compose the model around it using existing components for everything else
6. Expect more Phase 4 bugs — there's no reference to diff against

### 1.7 Accuracy Testing Without Python Reference

When you can't easily run the Python reference (missing dependencies, different
quantization, etc.), use this layered strategy:

**Layer 1 — Graph structure verification (no reference values needed):**
- Build the compute graph
- Compile it (CPU first for determinism)
- Run with dummy input
- Check: output shape is [batch, seq, vocab_size]
- Check: values are finite (not NaN, not Inf, not all-zero)
- Check: value distribution is reasonable (not all same value)
This catches: wrong connections, missing ops, shape mismatches

**Layer 2 — Semantic verification (RECOMMENDED STARTING POINT — no Python needed):**
- Start here in practice — if E2E works, Layer 1 is implicitly verified
- Run full model with FP32 (no quantization) on known prompts:
  - "The capital of France is" → expect "Paris" in top-k
  - "2 + 2 =" → expect "4" in top-k
  - "Hello, my name is" → expect a name or continuation, not garbage
- Run with INT4 quantization → output should still be coherent (maybe lower quality)
This catches: wrong residuals, wrong scaling, wrong attention mask, wrong RoPE

**Layer 3 — Onion-peeling shape/connectivity verification:**
- For each layer (embedding → norm → attention → MLP → decoder → model):
  - Build just that subgraph
  - Verify output shape matches expected from design.md
  - Verify weight names are loaded (not missing)
  - Verify no NaN/Inf propagation
- If Layer N produces NaN but Layer N-1 is fine → bug is in Layer N
This catches: per-layer bugs isolated without needing reference values

**Layer 4 — Cross-precision comparison (FP32 vs quantized):**
- Run same prompt with FP32 and INT4
- Top-1 tokens should mostly agree for short sequences
- Large divergence early = possible quantization bug
This catches: quantization-specific bugs

### 1.8 Persistence Strategy

```
<workspace_root>/
├── CLAUDE.md                              ← Repo-level: commands, links, active work
├── memory.md                              ← Framework knowledge: patterns, pitfalls, inventory
├── docs/{model}/analysis.md               ← Config, weights, architecture, paper references
├── docs/{model}/design.md                 ← Interface contracts, dependency graph, pseudocode
├── docs/{model}/plan.md                   ← Implementation status tracker
├── docs/{model}/test_plan.md              ← ULT + E2E test strategy and results
├── docs/{model}/perf.md                   ← Performance results (future)
├── docs/features/{feature}/...            ← Same structure for engine features
├── openvino-new-arch/                     ← Engine source (C++ code goes here)
└── transformers/                           ← HF transformers (read-only reference)
```

**Rules:**
- After every analysis → save to .md, link from memory.md
- After every design decision → save to design.md
- After every non-trivial bug fix → append to memory.md pitfalls
- After context compaction → read CLAUDE.md → memory.md → current phase doc
- memory.md grows, never resets

### 1.9 Repo Update Protocol

When the repo is updated, determine which case you're in:

**Case A: New model added (framework unchanged)**
- memory.md framework sections still valid
- Skip Phase 0 re-analysis
- Start fresh at Phase 1 (analysis) for the new model
- Reuse everything in memory.md

**Case B: Framework change (new feature, refactor, new patterns)**
- Some memory.md sections are stale
- Run incremental re-analysis:
  1. `git diff` or `git log` to identify what changed
  2. Map changes to the 5 flows — which flows are affected?
  3. Re-trace ONLY the affected flows
  4. Update the corresponding sections in memory.md
  5. Check: do existing model docs still align with updated framework?
- Then proceed with whatever task (new model, new feature, etc.)

**How to detect which case:**
- Only new files in `models/` → Case A
- Changes in `layers/`, `ops/`, `loaders/`, builder context, config parser → Case B
- Changes in build system, samples, tests infrastructure → Case B
- Both → Case B first (re-analyze framework), then Case A (new model)

---

## Level 2 — The Hands: Structured Discovery & Operations

These checklists tell Claude WHAT to discover. Claude reads the codebase and fills in specifics.
Prior knowledge from previous sessions is bootstrapped into memory.md (not hardcoded here).

### 2.1 First Contact with Codebase (Phase 0 — one-time)

**Step 1: Orient** — list top-level structure (2 levels deep)
```
Look for: src/, lib/, include/, tests/, samples/, build/
Identify: main library code vs samples vs tests vs third-party
```

**Step 2: Find model implementations directory**
```
Search for known model names (llama, qwen, phi, mistral)
Find the directory with multiple model subdirectories
Each should have: header + implementation files
```

**Step 3: Read the tensor/op API**
```
Find the "builder context" or "graph builder" abstraction
Understand the Tensor type and how ops compose
Inventory ALL available operations and layers
```

**Step 4: Find registration mechanism**
```
Search for: register, factory, builder, dispatch
Find the map: {architecture_string → builder_function}
Check for MULTIPLE registration points AND outer gates/allowlists
```

**Step 5: Find execution entry point**
```
Find sample app that runs end-to-end
Trace: load → compile → generate loop
Identify runtime knobs and env vars
```

**Step 6: Read two reference implementations end-to-end**
```
Pick one simple (standard transformer) and one complex (hybrid/MoE)
Note consistent patterns (= conventions) and differing patterns (= model-specific)
```

**Step 7: Save everything to memory.md**

### 2.2 Model Analysis Checklist

```markdown
- [ ] Read config.json: every field, type, value
- [ ] Read weight manifest: every unique pattern with shapes, grouped by component
- [ ] **VERIFY weight shapes from actual .safetensors binary header** (8-byte header_size + JSON
      metadata), NOT from Python source annotations — Python constructors may use different
      values than what's serialized (P19)
- [ ] Read Python modeling code: decompose attention, norm, PE, MLP, special features
- [ ] Trace imports into transformers/: base class, cache, mask utils, activations
- [ ] Read paper/blog (if available): extract equations, design rationale
- [ ] Map each component to framework: reuse / modify / new
- [ ] Save to docs/{model}/analysis.md, link from memory.md
```

### 2.3 Design Checklist

```markdown
- [ ] Config struct: all fields, C++ types, defaults
- [ ] Config parsing: standard fields via ModelConfig, or from_json_file() for custom fields (P16)
- [ ] Class hierarchy: constructors, forward signatures, shapes
- [ ] Weight mapping: name → class → shape → usage (verified from safetensors, not Python)
- [ ] State management plan: variables, shapes, lifecycle
- [ ] Dependency graph: build order, test order
- [ ] Critical path pseudocode: using actual framework API from memory.md
- [ ] Save to docs/{model}/design.md, link from memory.md
```

### 2.4 Implementation Checklist

```markdown
- [ ] Header: config struct + class declarations
- [ ] Config parsing: for custom fields (mixer_types, scaling), use from_json_file() —
      ModelConfig only has standard fields (P16)
- [ ] Each layer class (bottom-up per dependency graph)
- [ ] Full model assembly
- [ ] Registration — THREE places if using safetensors_modeling path (P18):
      a. Outer allowlist (model_type check ~line 994)
      b. Inner dispatch branch (builder call ~line 564)
      c. ModelBuilder registry (optional for complex models)
- [ ] CMake re-run: `cmake ..` in build dir after adding new .cpp files
      (GLOB_RECURSE caches at configure time — P15)
- [ ] Build with zero errors
- [ ] All committed with [WIP] per PLAN.md git checkpoint timeline
```

### 2.5 Testing Checklist

```markdown
## ULT — Accuracy (no Python reference needed)
- [ ] Semantic (START HERE): known prompts → reasonable output (FP32 first, then INT4)
      If E2E works, graph structure is implicitly verified
- [ ] Onion-peeling (if semantic fails): each layer subgraph → correct shape, no NaN, weights loaded
- [ ] Cross-precision: FP32 vs INT4 top-1 agreement on short sequences

## E2E
- [ ] FP32 no quantization: coherent output
- [ ] INT4 asymmetric: coherent output
- [ ] INT4 symmetric: coherent output
- [ ] Zero-copy mode works
- [ ] GPU execution works
```

### 2.6 Bug Pattern Reasoning

**Build fails — registration/linker:**
- Match exact registration pattern from reference models in memory.md
- Static initializers can be stripped — is the object file included in build?
- Multiple registration points that all need updating?
- New .cpp not picked up? → cmake re-run needed (GLOB_RECURSE — P15)

**"Unsupported model architecture" at runtime (model compiles fine):**
- TRIPLE dispatch check (P18): outer allowlist + inner dispatch + ModelBuilder registry
- All three must have the new model. Missing the outer allowlist is the most common mistake.
- Check `model_type` string matches exactly between config.json, outer gate, and inner dispatch

**Shape mismatch during graph validation:**
- Weight shape assumptions wrong — ALWAYS verify from safetensors header, not Python (P19)
- Per-head norms (q_norm, k_norm) may have weight [head_dim], not [hidden_size] — apply AFTER reshape
- Check: is the norm applied on flat [B,S,hidden] or reshaped [B,S,H,D]?

**Loads but outputs garbage:**
- Shape check: print shapes at every layer
- Norm variant: `x*w` vs `x*(1+w)` — check weight magnitudes
- Missing residual connection = garbage after few layers
- Wrong RoPE theta or variant
- Missing scaling factors (MuP: embed, residual, lm_head — miss ANY one → garbage)
- HyPE direction: which layers get RoPE vs NoPE — swapping is catastrophic

**Namespace errors in model code:**
- `ops::nn::sigmoid()` not `nn::sigmoid()` — nn is nested under ops (P14)
- `ov::opset13::Assign` needs `<openvino/opsets/opset13.hpp>` — catch-all ops.hpp doesn't cover it (P17)

**Works on CPU, crashes on GPU:**
- Data type mismatch
- Memory layout expectations differ per device

**Long-context performance cliff:**
- TensorIterator-based recurrence processes prefill sequentially (one timestep at a time)
- At 4K tokens with 24 linear layers = 4K × 24 sequential steps → very slow TTFT
- This is correct behavior but needs chunk-parallel optimization for practical use
- Performance issue, not correctness bug — address in Phase 8

### 2.7 Git Protocol

```
Two repos:
- Code (engine repo): cd <engine_root> && git add/commit
- Docs (workspace repo): cd <workspace_root> && git add/commit

Rules:
- [WIP] commit after each meaningful change
- Commit after each bug fix attempt (even if it doesn't work)
- Commit before trying different approach
- Only source and test files to engine repo — never binaries or build outputs
- Don't push code until Phase 5 E2E passes
- See PLAN.md "Git Commit Checkpoints" for full timeline with exact commit messages
```
