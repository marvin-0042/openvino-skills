# PLAN.md — Phased Execution Plan
# Unified Edition: V2 Framework + V1 Bootstrap
#
# Phases are LOGICAL stages, not session boundaries.
# Run phases in the same session until context gets full.
# The .md files are insurance for context compaction, not session separators.
# When context compacts, re-read CLAUDE.md → memory.md → current phase doc.

---

## Variables (fill in per-model via prompt, NOT in this file)

```yaml
workspace_root: "/c/yueshen/openvino-poc-minicpm-sala"   # Parent dir (CLAUDE.md, memory.md live here)
engine_root: "<workspace_root>/openvino-new-arch"         # Inference engine C++ source
hf_transformers: "<workspace_root>/transformers"           # HuggingFace transformers (read-only reference)
model_name: "<n>"                                          # Short name (e.g., minicpm_sala)
model_dir: "<path to HuggingFace model directory>"         # Weights + config.json + modeling_*.py
reference_materials: "<optional: paper PDF, blog URL, or 'none'>"
```

---

## Git Commit Checkpoints

Two repos, two concerns. Commit at every checkpoint marked below.

### Code commits (in engine repo)
```bash
cd <engine_root>
git add <changed source/test files only>
git commit -m "[WIP] <model_name>: <description>"
# Never commit build outputs, binaries, or data files
# Don't push until Phase 5 E2E passes
```

### Doc commits (in workspace repo)
```bash
cd <workspace_root>
git add docs/<model_name>/*.md memory.md CLAUDE.md
git commit -m "[WIP] <model_name>: <description>"
```

### Commit timeline across all phases:

| Phase | When | Repo | Commit Message Pattern |
|-------|------|------|----------------------|
| 0 | memory.md + CLAUDE.md created/updated | Doc | `Phase 0: framework analysis` |
| 1 | analysis.md created | Doc | `<model>: Phase 1 analysis` |
| 2 | design.md created | Doc | `<model>: Phase 2 design` |
| 3 | header compiles | Code | `<model>: header with config and declarations` |
| 3 | each layer class compiles | Code | `<model>: <LayerName> implementation` |
| 3 | dispatch integration | Code | `<model>: registration and dispatch` |
| 3 | full build zero errors | Code | `<model>: compiles clean, untested` |
| 3 | each bug fix | Code | `<model>: fix <description>` |
| 3 | before trying different approach | Code | `<model>: checkpoint before alt approach` |
| 3 | pitfalls discovered | Doc | `<model>: Phase 3 pitfalls` |
| 4 | test files created | Code | `<model>: ULT test scaffolding` |
| 4 | each test layer passes | Code | `<model>: ULT Layer N passes` |
| 4 | each bug fix | Code | `<model>: fix <description>` |
| 4 | test_plan.md written | Doc | `<model>: Phase 4 test results` |
| 5 | FP32 E2E passes | Code | `<model>: E2E FP32 works` |
| 5 | INT4 E2E passes | Code | `<model>: E2E INT4 works` |
| 5 | all E2E passes | Code | `<model>: Phase 5 complete — functional` |
| 5 | **PUSH POINT** | Code | `git push origin <branch>` |
| 5 | E2E results documented | Doc | `<model>: Phase 5 E2E results` |
| 6+ | each optimization attempt | Code | `<model>: optimize <description>` |
| 6+ | revert failed optimization | Code | `<model>: revert <description>` |
| 6+ | perf results | Doc | `<model>: perf results` |

---

## Session Preamble (paste at start of EVERY session or after context compaction)

```
CONTEXT: Working on openvino-new-arch.
Task: adding <model_name> / or: <describe engine feature task>

Read in order:
1. cat <workspace_root>/.claude/skills/SKILL.md
2. cat <workspace_root>/memory.md
3. ls <workspace_root>/docs/<model_name>/
4. cat <workspace_root>/docs/<model_name>/<most_recent_phase_doc>.md

WORKSPACE ROOT: <workspace_root>
ENGINE ROOT: <engine_root>
MODEL WEIGHTS: <model_dir>

RULES:
1. Confirm file exists before editing. Wrong path → ASK me.
2. After context compaction → re-read memory.md first. Do NOT recreate existing files.
3. Diff-style edits only. Never rewrite entire files.
4. [WIP] commit after each meaningful change. Don't push until Phase 5 E2E passes.
5. Only commit source/test files to engine repo. Never binaries or build outputs.
6. Save analysis/design/plans to docs/<model_name>/*.md and link from memory.md.
7. When unsure → ASK.

GIT (two repos):
- Code: cd <engine_root> && git add/commit (source + test files only)
- Docs: cd <workspace_root> && git add/commit (*.md files)
- See "Git Commit Checkpoints" section in PLAN.md for full timeline
```

---

## Phase 0 (one-time): First Contact with Codebase

**Skip this if memory.md already exists and framework hasn't changed.**
**If repo was updated, see "Repo Update Protocol" section below.**

```
TASK: First-contact analysis of the openvino-new-arch codebase.

Read SKILL.md Level 1 §1.2 (the five flows).

Trace all 5 flows through <engine_root>/:
1. Configuration: find config parser, architecture detection, config struct
2. Weight loading: find loader, weight access API, zero-copy mechanism, quantization point
3. Graph construction: find model implementations directory, tensor type, op inventory
4. Registration: find builder registry, registration pattern, check for multiple registries
5. Execution: find sample app (greedy_causal_lm or equivalent), generate loop, env vars

Then read two reference model implementations end-to-end:
- Pick the simplest standard transformer model in the repo (e.g., qwen3)
- Pick the most complex model — hybrid attention, MoE, or recurrent (e.g., qwen3_5_text)
Note: consistent patterns = framework conventions; differing = model-specific

Inventory all available ops and layers (list every function/class with signature).

OUTPUT:
- Create/update <workspace_root>/memory.md
- Create/update <workspace_root>/CLAUDE.md

GIT COMMITS:
  cd <workspace_root>
  git add memory.md CLAUDE.md
  git commit -m "[WIP] Phase 0: framework analysis"
```

---

## Phase 1: Model Analysis

```
TASK: Analyze <model_name> for implementation.

Read: SKILL.md L1 §1.3 (model decomposition) + memory.md (framework components)

1. CONFIG ANALYSIS
   Read <model_dir>/config.json
   Document every field with type, value, and purpose.
   Identify architecture string, computed fields, layer-type arrays.

2. WEIGHT ANALYSIS
   Read <model_dir>/model.safetensors.index.json
   List every unique weight name pattern (replace layer numbers with N).
   Group by component. Note shapes.
   For hybrid models: which layers have which weight patterns.

3. ARCHITECTURE DECOMPOSITION
   Read the model's Python modeling file (usually at <model_dir>/modeling_*.py)
   Classify: attention type, position encoding, normalization, MLP, special features.
   Use the tables in SKILL.md L1 §1.3 as classification guide.
   Trace the forward() path for each class.

   ALSO: Trace imports into <hf_transformers>/src/transformers/:
   - What does the model inherit from PreTrainedModel?
   - How does the model use Cache / DynamicCache for KV state?
   - How is the causal attention mask constructed?
   - What activation function is used (ACT2FN lookup)?
   Only read the specific files the model imports from. Do NOT read all of transformers.

4. REFERENCE MATERIALS (if paper or blog available)
   Read the paper/blog for <model_name>.
   Extract:
   - Key equations (attention formula, state update, scaling)
   - Design rationale (WHY this architecture — what problem each innovation solves)
   - Innovation claims (what's new vs standard transformer)
   Save as "Reference Materials" section with direct equation quotes.

5. COMPONENT MAPPING
   For each model component, check memory.md available components:
   - Reusable as-is → note exact function/class name
   - Needs modification → describe what changes
   - Completely new → describe algorithm and pseudocode

OUTPUT:
  Create <workspace_root>/docs/<model_name>/analysis.md
  Update memory.md: add to Model Index with "Phase 1 complete"

GIT COMMITS:
  cd <workspace_root>
  git add docs/<model_name>/analysis.md memory.md
  git commit -m "[WIP] <model_name>: Phase 1 analysis"
```

---

## Phase 2: Design

```
TASK: Design implementation for <model_name>.

Read: docs/<model_name>/analysis.md + memory.md

PRODUCE:

## Interface Contract

Config struct:
- Every field, C++ type, default value
- Which fields from JSON vs computed

Class hierarchy with signatures:
- Constructor: what params, what weights loaded
- Forward: input tensor shapes → output tensor shapes

Weight mapping table:
| Pattern | Shape | Class | Used As |

State management plan:
| Variable | Shape | Created When | Read When | Updated When | Sink |

Invariants: what must always be true.

## Dependency Graph

Build order (which class/file first):
  Config → Attention → MLP → DecoderLayer → Model → Builder → CMake

Test order:
  Shape verification → Semantic verification → Onion-peeling → E2E

Component dependencies:
  Each class → which framework ops/layers it uses (from memory.md)

## Critical Path Pseudocode

For each class, write pseudocode using ACTUAL framework API from memory.md:
- Weight registration calls with exact weight name patterns from analysis.md
- Op calls with actual function signatures from memory.md
- State variable creation and sink registration
- Residual connections, scaling, gating
- Hybrid dispatch logic if applicable

This pseudocode is the SPEC. Phase 3 implements it directly.

OUTPUT:
  Create <workspace_root>/docs/<model_name>/design.md
  Update memory.md status.

GIT COMMITS:
  cd <workspace_root>
  git add docs/<model_name>/design.md memory.md
  git commit -m "[WIP] <model_name>: Phase 2 design"
```

---

## Phase 3: Implementation

```
TASK: Implement <model_name> following design.md spec.

Read: docs/<model_name>/design.md (this is your spec) + memory.md (patterns, pitfalls)

Follow dependency graph from design.md:

1. Header file: config struct + class declarations
   GIT: cd <engine_root> && git add <new .hpp> && git commit -m "[WIP] <model_name>: header with config and declarations"

2. Config parsing: framework recognizes new architecture string
   (find how existing models are recognized per memory.md Flow 1)
   GIT: cd <engine_root> && git add <changed files> && git commit -m "[WIP] <model_name>: config parsing"

3. Each layer class bottom-up (translate pseudocode from design.md):
   - Attention (each type if hybrid)
     GIT: git commit -m "[WIP] <model_name>: <AttentionType> attention"
   - MLP
     GIT: git commit -m "[WIP] <model_name>: MLP"
   - DecoderLayer (with dispatch + residual)
     GIT: git commit -m "[WIP] <model_name>: decoder layer"
   - Full model (embed + layers + norm + head)
     GIT: git commit -m "[WIP] <model_name>: full model assembly"

4. Builder registration (match EXACT pattern from memory.md Flow 4)
   + Weight loader / dispatch integration (if memory.md notes separate dispatch in Flow 2)
   GIT: git commit -m "[WIP] <model_name>: registration and dispatch"

5. Build system integration (CMake re-run if GLOB_RECURSE — see pitfall P15)
   GIT: git commit -m "[WIP] <model_name>: build system" (if CMake changes needed)

6. Build verification: run build command from CLAUDE.md
   Fix all errors.
   GIT: git commit -m "[WIP] <model_name>: fix <description>" AFTER EACH FIX
   GIT: git commit -m "[WIP] <model_name>: checkpoint before alt approach" BEFORE TRYING DIFFERENT APPROACH

7. After full build passes with zero errors:
   GIT: cd <engine_root> && git add -A ':!*.exe' ':!*.obj' ':!*.dll' ':!*.lib' ':!*.pdb' ':!build/'
        git commit -m "[WIP] <model_name>: compiles clean, untested"

8. Update memory.md with any new pitfalls discovered:
   GIT: cd <workspace_root> && git add memory.md docs/<model_name>/design.md
        git commit -m "[WIP] <model_name>: Phase 3 pitfalls and design updates"

RULES:
- design.md is the spec. Code must match spec.
- If spec has an error, update design.md FIRST, then fix code.
- Confirm every file exists before editing.
- Commit after EACH meaningful change — not just at the end.
- Don't push until Phase 5 E2E passes.
```

---

## Phase 4: ULT (Unit-Level Testing)

```
TASK: Verify <model_name> correctness using layered testing strategy.
(See SKILL.md L1 §1.7 — no Python reference needed, no transformers install needed)

## Layer 1 — Graph Structure Verification

Build the full model compute graph.
Compile to CPU (deterministic).
Run with dummy input (random token IDs, batch=1, seq=4).
CHECK:
- Output shape is [1, 4, vocab_size]
- All values finite (no NaN, no Inf)
- Values not all zero or all same value
- No missing weight warnings during build

GIT: cd <engine_root> && git commit -m "[WIP] <model_name>: ULT Layer 1 — graph structure OK"

## Layer 2 — Semantic Verification

Run full model with FP32 (NO quantization) on known prompts:
- "The capital of France is" → top-5 tokens should include "Paris"
- "2 + 2 =" → top-5 should include "4"
- "Hello, my name is" → should produce a word, not garbage

THEN run with INT4 asymmetric quantization:
- Same prompts → output should still be coherent (maybe different words)
- If INT4 output is garbage but FP32 is fine → quantization integration bug

GIT: cd <engine_root> && git commit -m "[WIP] <model_name>: ULT Layer 2 — semantic OK"

## Layer 3 — Onion-Peeling Shape/Connectivity

For each layer (embedding → norm → attention → MLP → decoder → model):
- Build JUST that subgraph
- Run with appropriate input shape
- Verify: output shape matches design.md
- Verify: weights loaded (check for missing weight errors)
- Verify: no NaN/Inf (if NaN here but previous layer was fine → bug is HERE)

GIT: git commit -m "[WIP] <model_name>: fix <layer> <description>" AFTER EACH FIX
GIT: git commit -m "[WIP] <model_name>: ULT Layer 3 — onion-peel OK" WHEN PASSES

## Layer 4 — Cross-Precision Comparison

Run same prompt with FP32 and INT4.
Compare top-1 token at each position for first 10 tokens.
They should mostly agree. Large divergence early → quantization issue.

GIT: cd <engine_root> && git commit -m "[WIP] <model_name>: ULT Layer 4 — cross-precision OK"

## Output
Create <workspace_root>/docs/<model_name>/test_plan.md with test strategy and results.
Update memory.md with any pitfalls discovered.

GIT COMMITS (doc repo):
  cd <workspace_root>
  git add docs/<model_name>/test_plan.md memory.md
  git commit -m "[WIP] <model_name>: Phase 4 test plan and results"
```

---

## Phase 5: E2E Test

```
TASK: Run <model_name> end-to-end through the inference pipeline.

Read: memory.md (Flow 5 execution, env vars, CLI)

Setup environment (from CLAUDE.md).

TEST SEQUENCE (fix each before proceeding):

a. FP32, no quantization, short prompt:
   → Expected: coherent text, no crashes
   GIT: cd <engine_root> && git commit -m "[WIP] <model_name>: E2E FP32 works"

b. INT4 asymmetric quantization:
   → Expected: coherent, quality comparable to FP32
   GIT: git commit -m "[WIP] <model_name>: E2E INT4_ASYM works"

c. INT4 symmetric quantization:
   → Expected: coherent
   GIT: git commit -m "[WIP] <model_name>: E2E INT4_SYM works"

d. Verify zero-copy / mmap mode works
   GIT: git commit -m "[WIP] <model_name>: E2E zero-copy works"

e. Verify GPU execution works
   GIT: git commit -m "[WIP] <model_name>: E2E GPU works"

After ALL tests pass:
   GIT: cd <engine_root>
        git commit -m "[WIP] <model_name>: Phase 5 complete — functional and tested"
        git push origin <branch>    ← THIS IS THE PUSH POINT

DEBUG (if failures):
- "Unsupported architecture" → registration issue (memory.md Flow 4)
- Crash during inference → verbose logging, check which op fails
- Garbage output → run Phase 4 Layer 3 onion-peeling to find divergence
- See SKILL.md L2 §2.6 for comprehensive patterns
- GIT: git commit -m "[WIP] <model_name>: fix <description>" AFTER EACH FIX

Create: tests/e2e/<model_name>_e2e_test.sh
GIT: git commit -m "[WIP] <model_name>: E2E test script"

GIT COMMITS (doc repo):
  cd <workspace_root>
  git add docs/<model_name>/test_plan.md memory.md
  git commit -m "[WIP] <model_name>: Phase 5 E2E results"
  git push origin claude-code-skills
```

---

## Future Phases

### Phase 6 (Future): Performance E2E Benchmarking

```
Benchmark across context lengths with best quantization, zero-copy, GPU.

Configs:
| Input tokens | Output tokens |
|-------------|---------------|
| ~1K         | 100           |
| ~4K         | 100           |
| ~8K         | 100           |
| ~256        | 1K            |
| ~256        | 4K            |

Capture: TTFT, TPOT, throughput, load time
Document in docs/<model_name>/perf.md

GIT: cd <engine_root> && git commit after each benchmark script change
GIT: cd <workspace_root> && git add docs/<model_name>/perf.md && git commit -m "[WIP] <model_name>: perf benchmarks"
```

### Phase 7 (Future): Performance ULT & Fusion Exploration

```
Identify adjacent ops that could be fused.
Measure overhead of separate execution.
Document fusion opportunities in docs/<model_name>/perf.md

GIT: commit each measurement and finding
```

### Phase 8 (Future): Performance Profiling & Optimization

```
Per-kernel GPU profiling → hotspot analysis → implement fusions → benchmark.

GIT: commit each optimization attempt
GIT: commit BEFORE reverting a failed optimization
GIT: git commit -m "[WIP] <model_name>: revert <description>" after reverting
```

### Phase 9 (Future): Accuracy Validation

```
Perplexity on standard datasets. Compare FP32/FP16/INT8/INT4.
Document in docs/<model_name>/accuracy.md

GIT: cd <workspace_root> && git add docs/<model_name>/accuracy.md && git commit
```

---

## Repo Update Protocol

When the repo has been updated since your last session:

```
TASK: Incremental re-analysis after repo update.

1. Check what changed:
   cd <engine_root>
   git log --oneline -20
   git diff --stat HEAD~N

2. Classify the change:
   - Only new files in models/ → CASE A: new model, framework unchanged
   - Changes in layers/, ops/, loaders/, builder context, config → CASE B: framework change
   - Both → CASE B first, then CASE A

3. CASE A (new model, framework unchanged):
   - memory.md framework sections still valid
   - Start Phase 1 for the new model

4. CASE B (framework change):
   - Identify which of the 5 flows are affected
   - Re-trace ONLY affected flows
   - Update corresponding sections in memory.md
   - Mark updated sections with date and what changed

GIT: cd <workspace_root> && git add memory.md && git commit -m "[WIP] repo update: re-analyzed flows N,N"
```

---

## Adding Engine Features (not a new model)

```
Phase 0: Analyze the FEATURE
  - What mathematical operation / algorithm?
  - Where does it plug into the 5 flows?
  - Read paper/blog if available → extract equations and rationale

Phase 1: Design the FEATURE
  - Interface contract: what changes in existing API? New surfaces?
  - Backward compat: existing models MUST still work
  - Performance contract: expected improvement

Phase 2: Implement
  - Implement feature + wire into framework
  - Ensure existing tests still pass (regression!)

Phase 3: Test
  - Correctness: compare with reference within tolerance
  - Regression: all existing model tests pass

Save docs under docs/features/<feature_name>/ with same structure.

GIT: Same two-repo pattern — code commits to engine repo, docs to workspace repo.
     Commit after each implementation step, each test pass, each bug fix.
```

---

## Context Compaction Recovery

```
I'm resuming work. Context was compacted.
Last known state: <describe briefly or "unknown">

Read in order:
1. cat <workspace_root>/.claude/skills/SKILL.md
2. cat <workspace_root>/memory.md
3. ls <workspace_root>/docs/<model_name>/
4. cat the most recent phase doc

CRITICAL: Everything exists on disk. Do NOT recreate.
Verify with ls/cat before any edit.
If a path doesn't work → ASK me.
```
