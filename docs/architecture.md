# Mimir Frontend Architecture

`mimir-frontend` translates PyTorch FX graphs into MimIR IR and executes them natively as a `torch.compile` backend (`backend="mimir"`).

## 1. End-to-End Compilation Pipeline

A compiled PyTorch model flows through four stages:

1. **Input Validation & Explicit Decomposition (`decomposition.py`, `backend/`)**:
   - Validates tensor arguments (`float32` and `int64` tensors, including rank-0 scalars) and extracts `SymInt` symbolic extents from Dynamo placeholder metadata (`example_value` / `val`).
   - Applies `DecompositionPolicy` via `make_fx` only when a graph contains explicitly listed fallback targets (e.g., `hardswish`, `hardsigmoid`, `_scaled_dot_product_flash_attention_for_cpu`, `_safe_softmax`), while preserving high-level semantic ops such as `native_layer_norm`. Operator semantics are never reimplemented in the decomposition layer.
2. **FX Graph Translation (`frontend/`, `ir/`)**:
   - `FXGraphTranslator` walks the FX graph through a declarative target registry (`torch.*`, `operator.*`, `aten.*`, `prims.*`, and tensor method targets).
   - Converter adapters normalize PyTorch-specific arguments (default parameters, negative axes, scalar vs. tensor overloads, `alpha`, `keepdim`, and multi-output tuple unpacking) before delegating to `OperatorLibrary`.
3. **MimIR Term Construction (`ops/`)**:
   - `OperatorLibrary` constructs typed MimIR terms using annexes from the `torch`, `tensor`, `math`, `affine`, `option`, `core`, and `runtime` plugins.
   - Public `torch.*` axioms carry PyTorch operator semantics and runtime precondition checks (`runtime.require`), which MimIR's `torch.lower_torch` phase expands into tensor/affine primitives.
4. **Optimization, Native Codegen & Caching (`backend/`, `ir/pipeline.py`)**:
   - `world.optimize()` runs the execution pipeline (`torch.lower_torch`, `option.lower_option`, `tensor.lower_tensor`, `tensor.lower_to_mem`, `mem.seo`, `cps.conv`, `affine.lower_for`, `runtime.ll_emit`).
   - `mim.JIT` compiles emitted LLVM IR via `clang` into a platform shared library loaded with `ctypes`.
   - Artifacts are cached atomically under `~/.cache/mimir-frontend/jit` (or `Library/Caches` on macOS), keyed by the canonicalized FX graph, input shapes/dtypes, and a recursive stat fingerprint of `mimir_frontend`, `libmim`, loaded plugins, and `clang`.

## 2. Package Layout

- `mimir_frontend/ir/`: MimIR primitive types (`types.py`), logical shape algebra and symbolic dimension bindings (`shapes.py`), scalar/Nat expressions (`expr.py`), and compilation phase pipelines (`pipeline.py`).
- `mimir_frontend/ops/`: `OperatorLibrary` split by operator domain (`base.py`, `pointwise.py`, `reduction.py`, `linalg.py`, `creation.py`, `nn_conv_pool.py`, `nn_norm_loss.py`, `view_index.py`).
- `mimir_frontend/frontend/`: Declarative FX target registry (`registry.py`), argument converters (`converters/`), and `FXGraphTranslator` (`translator.py`).
- `mimir_frontend/backend/`: `mimir_backend` compiler orchestration (`compiler.py`), JIT cache and installation fingerprinting (`cache.py`), native ctypes ABI marshaling (`runtime.py`), and timing/manifest/profiling diagnostics (`diagnostics.py`).
- `mimir_frontend/io/`: Declarative `.mim` model export (`export.py`) and Inductor `fx_graph_readable.py` importer (`inductor.py`).

## 3. Shape & Symbolic Dimension Invariants

### 3.1 Logical Shape vs. Physical Representation
MimIR array normalization can fold singleton extents, whereas PyTorch operators (`transpose`, `squeeze`, `unsqueeze`, `keepdim`, broadcasting) depend on exact logical ranks.
- `tensor.Tensor r s T` is a nominal type carrying a singleton witness `[«(r, s, ⊥:T)», «s; T»]` that preserves logical rank `r`, shape tuple `s`, and element type `T`.
- Every frontend operator obeys a deterministic shape contract (`ShapeRules`):
  - **Pointwise unary**: preserves logical rank and dimension identities.
  - **Pointwise binary / `where`**: computes PyTorch trailing-axis broadcast shape (`d1 == d2` or singleton `1 -> other`), failing fast at translation time on incompatible static extents.
  - **Reductions**: `reduce_shape(in_shape, dims, keepdim)` removes reduced axes or replaces them with literal `1` when `keepdim=True`.
  - **Layout / indexing**: `reshape`, `slice`, `select`, `split`, `cat`, `stack`, and `transpose` preserve unmodified dimension `Def` identities so symbolic equalities (`s0 == s0`) survive across chains of operations.

### 3.2 Dynamic & Symbolic Shapes (`SymInt` -> Dependent `Nat`)
- Plain symbolic extents (`SymInt` placeholders or string symbols in `input_shapes`) become leading `Nat` parameters on the generated MimIR continuation signature:
  `con extern main (s0: Nat, x: Tensor 2 (s0, 64) F32, return: Cn [Tensor ...])`.
- `ShapeEnv` ensures every occurrence of the same symbol maps to the exact same MimIR `Def` parameter in dependent input and output tensor types.
- Priority of shape sources:
  1. `mim.Def` nominal tensor type (`shape_of`) for intermediate IR values.
  2. Placeholder `FakeTensor` metadata (`example_value` / `val`) from Dynamo/AOT.
  3. Explicit `input_shapes` passed to `model_to_mimir` or Inductor readable annotations (fixture fallback only).

## 4. Native Calling Convention & Memory Ownership

- **Arguments**: Leading `uint64_t` values for symbolic `Nat` parameters, followed by flat row-major data pointers (`float*` / `int64_t*`) for every non-empty tensor input (including rank-0 scalar tensors). Zero-extent tensors normalize to `Unit` (`[]`) and occupy no pointer slot in the native ABI.
- **Outputs & Ownership**:
  - Multi-output FX graphs are rewritten by `_pack_outputs` to flatten and concatenate all outputs into a single contiguous buffer, sliced and reshaped back into PyTorch views by the Python wrapper.
  - Single non-scalar outputs insert `clone` so partial evaluation does not trivially alias an input buffer; at runtime, `_LIBC.free` is called on the returned pointer only if its address does not match any input buffer address.
