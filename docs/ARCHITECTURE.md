# `cubecl-torch` Architecture

> **Purpose:** Living design document for `cubecl-torch`, specifying the end-to-end
> data flow from `torch.compile(model, backend="cubecl")` to CubeCL SPIR-V/WGPU/CPU/CUDA/HIP/Metal
> kernels, the device-resident memory and persistent weight-caching model, SOLID module boundaries,
> fused operator passes, adaptive CMMA Tensor Core dispatch, and ATen operator coverage.
>
> **Kernel Roadmap (`cubek`):** Current `matmul.rs`, `attention.rs`, and `reduce.rs` kernels are
> self-contained on top of [`tracel-ai/cubecl`](https://github.com/tracel-ai/cubecl). Long-term,
> these operators can optionally delegate to [`tracel-ai/cubek`](https://github.com/tracel-ai/cubek)
> for autotuned GEMM, FlashAttention, and reductions.

---

## 1. End-to-End Data Flow

```mermaid
flowchart LR
    A["PyTorch Model / Function\ntorch.compile(fn, backend='cubecl')"] --> B["TorchDynamo + AOTAutograd\n+ Core ATen Decompositions\n(python/torch_cubecl/compiler.py)"]
    B --> C["FX ATen Graph\n(Forward & Backward)"]
    C --> D["Peephole Fusion & SSA Lowering\n(mm_nt, rms_norm, sdpa_causal)\nqueries _cubecl_torch.supported_ops()"]
    D --> E["PyO3 FFI Boundary\n(src/lib.rs: CubeEngine / DeviceTensor / CompiledPlan)"]
    E --> F["GraphPlan Validation & Liveness\n(src/executor.rs)"]
    F --> G["DefaultGraphExecutor\n(device-resident slot table + eager free)"]
    G --> H["OpRegistry -> OpKernel\n(src/ops/mod.rs)"]
    H --> I["Generic #[cube] & CMMA Kernels\n(elementwise, matmul, shape, reduce, creation, indexing)"]
    I --> J["ComputeRuntime -> CubeCL Client\n(src/runtime.rs)"]
    J --> K["Vulkan/SPIR-V (wgpu), WGSL (wgpu), CPU, CUDA, HIP, Metal"]
```

### Boundary Crossing & Persistent Caching Rules
1. **Persistent GPU Weight Caching (`DeviceTensor` + `CompiledPlan.run_cached`):** Static tensors with `>= 256` elements (model weights, embeddings, rotary `cos`/`sin` buffers) are uploaded once via `CubeEngine.upload_tensor` and cached in Python keyed by `(data_ptr, shape, dtype)` + `weakref` + `tensor._version`. In-place mutations (such as `optimizer.step()`) bump `_version` and automatically invalidate the entry.
2. **Inside Rust (`DefaultGraphExecutor::execute`):** Every intermediate tensor remains on the compute device as a `CubeTensor` wrapping a CubeCL `Handle`. No intermediate buffer ever round-trips through host RAM.
3. **GIL Release:** `CompiledPlan.run` / `run_cached` and `CubeEngine.upload_tensor` release the Python GIL (`py.allow_threads`) before device transfers or kernel launches.
4. **Rust -> Python:** Only the slots listed in `GraphPlan::outputs` are downloaded via `CubeTensor::to_host_bytes` and reconstructed as contiguous PyTorch tensors.

---

## 2. Memory Model, DTypes & Liveness

- **`CubeTensor` (`src/tensor.rs`):** Owns a reference-counted `cubecl::server::Handle`, logical `shape`, element `strides`, `DType`, and cached `numel`.
- **Portable 32-Bit Device Storage:** `F32`, `F16`, `BF16`, `I32`, `I64`, and `Bool` are all supported at the PyTorch boundary and stored as 4-byte aligned 32-bit words on device (`f32` for floats, `i32` for integers, `u32` for `bool`), ensuring portable execution across Vulkan/SPIR-V and WebGPU without requiring optional 16-bit or 64-bit shader storage extensions. `I64` inputs must fit in `i32`; larger values and overflowing integer sums raise errors.
- **Single-Assignment Slot Table (`src/executor.rs`):** Every FX placeholder and operator output receives a unique SSA slot `0..num_slots`.
- **Eager Intermediate Reclamation:** `GraphPlan::new` precomputes each slot's `last_use` node index (pinning graph outputs to `None`). Immediately after node `i` finishes, dead input slots are dropped (`slots[slot] = None`), returning memory handles to the CubeCL allocator while keeping cached `DeviceTensor` handles alive.
- **Zero-Element Safety:** `CubeClientRuntime::alloc_empty` clamps 0-byte allocations to 4 bytes for Vulkan/WGPU compliance while `CubeTensor` tracks exact `numel == 0` and short-circuits launches and readbacks.

---

## 3. SOLID Module Boundaries

| Module | Single Responsibility | Dependency Boundary |
| --- | --- | --- |
| `src/error.rs` | Unified `CubeTorchError` & `Result<T>` | Zero `PyO3`, zero `wgpu` |
| `src/runtime.rs` | `BackendKind`, `ComputeRuntime` trait, `CubeClientRuntime` | Wraps `cubecl::Device` & `Client` only |
| `src/tensor.rs` | `DType`, `TensorStorage` trait, `CubeTensor`, broadcasting & view math | Depends on `ComputeRuntime` trait only |
| `src/ops/mod.rs` | `OpAttrs`, `OpKernel` trait, `OpRegistry` (OCP single source of truth) | Depends on `ComputeRuntime` & `CubeTensor` |
| `src/ops/elementwise.rs` | Binary/unary math, scalar ops, clamp, comparisons, `where`, casts, 4-D fast-path broadcast | Zero `PyO3`, zero concrete backend checks |
| `src/ops/matmul.rs` | `mm`, fused `mm_nt`, `addmm`, `bmm`, `t`, adaptive `cmma` Tensor Cores | Queries `client.features().matmul.cmma` portably |
| `src/ops/attention.rs` | Single-pass online FlashAttention (`sdpa_causal`) | Isolated from general GEMM kernels (SRP) |
| `src/ops/shape.rs` | Zero-copy `view`/`unsqueeze`/`squeeze`, `permute`, `expand`, `slice`, `slice_scatter`, `cat`, `constant_pad_nd`, `flip` | Generic 32-bit word movement kernels |
| `src/ops/creation.rs` | `full`, `full_like`, `scalar_tensor`, `arange.start_step` | Zero `PyO3` |
| `src/ops/reduce.rs` | `sum`, `mean`, `amax`, `any`, `cumsum`, fused shared-memory `rms_norm` | Zero `PyO3` |
| `src/ops/indexing.rs` | `embedding`, `gather`, `scatter.value`, `index_select`, `index.Tensor`, race-free `index_put` | Zero `PyO3`, zero float atomics required |
| `src/executor.rs` | `GraphPlan`, `GraphExecutor` trait, `DefaultGraphExecutor` + optional `CUBECL_TORCH_PROFILE=1` | Depends on `ComputeRuntime` & `OpRegistry` |
| `src/lib.rs` | Crate root, `#![deny(missing_docs)]`, `PyO3` FFI (`CubeEngine`, `DeviceTensor`, `CompiledPlan`) | Sole owner of `PyO3` types & `PyErr` mapping |
| `python/torch_cubecl/compiler.py` | AOTAutograd decompositions, peephole fusion (`mm_nt`, `rms_norm`, `sdpa_causal`), `DeviceTensor` cache | Queries Rust `supported_ops()` dynamically |
| `python/torch_cubecl/__init__.py` | Public API & `@torch._dynamo.register_backend("cubecl")` | Thin façade over `compiler.py` & `_cubecl_torch` |

---

## 4. Operator Coverage & Fusions (70+ Native ATen Ops)

All supported ATen operators are registered in `OpRegistry::with_default_ops()` (`src/ops/mod.rs`) and queried dynamically via `_cubecl_torch.supported_ops()`:

| Family | Supported ATen Operators | Notes |
| --- | --- | --- |
| **Linear Algebra & Attention** | `mm`, `mm_nt` (fused `x @ w.T`), `addmm`, `bmm`, `t`, `sdpa_causal` | `16×16` tiled shared-memory + adaptive 4-plane `32×32×16` `f16×f16→f32` CMMA Tensor Cores (`M, N, K >= 128`); online FlashAttention (`head_dim <= 128`) |
| **Elementwise & Math** | `add`/`sub`/`mul`/`div` (`.Tensor` & `.Scalar`), `pow.Tensor_Scalar`, `fmod.Scalar`, `bitwise_and` (`.Tensor` & `.Scalar`), `relu`, `threshold_backward`, `neg`, `exp`, `log`, `sqrt`, `rsqrt`, `sigmoid`, `tanh`, `abs`, `sign`, `clamp` | Zero-alloc 4-D scalar-arg broadcast fast path + arbitrary N-D fallback |
| **Comparisons, Logic & Casts** | `eq`/`ne`/`lt`/`le`/`gt`/`ge` (`.Scalar` & `.Tensor`), `logical_not`, `bitwise_not`, `logical_and`, `where.self`, `_to_copy` | Full `F32`, `F16`, `BF16`, `I32`, `I64`, `Bool` support |
| **Shape, Slicing & Layout** | `view`, `unsqueeze`, `squeeze.dims`, `permute`, `expand`, `slice.Tensor`, `slice_scatter`, `cat`, `constant_pad_nd`, `flip` | Zero-copy metadata views for `view`/`unsqueeze`/`squeeze`; `select`/`select_scatter`/`split_with_sizes` lowered in `compiler.py` |
| **Reductions & Norm** | `sum.dim_IntList`, `mean.dim`, `amax`, `any.dim`, `cumsum`, `rms_norm` | 5-op `F.rms_norm` peephole-fused into single shared-memory kernel |
| **Creation & Indexing** | `full`, `full_like`, `scalar_tensor`, `arange.start_step`, `embedding`, `gather`, `scatter.value`, `index_select`, `index.Tensor`, `index_put` | Deterministic row accumulation for `embedding_dense_backward`; two-index accumulation is rejected |

Pure view/metadata passthrough ops (`aten.detach.default`, `aten.alias.default`, `aten.clone.default`, `aten.lift_fresh_copy.default`) are zero-cost slot aliases in `python/torch_cubecl/compiler.py`.

---

## 5. Profiling & Diagnostics

- Set `CUBECL_TORCH_PROFILE=1` to print per-operator GPU-synchronized timings from `DefaultGraphExecutor::execute`.
- Set `CUBECL_TORCH_CMMA_FORCE=1` to force CMMA Tensor Core dispatch for non-BF16 matrix sizes/dtypes on CMMA-capable hardware.
