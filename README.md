# `cubecl-torch`

A native PyTorch `torch.compile` (TorchDynamo + AOTAutograd) backend powered by [CubeCL](https://github.com/tracel-ai/cubecl) — enabling portable training and inference across Vulkan/SPIR-V, WebGPU, CPU, CUDA, ROCm/HIP, and Metal.

## Features

- **70+ native ATen operators** running fully device-resident (zero host round-trips for intermediates)
- **Full autograd training & inference** via AOTAutograd decompositions
- **Fused kernels & Tensor Cores:** peephole-fused `mm_nt` (`x @ w.T`), shared-memory `rms_norm`, single-pass online FlashAttention (`sdpa_causal`), and adaptive CMMA Tensor Core matmul
- **Persistent GPU weight caching:** static weights/embeddings are uploaded once and automatically invalidated on in-place mutation (`tensor._version`)
- **Multi-backend portability:** selectable via Cargo features (`wgpu-spirv`, `wgpu`, `cpu`, `cuda`, `hip`, `metal`)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full design and operator table.

## Quickstart

Requires Rust (1.95+, edition 2024), Python 3.10+, and [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install maturin pytest numpy torch
uv run --no-sync maturin develop --uv --release
```

### Selecting a Backend Feature

By default `wgpu-spirv` (Vulkan/SPIR-V) is enabled. To build for another CubeCL backend:

```bash
# CPU backend
uv run --no-sync maturin develop --uv --release --no-default-features --features cpu

# CUDA / HIP / Metal
uv run --no-sync maturin develop --uv --release --no-default-features --features cuda
uv run --no-sync maturin develop --uv --release --no-default-features --features hip
uv run --no-sync maturin develop --uv --release --no-default-features --features metal
```

## Usage

```python
import torch
import torch_cubecl  # registers the "cubecl" torch.compile backend

model = torch.nn.Sequential(
    torch.nn.Linear(128, 256),
    torch.nn.ReLU(),
    torch.nn.Linear(256, 64),
)
compiled = torch.compile(model, backend="cubecl")

x = torch.randn(16, 128)
y = compiled(x)
y.sum().backward()
```

## Examples

```bash
# 2-layer GPT training & generation
uv run --no-sync python examples/autoresearch_gpt.py

# MLP classifier training
uv run --no-sync python examples/mlp_classifier.py

# Transformer inference with FlashAttention & RMSNorm
uv run --no-sync python examples/transformer_inference.py

# Backend comparison benchmark
uv run --no-sync python examples/benchmark_backends.py
```

## Testing

```bash
# Default Vulkan/SPIR-V Rust unit tests
cargo test --lib

# CPU Rust unit tests; run separately and allow several minutes
CARGO_PROFILE_DEV_OPT_LEVEL=1 cargo test --no-default-features --features cpu --lib

# Python E2E, autograd gradcheck, edge-case, and 600-step memory-soak tests
uv run --no-sync pytest -v
```

## License

Dual-licensed under MIT or Apache-2.0.
