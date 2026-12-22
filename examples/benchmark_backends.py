"""Benchmark comparing PyTorch Eager CPU vs `torch.compile(..., backend="cubecl")`.

Measures:
  1. `mm_nt` GEMM in `float32` (16x16 tiled) and `bfloat16` (4-plane 32x32 CMMA Tensor Cores)
  2. Fused `RMSNorm` + Causal `FlashAttention` (`F.scaled_dot_product_attention`)
  3. 4-layer Transformer block forward pass in `bfloat16`

Usage:
    .venv/bin/python crates/cubecl-torch/examples/benchmark_backends.py
    .venv/bin/python crates/cubecl-torch/examples/benchmark_backends.py --iters 30
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch_cubecl


def bench(fn, args, warmup: int = 3, iters: int = 15) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*args)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = fn(*args)
        return (time.perf_counter() - t0) / iters


class MiniTransformer(nn.Module):
    """4-layer pre-norm Transformer block stack for benchmarking."""

    def __init__(self, n_layer: int = 4, d_model: int = 512, n_head: int = 8) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "q": nn.Linear(d_model, d_model, bias=False),
                        "k": nn.Linear(d_model, d_model, bias=False),
                        "v": nn.Linear(d_model, d_model, bias=False),
                        "proj": nn.Linear(d_model, d_model, bias=False),
                        "fc": nn.Linear(d_model, 4 * d_model, bias=False),
                        "out": nn.Linear(4 * d_model, d_model, bias=False),
                    }
                )
                for _ in range(n_layer)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        for layer in self.layers:
            h = F.rms_norm(x, (c,))
            q = layer["q"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            k = layer["k"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            v = layer["v"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(b, t, c)
            x = x + layer["proj"](y)
            m = F.relu(layer["fc"](F.rms_norm(x, (c,)))).square()
            x = x + layer["out"](m)
        return x


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch CPU vs CubeCL backend")
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()

    print(
        f"CubeCL backend: {torch_cubecl.active_backend_name('auto')} "
        f"({len(torch_cubecl.supported_ops())} native ATen ops)\n"
    )
    print(f"{'Workload':42s} | {'CPU (ms)':>9s} | {'CubeCL (ms)':>11s} | {'Speedup':>8s}")
    print("-" * 80)

    # 1. 10 chained GEMMs [512, 576] @ [2304, 576]^T in f32 and bf16 (CMMA)
    def gemm_chain(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
        for _ in range(5):
            x = torch.mm(torch.mm(x, w1.t()), w2.t())
        return x

    for dtype, tag in ((torch.float32, "10x GEMM [512,576,2304] f32 (tiled)"), (torch.bfloat16, "10x GEMM [512,576,2304] bf16 (CMMA)")):
        torch._dynamo.reset()
        x = torch.randn(512, 576, dtype=dtype)
        w1 = torch.randn(2304, 576, dtype=dtype) * 0.01
        w2 = torch.randn(576, 2304, dtype=dtype) * 0.01
        cm = torch.compile(gemm_chain, backend="cubecl", dynamic=False, fullgraph=True)
        cpu_ms = bench(gemm_chain, (x, w1, w2), iters=args.iters) * 1000.0
        cube_ms = bench(cm, (x, w1, w2), iters=args.iters) * 1000.0
        print(f"{tag:42s} | {cpu_ms:9.2f} | {cube_ms:11.2f} | {cpu_ms / cube_ms:7.2f}x")

    # 2. Fused RMSNorm + Causal FlashAttention
    torch._dynamo.reset()

    def attn_block(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        qn = F.rms_norm(q, (q.size(-1),))
        kn = F.rms_norm(k, (k.size(-1),))
        return F.scaled_dot_product_attention(qn, kn, v, is_causal=True)

    q = torch.randn(2, 8, 256, 64, dtype=torch.float32)
    k = torch.randn(2, 8, 256, 64, dtype=torch.float32)
    v = torch.randn(2, 8, 256, 64, dtype=torch.float32)
    cm_attn = torch.compile(attn_block, backend="cubecl", dynamic=False, fullgraph=True)
    cpu_ms = bench(attn_block, (q, k, v), iters=args.iters) * 1000.0
    cube_ms = bench(cm_attn, (q, k, v), iters=args.iters) * 1000.0
    print(f"{'RMSNorm + Causal SDPA [2,8,256,64] f32':42s} | {cpu_ms:9.2f} | {cube_ms:11.2f} | {cpu_ms / cube_ms:7.2f}x")

    # 3. 4-layer Transformer in bfloat16
    torch._dynamo.reset()
    model = MiniTransformer(n_layer=4, d_model=512, n_head=8).bfloat16().eval()
    cm_tf = torch.compile(model, backend="cubecl", dynamic=False, fullgraph=True)
    x_tf = torch.randn(1, 128, 512, dtype=torch.bfloat16)
    cpu_ms = bench(model, (x_tf,), iters=args.iters) * 1000.0
    cube_ms = bench(cm_tf, (x_tf,), iters=args.iters) * 1000.0
    print(f"{'4-Layer Transformer [1,128,512] bf16':42s} | {cpu_ms:9.2f} | {cube_ms:11.2f} | {cpu_ms / cube_ms:7.2f}x")


if __name__ == "__main__":
    main()
