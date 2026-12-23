"""Standalone bfloat16 causal Transformer autoregressive inference demo on `backend="cubecl"`.

Demonstrates `bfloat16` execution, `fullgraph=True`, persistent GPU `DeviceTensor` weight
caching, 32-token causal bucketing, and steady-state tokens/sec throughput with zero
external checkpoints or downloads.

Usage:
    .venv/bin/python crates/cubecl-torch/examples/transformer_inference.py
    .venv/bin/python crates/cubecl-torch/examples/transformer_inference.py --layers 6 --dim 384 --tokens 64
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import cubecl_torch


class CausalTransformerLM(nn.Module):
    """Compact causal Transformer language model (RMSNorm + Causal SDPA + ReLU^2 MLP)."""

    def __init__(self, vocab_size: int = 256, n_layer: int = 4, d_model: int = 256, n_head: int = 4) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.wte = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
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
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        x = F.rms_norm(self.wte(idx), (self.wte.embedding_dim,))
        c = x.size(-1)
        for blk in self.blocks:
            h = F.rms_norm(x, (c,))
            q = blk["q"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            k = blk["k"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            v = blk["v"](h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            y = y.transpose(1, 2).contiguous().view(b, t, c)
            x = x + blk["proj"](y)
            m = F.relu(blk["fc"](F.rms_norm(x, (c,)))).square()
            x = x + blk["out"](m)
        return self.lm_head(F.rms_norm(x, (c,)))


@torch.no_grad()
def generate_tokens(compiled_model: nn.Module, prompt_ids: list[int], max_tokens: int) -> list[int]:
    idx = torch.tensor([prompt_ids], dtype=torch.long)
    for _ in range(max_tokens):
        t = idx.size(1)
        bucket = ((t + 31) // 32) * 32
        idx_in = F.pad(idx, (0, bucket - t)) if bucket > t else idx
        logits = compiled_model(idx_in)[:, t - 1, :].float()
        next_id = logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)
    return idx[0, len(prompt_ids) :].tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone bfloat16 Transformer inference on CubeCL")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(42)
    model = CausalTransformerLM(vocab_size=256, n_layer=args.layers, d_model=args.dim, n_head=args.heads)
    model.bfloat16().eval()
    n_params = sum(p.numel() for p in model.parameters())
    torch._dynamo.config.recompile_limit = 128
    compiled = torch.compile(model, backend="cubecl", dynamic=False, fullgraph=True)

    print(
        f"CubeCL backend: {cubecl_torch.active_backend_name('auto')} | "
        f"CausalTransformerLM ({n_params:,} params, bfloat16)"
    )

    prompt = list(b"fn main() {")
    # Warmup compile + upload weights once to GPU
    _ = generate_tokens(compiled, prompt, args.tokens)

    t0 = time.perf_counter()
    out_ids = generate_tokens(compiled, prompt, args.tokens)
    dt = time.perf_counter() - t0
    print(f"Generated {len(out_ids)} tokens in {dt:.3f}s ({len(out_ids) / dt:.1f} tok/s, {dt * 1000 / len(out_ids):.2f} ms/tok)")


if __name__ == "__main__":
    main()
