"""Autoresearch-style GPT training and inference example powered by `torch.compile(..., backend="cubecl")`.

This self-contained example mirrors the autoresearch GPT architecture (ResFormer value
embeddings, RoPE, QK-RMSNorm, causal self-attention, ReLU^2 MLP, FarTransferMemory,
softcapped logits, and cross-entropy loss) and runs both training and autoregressive
inference natively on CubeCL (Vulkan/SPIR-V, WGPU, CPU, CUDA, HIP, or Metal).

Usage:
    # Train and generate on the built-in Rust code sample:
    python crates/cubecl-torch/examples/autoresearch_gpt.py --steps 40 --prompt "fn main"

    # Train on a custom text file and save/load a checkpoint:
    python crates/cubecl-torch/examples/autoresearch_gpt.py --data-file path/to/corpus.txt --steps 100 --save-checkpoint /tmp/gpt.pt
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

import cubecl_torch

# Built-in self-contained Rust code corpus so the example runs out of the box with zero external files.
DEFAULT_CORPUS = """\
fn main() {
    let mut total: i64 = 0;
    for i in 0..16 {
        total += i * i;
    }
    println!("sum of squares = {}", total);
}

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    fn zeros(shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self { shape, data: vec![0.0; numel] }
    }

    fn numel(&self) -> usize {
        self.data.len()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);
    let scale = 1.0 / (mean_sq + eps).sqrt();
    x.iter().map(|v| v * scale).collect()
}
"""


class ByteTokenizer:
    """Simple, deterministic byte-level tokenizer (vocab_size = 256) with zero external deps."""

    vocab_size: int = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return bytes(t & 0xFF for t in tokens).decode("utf-8", errors="replace")


@dataclass
class GPTConfig:
    """Configuration for the autoresearch-style GPT model."""

    sequence_len: int = 64
    vocab_size: int = 256
    n_layer: int = 2
    n_head: int = 4
    n_kv_head: int = 4
    n_embd: int = 64
    ca_mem_dim: int = 64
    ca_ticks: int = 2
    far_hash_dim: int = 16
    far_hash_buckets: int = 256


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx: int, n_layer: int) -> bool:
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[3] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], dim=3)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, QK-RMSNorm, and gated value embeddings."""

    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = min(32, self.n_embd)
        self.ve_gate = (
            nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, config.n_layer)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        b, t, _ = x.size()
        q = self.c_q(x).view(b, t, self.n_head, self.head_dim)
        k = self.c_k(x).view(b, t, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(b, t, self.n_kv_head, self.head_dim)

        if ve is not None and self.ve_gate is not None:
            ve = ve.view(b, t, self.n_kv_head, self.head_dim)
            gate = 2.0 * torch.sigmoid(self.ve_gate(x[..., : self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q = rms_norm(apply_rotary_emb(q, cos, sin)).transpose(1, 2)
        k = rms_norm(apply_rotary_emb(k, cos, sin)).transpose(1, 2)
        v = v.transpose(1, 2)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(b, t, self.n_embd)
        return self.c_proj(y)


class ReLUSquaredMLP(nn.Module):
    """Autoresearch ReLU^2 feed-forward block."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()
        return self.c_proj(x)


class Block(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = ReLUSquaredMLP(config)

    def forward(
        self,
        x: torch.Tensor,
        ve: torch.Tensor | None,
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), ve, cos_sin)
        x = x + self.mlp(rms_norm(x))
        return x


class FarTransferMemory(nn.Module):
    """Trainable causal n-gram hash table + dilated regulator glider cellular automaton."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ticks = config.ca_ticks
        self.hash_mask = config.far_hash_buckets - 1
        assert (config.far_hash_buckets & self.hash_mask) == 0, "far_hash_buckets must be power of 2"
        assert config.ca_mem_dim == 64
        self.W_mem = nn.Parameter(torch.empty(config.far_hash_buckets, config.far_hash_dim))
        self.W_in = nn.Parameter(torch.empty(config.far_hash_dim, config.ca_mem_dim))
        self.W_out = nn.Parameter(torch.empty(config.ca_mem_dim, config.n_embd))

    @staticmethod
    def _lag(s: torch.Tensor, d: int) -> torch.Tensor:
        return F.pad(s, (0, 0, d, 0))[:, : s.size(1)]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.size()
        ids_i64 = ids.to(torch.int64)
        p1 = F.pad(ids_i64, (1, 0))[:, :t]
        p2 = F.pad(ids_i64, (2, 0))[:, :t]
        h2 = (ids_i64 * 1000003 + p1 * 9176) & self.hash_mask
        h3 = (ids_i64 * 1000003 + p1 * 9176 + p2 * 5273) & self.hash_mask

        e2 = F.embedding(h2, self.W_mem)
        e3 = F.embedding(h3, self.W_mem)
        s = torch.tanh(0.5 * (e2 + e3) @ self.W_in)

        for _ in range(self.ticks):
            z = 0.5 * s + 0.25 * self._lag(s, 1) + 0.125 * self._lag(s, 2) + 0.125 * self._lag(s, 4)
            cool = torch.sigmoid(8.0 * (s.abs() - 0.6))
            q = torch.tanh(z) * (1.0 - cool)
            g = 2.0 * torch.sigmoid(z[..., :4])
            q_body = q[..., 4:].reshape(b, t, 15, 4) * g.unsqueeze(2)
            s = torch.cat([q[..., :4], q_body.reshape(b, t, 60)], dim=-1)

        return s @ self.W_out


class AutoresearchGPT(nn.Module):
    """Autoresearch-style GPT model compatible with `torch.compile(..., backend='cubecl')`."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.far_transfer = FarTransferMemory(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.full((config.n_layer,), 0.1))

        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict(
            {
                str(i): nn.Embedding(config.vocab_size, kv_dim)
                for i in range(config.n_layer)
                if has_ve(i, config.n_layer)
            }
        )

        cos, sin = self._precompute_rotary(config.sequence_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    @staticmethod
    def _precompute_rotary(
        seq_len: int, head_dim: int, base: float = 10000.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        return freqs.cos()[None, :, None, :], freqs.sin()[None, :, None, :]

    @torch.no_grad()
    def init_weights(self) -> None:
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.5)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        s = (3.0**0.5) * (self.config.n_embd**-0.5)
        for block in self.blocks:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            if block.attn.ve_gate is not None:
                nn.init.zeros_(block.attn.ve_gate.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            nn.init.zeros_(block.mlp.c_proj.weight)
        nn.init.normal_(self.far_transfer.W_mem, mean=0.0, std=0.02)
        nn.init.uniform_(self.far_transfer.W_in, -s, s)
        nn.init.normal_(self.far_transfer.W_out, mean=0.0, std=0.001)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        _, t = idx.size()
        cos_sin = (self.cos[:, :t], self.sin[:, :t])

        x = rms_norm(self.wte(idx))
        x0 = x
        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin)

        x = x + 0.0625 * self.far_transfer(idx)
        x = rms_norm(x)

        softcap = 15.0
        logits = softcap * torch.tanh(self.lm_head(x) / softcap)
        if targets is not None:
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits


def make_batches(
    tokens: list[int], batch_size: int, seq_len: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples a random batch of `(x, y)` token windows from `tokens`."""
    data = torch.tensor(tokens, dtype=torch.int64)
    max_start = len(tokens) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=gen)
    x = torch.stack([data[s : s + seq_len] for s in starts])
    y = torch.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    return x, y


@torch.no_grad()
def generate(
    compiled_model: nn.Module,
    tokenizer: ByteTokenizer,
    prompt: str,
    max_new_tokens: int,
    seq_len: int,
    temperature: float = 0.0,
) -> str:
    """Runs autoregressive next-token generation using the compiled CubeCL model."""
    compiled_model.eval()
    tokens = tokenizer.encode(prompt)
    if not tokens:
        tokens = [ord("\n")]

    for _ in range(max_new_tokens):
        # Pad or crop to fixed `seq_len` so a single compiled CubeCL graph handles every step.
        ctx = tokens[-seq_len:]
        pad_len = seq_len - len(ctx)
        padded = [0] * pad_len + ctx
        idx = torch.tensor([padded], dtype=torch.int64)
        logits = compiled_model(idx)[0, -1]
        if temperature <= 0.0:
            next_tok = int(torch.argmax(logits).item())
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            next_tok = int(torch.multinomial(probs, num_samples=1).item())
        tokens.append(next_tok)

    return tokenizer.decode(tokens)


@torch.no_grad()
def check_causality(compiled_model: nn.Module, vocab_size: int, seq_len: int) -> float:
    """Verifies perturbing future tokens does not leak into earlier logits."""
    compiled_model.eval()
    x1 = torch.randint(0, vocab_size, (1, seq_len), dtype=torch.int64)
    x2 = x1.clone()
    mid = seq_len // 2
    x2[:, mid] = (x1[:, mid] + 1) % vocab_size
    x2[:, -1] = (x1[:, -1] + 1) % vocab_size
    l1 = compiled_model(x1)
    l2 = compiled_model(x2)
    leak = (l1[:, :mid] - l2[:, :mid]).abs().max().item()
    assert leak < 1e-5, f"Causality leak detected! max_diff={leak}"
    return leak


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoresearch-style GPT training & inference on CubeCL")
    parser.add_argument("--steps", type=int, default=30, help="Number of training steps")
    parser.add_argument("--batch-size", type=int, default=4, help="Training batch size")
    parser.add_argument("--seq-len", type=int, default=64, help="Sequence length")
    parser.add_argument("--n-layer", type=int, default=2, help="Number of Transformer layers")
    parser.add_argument("--n-embd", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--n-head", type=int, default=4, help="Number of attention heads")
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate")
    parser.add_argument("--data-file", type=str, default=None, help="Optional UTF-8 text file to train on")
    parser.add_argument("--prompt", type=str, default="fn main()", help="Prompt for autoregressive inference")
    parser.add_argument("--max-new-tokens", type=int, default=48, help="Tokens to generate after training")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--save-checkpoint", type=str, default=None, help="Path to save trained weights")
    parser.add_argument("--load-checkpoint", type=str, default=None, help="Path to load pretrained weights")
    parser.add_argument("--check-causality", action="store_true", help="Run causal leakage verification")
    args = parser.parse_args()

    torch.manual_seed(42)
    backend_name = cubecl_torch.active_backend_name("auto")
    print(f"CubeCL backend: {backend_name} ({len(cubecl_torch.supported_ops())} native ATen ops)")

    tokenizer = ByteTokenizer()
    if args.data_file:
        with open(args.data_file, "r", encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = DEFAULT_CORPUS
    tokens = tokenizer.encode(corpus)
    if not tokens:
        raise ValueError("training corpus must not be empty")
    while len(tokens) < args.seq_len + 16:
        tokens = tokens + tokens

    config = GPTConfig(
        sequence_len=args.seq_len,
        vocab_size=tokenizer.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_head,
        n_embd=args.n_embd,
    )
    model = AutoresearchGPT(config)
    if args.load_checkpoint:
        model.load_state_dict(torch.load(args.load_checkpoint, weights_only=True))
        print(f"Loaded checkpoint from {args.load_checkpoint}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"AutoresearchGPT params: {n_params:,} | config: {config}")

    compiled_model = torch.compile(model, backend="cubecl")

    if args.steps > 0:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        gen = torch.Generator().manual_seed(1337)
        compiled_model.train()
        first_loss: float | None = None
        last_loss = math.inf

        for step in range(args.steps):
            x, y = make_batches(tokens, args.batch_size, args.seq_len, gen)
            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = compiled_model(x, y)
            loss.backward()
            optimizer.step()
            dt = time.perf_counter() - t0
            loss_val = float(loss.item())
            if first_loss is None:
                first_loss = loss_val
            last_loss = loss_val
            if step == 0 or (step + 1) % max(1, args.steps // 6) == 0 or step == args.steps - 1:
                tok_s = int((args.batch_size * args.seq_len) / max(dt, 1e-6))
                print(
                    f"step {step + 1:04d}/{args.steps:04d} | loss: {loss_val:.4f} | "
                    f"dt: {dt * 1000:.1f}ms | tok/s: {tok_s:,}"
                )

        print(f"Training complete: loss {first_loss:.4f} -> {last_loss:.4f}")

        if args.save_checkpoint:
            torch.save(model.state_dict(), args.save_checkpoint)
            print(f"Saved checkpoint to {args.save_checkpoint}")

    if args.check_causality:
        leak = check_causality(compiled_model, config.vocab_size, args.seq_len)
        print(f"Causality check passed (max_diff={leak:.2e})")

    if args.max_new_tokens > 0:
        t0 = time.perf_counter()
        output = generate(
            compiled_model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            seq_len=args.seq_len,
            temperature=args.temperature,
        )
        dt = time.perf_counter() - t0
        print(f"\n--- Generated ({args.max_new_tokens} tokens in {dt:.2f}s) ---")
        print(output)


if __name__ == "__main__":
    main()
