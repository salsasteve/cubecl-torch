"""Minimal 3-layer MLP classification training & evaluation example on `backend="cubecl"`.

Generates a synthetic multi-class spiral dataset (zero external downloads), trains an MLP
using `torch.compile(model, backend="cubecl")`, and prints training loss and accuracy.

Usage:
    .venv/bin/python crates/cubecl-torch/examples/mlp_classifier.py
    .venv/bin/python crates/cubecl-torch/examples/mlp_classifier.py --epochs 80 --hidden 128
"""

from __future__ import annotations

import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import cubecl_torch


def make_spiral_dataset(
    n_per_class: int = 128, n_classes: int = 4, seed: int = 42
) -> tuple[torch.Tensor, torch.Tensor]:
    """Creates a 2-D multi-class spiral dataset `(x, y)`."""
    gen = torch.Generator().manual_seed(seed)
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for c in range(n_classes):
        r = torch.linspace(0.1, 1.0, n_per_class)
        t = (
            torch.linspace(c * 4.0, (c + 1) * 4.0, n_per_class)
            + torch.randn(n_per_class, generator=gen) * 0.25
        )
        pts = torch.stack([r * torch.sin(t), r * torch.cos(t)], dim=-1)
        xs.append(pts)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    x = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    perm = torch.randperm(x.size(0), generator=gen)
    return x[perm], y[perm]


class SpiralMLP(nn.Module):
    """Simple 3-layer MLP with ReLU activations."""

    def __init__(self, hidden: int = 64, n_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    parser = argparse.ArgumentParser(description="MLP spiral classifier trained on CubeCL")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-2)
    args = parser.parse_args()

    torch.manual_seed(0)
    print(f"CubeCL backend: {cubecl_torch.active_backend_name('auto')}")

    x, y = make_spiral_dataset(n_per_class=128, n_classes=4)
    model = SpiralMLP(hidden=args.hidden, n_classes=4)
    compiled = torch.compile(model, backend="cubecl", dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad(set_to_none=True)
        logits = compiled(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        if epoch == 1 or epoch % max(1, args.epochs // 6) == 0 or epoch == args.epochs:
            acc = (logits.argmax(dim=-1) == y).float().mean().item() * 100.0
            print(f"epoch {epoch:03d}/{args.epochs:03d} | loss: {loss.item():.4f} | acc: {acc:5.1f}%")

    dt = time.perf_counter() - t0
    with torch.no_grad():
        compiled.eval()
        final_acc = (compiled(x).argmax(dim=-1) == y).float().mean().item() * 100.0
    print(f"Done in {dt:.2f}s | final accuracy: {final_acc:.1f}% (chance = {100.0 / 4:.1f}%)")
    assert not math.isnan(loss.item()) and final_acc > 80.0


if __name__ == "__main__":
    main()
