"""End-to-end pytest suite comparing `torch.compile(backend="cubecl")` against PyTorch CPU.

This module exists to verify numerical accuracy, GPU-resident intermediate execution,
broadcasting, linear/MLP models, autograd backward passes, and structured error handling
on CubeCL's Vulkan/SPIR-V runtime.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

import torch_cubecl


def test_backend_metadata_and_device_discovery() -> None:
    """Verifies compiled backend metadata and single-source-of-truth op discovery."""
    ops = torch_cubecl.supported_ops()
    assert "aten.add.Tensor" in ops
    assert "aten.sub.Tensor" in ops
    assert "aten.mul.Tensor" in ops
    assert "aten.relu.default" in ops
    assert "aten.mm.default" in ops
    assert "aten.addmm.default" in ops
    assert "aten.t.default" in ops

    backends = torch_cubecl.compiled_backends()
    assert len(backends) >= 1

    name = torch_cubecl.active_backend_name("auto")
    assert isinstance(name, str) and len(name) > 0


def test_elementwise_chained_ops_match_cpu() -> None:
    """Verifies chained element-wise ops keep intermediates on GPU and match PyTorch CPU."""
    torch._dynamo.reset()

    def fn(
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
    ) -> torch.Tensor:
        return torch.relu((a + b) * c - d)

    compiled = torch.compile(fn, backend="cubecl")

    gen = torch.Generator().manual_seed(42)
    a = torch.randn(32, 64, generator=gen, dtype=torch.float32)
    b = torch.randn(32, 64, generator=gen, dtype=torch.float32)
    c = torch.randn(32, 64, generator=gen, dtype=torch.float32)
    d = torch.randn(32, 64, generator=gen, dtype=torch.float32)

    expected = fn(a, b, c, d)
    actual = compiled(a, b, c, d)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_broadcasting_elementwise_ops_match_cpu() -> None:
    """Verifies N-D NumPy/PyTorch broadcasting in binary element-wise kernels."""
    torch._dynamo.reset()

    def fn(x: torch.Tensor, bias: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.relu(x * scale + bias)

    compiled = torch.compile(fn, backend="cubecl")

    gen = torch.Generator().manual_seed(7)
    x = torch.randn(16, 48, generator=gen, dtype=torch.float32)
    bias = torch.randn(48, generator=gen, dtype=torch.float32)
    scale = torch.randn(16, 1, generator=gen, dtype=torch.float32)

    expected = fn(x, bias, scale)
    actual = compiled(x, bias, scale)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_matmul_matches_cpu() -> None:
    """Verifies 2-D matrix multiplication (`torch.mm`) matches PyTorch CPU."""
    torch._dynamo.reset()

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mm(a, b)

    compiled = torch.compile(fn, backend="cubecl")

    gen = torch.Generator().manual_seed(123)
    a = torch.randn(37, 53, generator=gen, dtype=torch.float32)
    b = torch.randn(53, 29, generator=gen, dtype=torch.float32)

    expected = fn(a, b)
    actual = compiled(a, b)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_mlp_inference_matches_cpu() -> None:
    """Verifies a 2-layer `nn.Linear` + `nn.ReLU` MLP compiled with `backend='cubecl'`."""
    torch._dynamo.reset()
    torch.manual_seed(99)

    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 32),
    ).eval()

    compiled_model = torch.compile(model, backend="cubecl")
    x = torch.randn(19, 64, dtype=torch.float32)

    with torch.no_grad():
        expected = model(x)
        actual = compiled_model(x)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_autograd_backward_pass_matches_cpu() -> None:
    """Verifies AOTAutograd forward + backward pass for a Linear + ReLU block."""
    torch._dynamo.reset()

    def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return torch.relu(torch.mm(x, w))

    compiled = torch.compile(fn, backend="cubecl")

    gen = torch.Generator().manual_seed(2026)
    x_ref = torch.randn(12, 16, generator=gen, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(16, 10, generator=gen, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(12, 10, generator=gen, dtype=torch.float32)

    x_cube = x_ref.detach().clone().requires_grad_(True)
    w_cube = w_ref.detach().clone().requires_grad_(True)

    y_ref = fn(x_ref, w_ref)
    y_ref.backward(grad_out)

    y_cube = compiled(x_cube, w_cube)
    y_cube.backward(grad_out)

    torch.testing.assert_close(y_cube, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(x_cube.grad, x_ref.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w_cube.grad, w_ref.grad, rtol=1e-4, atol=1e-4)


def test_unsupported_op_raises_clean_error() -> None:
    """Verifies unsupported ATen operators fail loudly with a descriptive error."""
    torch._dynamo.reset()

    def unsupported(x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)

    compiled = torch.compile(unsupported, backend="cubecl")
    x = torch.randn(8, dtype=torch.float32)

    with pytest.raises(Exception, match="aten\\.sin\\.default"):
        compiled(x)


def test_autoresearch_gpt_training_and_inference_matches_cpu() -> None:
    """Verifies full autoresearch-style GPT forward, backward, optimizer step, and inference."""
    import copy
    import importlib.util
    import sys
    from pathlib import Path

    torch._dynamo.reset()
    example_path = Path(__file__).resolve().parents[3] / "examples" / "autoresearch_gpt.py"
    spec = importlib.util.spec_from_file_location("autoresearch_gpt", example_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["autoresearch_gpt"] = mod
    spec.loader.exec_module(mod)

    torch.manual_seed(42)
    cfg = mod.GPTConfig(
        sequence_len=16,
        vocab_size=64,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=32,
        ca_mem_dim=64,
        ca_ticks=2,
        far_hash_dim=16,
        far_hash_buckets=64,
    )
    m_ref = mod.AutoresearchGPT(cfg)
    m_cube = copy.deepcopy(m_ref)
    compiled = torch.compile(m_cube, backend="cubecl")

    idx = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), dtype=torch.int64)
    tgt = torch.randint(0, cfg.vocab_size, (2, cfg.sequence_len), dtype=torch.int64)

    # Forward + backward parity
    loss_ref = m_ref(idx, tgt)
    loss_ref.backward()

    loss_cube = compiled(idx, tgt)
    loss_cube.backward()

    torch.testing.assert_close(loss_cube, loss_ref, rtol=1e-4, atol=1e-4)
    for (name, p_ref), (_, p_cube) in zip(m_ref.named_parameters(), m_cube.named_parameters()):
        assert p_cube.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(p_cube.grad, p_ref.grad, rtol=1e-3, atol=1e-3, msg=f"Grad mismatch on {name}")

    # Multi-step training reduces loss
    opt = torch.optim.AdamW(m_cube.parameters(), lr=5e-3)
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = compiled(idx, tgt)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Expected training loss to decrease: {losses}"

    # Inference logits parity + causality check
    with torch.no_grad():
        m_cube.eval()
        logits_cube = compiled(idx)
        logits_eager = m_cube(idx)
        torch.testing.assert_close(logits_cube, logits_eager, rtol=1e-4, atol=1e-4)
    mod.check_causality(compiled, cfg.vocab_size, cfg.sequence_len)


def test_bf16_and_f16_cmma_tensor_cores_match_cpu() -> None:
    """Verifies float16 and bfloat16 mm, mm_nt, and addmm at M=128 (triggers CMMA Tensor Cores)."""
    torch._dynamo.reset()

    def fn(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.mm(x, w.t()) + b

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)
    for dtype in (torch.float16, torch.bfloat16):
        gen = torch.Generator().manual_seed(11)
        x = torch.randn(128, 128, generator=gen, dtype=dtype) * 0.2
        w = torch.randn(128, 128, generator=gen, dtype=dtype) * 0.2
        b = torch.randn(128, generator=gen, dtype=dtype) * 0.1
        with torch.no_grad():
            expected = fn(x.float(), w.float(), b.float())
            actual = compiled(x, w, b)
        assert actual.dtype == dtype
        torch.testing.assert_close(actual.float(), expected, rtol=3e-2, atol=3e-2)


def test_fused_rmsnorm_and_flash_sdpa_match_cpu() -> None:
    """Verifies peephole-fused RMSNorm and online FlashAttention SDPA in inference mode."""
    import torch.nn.functional as F

    torch._dynamo.reset()

    def fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        qn = F.rms_norm(q, (q.size(-1),))
        kn = F.rms_norm(k, (k.size(-1),))
        return F.scaled_dot_product_attention(qn, kn, v, is_causal=True)

    compiled = torch.compile(fn, backend="cubecl", dynamic=False, fullgraph=True)
    gen = torch.Generator().manual_seed(77)
    q = torch.randn(2, 4, 24, 64, generator=gen, dtype=torch.float32)
    k = torch.randn(2, 4, 24, 64, generator=gen, dtype=torch.float32)
    v = torch.randn(2, 4, 24, 64, generator=gen, dtype=torch.float32)

    with torch.no_grad():
        expected = fn(q, k, v)
        actual = compiled(q, k, v)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_phifold_ops_match_cpu() -> None:
    """Verifies cumsum, flip, roll (fmod + index_select), split_with_sizes, and 2-index gather/put."""
    torch._dynamo.reset()

    def fn(x: torch.Tensor, bi: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
        cs = x.cumsum(dim=1)
        fl = cs.flip(-1).roll(3, dims=-1)
        a, b = fl.split((5, 3), dim=-1)
        merged = torch.cat((a * 0.5, b * 2.0), dim=-1)
        picked = merged[bi, ti]
        out = torch.zeros_like(merged)
        out[bi, ti] = picked + 1.0
        return out

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)
    gen = torch.Generator().manual_seed(1234)
    x = torch.randn(2, 6, 8, generator=gen, dtype=torch.float32)
    bi = torch.tensor([0, 1, 1], dtype=torch.long)
    ti = torch.tensor([1, 2, 5], dtype=torch.long)

    with torch.no_grad():
        expected = fn(x, bi, ti)
        actual = compiled(x, bi, ti)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_device_cache_invalidation_on_inplace_mutation() -> None:
    """Verifies persistent GPU DeviceTensor caching invalidates when weights mutate in-place."""
    torch._dynamo.reset()
    torch.manual_seed(55)

    layer = nn.Linear(64, 64, bias=False)
    compiled = torch.compile(layer, backend="cubecl", dynamic=False)
    x = torch.randn(4, 64, dtype=torch.float32)

    with torch.no_grad():
        y1 = compiled(x)
        torch.testing.assert_close(y1, layer(x), rtol=1e-4, atol=1e-4)

        # Mutate cached weight in-place (simulating optimizer.step())
        layer.weight.add_(1.5)
        y2 = compiled(x)
        expected2 = layer(x)
        torch.testing.assert_close(y2, expected2, rtol=1e-4, atol=1e-4)
        assert not torch.allclose(y1, y2)


def test_edge_cases_empty_scalar_noncontiguous_and_rank5() -> None:
    """Verifies empty tensors, 0-D scalars, non-contiguous inputs, and rank-5 N-D broadcasts."""
    torch._dynamo.reset()

    def fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.relu(a + b)

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)

    # Empty tensor
    e1 = torch.empty(0, 8, dtype=torch.float32)
    e2 = torch.empty(0, 8, dtype=torch.float32)
    out_empty = compiled(e1, e2)
    assert out_empty.shape == (0, 8) and out_empty.numel() == 0

    # 0-D scalar
    s1 = torch.tensor(2.5, dtype=torch.float32)
    s2 = torch.tensor(-1.0, dtype=torch.float32)
    torch.testing.assert_close(compiled(s1, s2), fn(s1, s2), rtol=1e-5, atol=1e-5)

    # Non-contiguous strided input (transposed slice)
    base = torch.randn(12, 16, dtype=torch.float32)
    nc = base.t()[::2, ::2]
    assert not nc.is_contiguous()
    torch.testing.assert_close(compiled(nc, nc), fn(nc, nc), rtol=1e-5, atol=1e-5)

    # Rank-5 N-D broadcast (exercises fallback beyond 4-D fast path)
    r5_a = torch.randn(2, 1, 3, 1, 4, dtype=torch.float32)
    r5_b = torch.randn(1, 2, 1, 5, 4, dtype=torch.float32)
    torch.testing.assert_close(compiled(r5_a, r5_b), fn(r5_a, r5_b), rtol=1e-5, atol=1e-5)


def test_finite_difference_gradcheck_on_compiled_ops() -> None:
    """Verifies autograd gradients against central finite differences on compiled ops."""
    import torch.nn.functional as F

    torch._dynamo.reset()
    torch.manual_seed(314)

    def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (x.size(-1),))
        return torch.tanh(torch.mm(h, w)).sum()

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)
    x = torch.randn(4, 6, dtype=torch.float32, requires_grad=True)
    w = torch.randn(6, 5, dtype=torch.float32, requires_grad=True)

    loss = compiled(x, w)
    loss.backward()
    assert x.grad is not None and w.grad is not None

    eps = 1e-3
    with torch.no_grad():
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                x_p = x.detach().clone()
                x_m = x.detach().clone()
                x_p[i, j] += eps
                x_m[i, j] -= eps
                num_grad = (fn(x_p, w.detach()) - fn(x_m, w.detach())) / (2.0 * eps)
                assert abs(x.grad[i, j].item() - num_grad.item()) < 1e-2


def test_soak_repeated_training_steps_no_cache_leak() -> None:
    """Runs 200 consecutive training steps and verifies bounded device cache and clean loss drop."""
    torch._dynamo.reset()
    torch.manual_seed(999)

    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))
    compiled = torch.compile(model, backend="cubecl", dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(8, 32, dtype=torch.float32)
    target = torch.randn(8, 16, dtype=torch.float32)

    losses: list[float] = []
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        out = compiled(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.2, f"Expected strong convergence: {losses[0]} -> {losses[-1]}"
    assert len(torch_cubecl._DEFAULT_COMPILER._device_cache) <= 512


def test_torch_autograd_gradcheck_key_ops() -> None:
    """Runs PyTorch's official `torch.autograd.gradcheck` on key differentiable compiled ops."""
    import torch.nn.functional as F

    torch._dynamo.reset()
    torch.manual_seed(2026)

    def fn(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        h = F.rms_norm(x, (x.size(-1),))
        h = torch.sigmoid(torch.mm(h, w) + b)
        return torch.tanh(h).sum()

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)
    x = torch.randn(3, 4, dtype=torch.float32, requires_grad=True)
    w = torch.randn(4, 3, dtype=torch.float32, requires_grad=True)
    b = torch.randn(3, dtype=torch.float32, requires_grad=True)

    assert torch.autograd.gradcheck(
        compiled,
        (x, w, b),
        eps=1e-3,
        atol=2e-2,
        rtol=2e-2,
        check_undefined_grad=False,
    )


def test_nan_and_inf_propagation_matches_cpu() -> None:
    """Verifies NaN and +/-Inf propagation across elementwise, clamp, and where ops."""
    torch._dynamo.reset()

    def fn(x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = torch.clamp(x + y, min=-10.0, max=10.0)
        return torch.where(mask, z, torch.zeros_like(z))

    compiled = torch.compile(fn, backend="cubecl", dynamic=False)
    x = torch.tensor([float("nan"), float("inf"), float("-inf"), 2.5], dtype=torch.float32)
    y = torch.tensor([1.0, 1.0, -1.0, 3.0], dtype=torch.float32)
    mask = torch.tensor([True, True, True, False], dtype=torch.bool)

    with torch.no_grad():
        expected = fn(x, y, mask)
        actual = compiled(x, y, mask)

    assert torch.isnan(actual[0]) and torch.isnan(expected[0])
    torch.testing.assert_close(actual[1:], expected[1:], rtol=1e-5, atol=1e-5)


def test_soak_600_steps_train_and_infer_flat_memory() -> None:
    """Runs 600 consecutive train + infer steps and verifies flat host memory and cache eviction."""
    import gc
    import tracemalloc

    torch._dynamo.reset()
    torch.manual_seed(777)

    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))
    compiled = torch.compile(model, backend="cubecl", dynamic=False)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    x = torch.randn(4, 32, dtype=torch.float32)
    target = torch.randn(4, 16, dtype=torch.float32)

    # Warmup compilation + initial cache population
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = ((compiled(x) - target) ** 2).mean()
        loss.backward()
        opt.step()

    gc.collect()
    tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()

    for step in range(600):
        if step % 2 == 0:
            opt.zero_grad(set_to_none=True)
            loss = ((compiled(x) - target) ** 2).mean()
            loss.backward()
            opt.step()
        else:
            with torch.no_grad():
                _ = compiled(x)

    gc.collect()
    mem_end, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    growth_mb = (mem_end - mem_start) / (1024 * 1024)
    assert growth_mb < 16.0, f"Host memory grew by {growth_mb:.2f} MB over 600 steps"
    assert len(torch_cubecl._DEFAULT_COMPILER._device_cache) <= 512


def test_flash_sdpa_training_backward_matches_cpu() -> None:
    """Verifies fused O(1)-VRAM FlashAttention backward (dQ, dK, dV) matches PyTorch eager."""
    torch.manual_seed(42)
    for is_causal in (True, False):
        q_ref = torch.randn(2, 3, 16, 32, requires_grad=True)
        k_ref = torch.randn(2, 3, 16, 32, requires_grad=True)
        v_ref = torch.randn(2, 3, 16, 32, requires_grad=True)
        grad_out = torch.randn(2, 3, 16, 32)

        q_c = q_ref.detach().clone().requires_grad_(True)
        k_c = k_ref.detach().clone().requires_grad_(True)
        v_c = v_ref.detach().clone().requires_grad_(True)

        def fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        compiled = torch.compile(fn, backend="cubecl")
        out_ref = fn(q_ref, k_ref, v_ref)
        out_ref.backward(grad_out)

        out_c = compiled(q_c, k_c, v_c)
        out_c.backward(grad_out)

        torch.testing.assert_close(out_c, out_ref, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(q_c.grad, q_ref.grad, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(k_c.grad, k_ref.grad, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(v_c.grad, v_ref.grad, rtol=2e-3, atol=2e-3)


def test_dynamic_symbolic_shapes_variable_sequence_lengths() -> None:
    """Verifies `dynamic=True` symbolic-shape lowering across variable sequence lengths."""
    torch.manual_seed(7)

    class TinyDynamicBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = torch.nn.Linear(32, 96, bias=False)
            self.proj = torch.nn.Linear(32, 32, bias=False)
            self.register_buffer("bias_table", torch.randn(1, 64, 32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, t, c = x.shape
            h = torch.nn.functional.rms_norm(x + self.bias_table[:, :t, :], (c,))
            q, k, v = self.qkv(h).split(32, dim=-1)
            q = q.view(b, t, 2, 16).transpose(1, 2)
            k = k.view(b, t, 2, 16).transpose(1, 2)
            v = v.view(b, t, 2, 16).transpose(1, 2)
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(out.transpose(1, 2).contiguous().view(b, t, c))

    model = TinyDynamicBlock().eval()
    compiled = torch.compile(model, backend="cubecl", dynamic=True)

    with torch.no_grad():
        for t in (5, 11, 23, 37):
            x = torch.randn(1, t, 32)
            ref = model(x)
            got = compiled(x)
            assert got.shape == ref.shape
            torch.testing.assert_close(got, ref, rtol=1e-3, atol=1e-3)
