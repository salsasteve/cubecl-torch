"""Regression tests for audited dtype, indexing, attention, and cache failures."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import cubecl_torch
from cubecl_torch import _cubecl_torch
from cubecl_torch.compiler import CubeCLCompiler


def _compile(fn):
    torch._dynamo.reset()
    return torch.compile(fn, backend="cubecl", dynamic=False)


def _check(fn, *args):
    compiled = _compile(fn)
    with torch.no_grad():
        expected = fn(*args)
        actual = compiled(*args)
    if isinstance(expected, tuple):
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, equal_nan=True)
    else:
        torch.testing.assert_close(actual, expected, equal_nan=True)
    return actual


def test_scalar_promotion_alpha_clamp_and_comparison():
    def fn(x):
        return (
            x + 0.5,
            torch.add(x, 2, alpha=3),
            1 - x,
            x.clamp(0.5, 1.5),
            x == 1.5,
        )

    _check(fn, torch.tensor([1, 2], dtype=torch.int32))


def test_mixed_tensor_dtypes_are_promoted():
    _check(
        lambda a, b: (a == b, a + b),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([1], dtype=torch.int32),
    )
    result = _check(
        lambda a, b: a + b,
        torch.ones(2, dtype=torch.float16),
        torch.ones(2, dtype=torch.bfloat16),
    )
    assert result.dtype == torch.float32


def test_float_cast_rounds_and_misc_scalar_ops_work():
    result = _check(
        lambda x: x.half().float(),
        torch.tensor([1.0001], dtype=torch.float32),
    )
    assert result.item() == 1.0
    _check(lambda x: torch.fmod(x, 2.0), torch.tensor([3.5]))
    _check(lambda x: ~x, torch.tensor([0, 1], dtype=torch.int32))


def test_creation_and_reduction_dtype_inference():
    full = _check(lambda: torch.full((2,), 1))
    assert full.dtype == torch.int64
    arange = _check(lambda: torch.arange(0, 1, 0.5))
    assert arange.dtype == torch.float32
    total = _check(lambda x: x.sum(dtype=torch.float32), torch.tensor([1, 2], dtype=torch.int32))
    assert total.dtype == torch.float32
    cumulative = _check(
        lambda x: x.cumsum(0, dtype=torch.float32),
        torch.tensor([1, 2], dtype=torch.int32),
    )
    assert cumulative.dtype == torch.float32


def test_empty_mean_nan_amax_and_integer_overflow():
    result = _check(lambda x: x.mean(1), torch.empty(2, 0, 3))
    assert torch.isnan(result).all()
    result = _check(lambda x: x.amax(0), torch.tensor([1.0, float("nan")]))
    assert torch.isnan(result)
    with pytest.raises(Exception, match="integer sum exceeds"):
        _compile(lambda x: x.sum())(
            torch.tensor([2_000_000_000, 2_000_000_000], dtype=torch.int32)
        )
    with pytest.raises(Exception, match="outside the supported i32 range"):
        _compile(lambda x: x + 1)(torch.tensor([2**40], dtype=torch.int64))


def test_multi_axis_rmsnorm_matches_eager():
    _check(
        lambda x: F.rms_norm(x, (3, 4)),
        torch.arange(24, dtype=torch.float32).reshape(2, 3, 4) / 10,
    )


def test_index_validation_negative_indices_and_accumulation_error():
    _check(
        lambda x, i: x[i],
        torch.arange(6).reshape(2, 3),
        torch.tensor([-1, 0]),
    )
    with pytest.raises(Exception, match="out of range"):
        _compile(lambda x, i: torch.gather(x, 0, i))(
            torch.tensor([10.0, 20.0]), torch.tensor([99])
        )
    with pytest.raises(Exception, match="leading, contiguous"):
        _compile(lambda x, i: x[:, i])(torch.arange(6).reshape(2, 3), torch.tensor([0, 1]))
    with pytest.raises(Exception, match="accumulate=true"):
        _compile(lambda x, i, j, v: x.index_put((i, j), v, accumulate=True))(
            torch.zeros(2, 3),
            torch.tensor([0, 0]),
            torch.tensor([1, 1]),
            torch.tensor([2.0, 3.0]),
        )


def test_sdpa_zero_scale_and_extreme_negative_scores():
    q = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    k = q.clone()
    v = torch.tensor([[[[10.0, 20.0], [30.0, 40.0]]]])
    _check(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, scale=0.0),
        q,
        k,
        v,
    )
    _check(
        lambda q, k, v: F.scaled_dot_product_attention(q, k, v, scale=1.0),
        torch.full((1, 1, 2, 1), 1e19),
        torch.tensor([[[[-1e19], [-2e19]]]]),
        torch.tensor([[[[10.0], [30.0]]]]),
    )


def test_eager_custom_sdpa_backward_has_real_gradients():
    def run(custom: bool):
        q = torch.tensor([[[[0.4, -0.2], [0.1, 0.7]]]], requires_grad=True)
        k = torch.tensor([[[[-0.3, 0.5], [0.6, -0.1]]]], requires_grad=True)
        v = torch.tensor([[[[1.0, -0.5], [0.25, 0.8]]]], requires_grad=True)
        if custom:
            out = torch.ops.cubecl.sdpa_fwd.default(q, k, v, False, None)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out.square().sum().backward()
        return q.grad, k.grad, v.grad

    actual = run(True)
    expected = run(False)
    for got, want in zip(actual, expected):
        assert got is not None and torch.isfinite(got).all()
        torch.testing.assert_close(got, want)


def test_bf16_large_values_do_not_use_f16_tensor_cores():
    a = torch.full((128, 128), 70_000, dtype=torch.bfloat16)
    b = torch.ones((128, 128), dtype=torch.bfloat16)
    result = _check(torch.mm, a, b)
    assert torch.isfinite(result).all()


def test_bmm_matches_eager():
    _check(
        torch.bmm,
        torch.randn(2, 3, 4),
        torch.randn(2, 4, 5),
    )


def test_device_cache_evicts_live_entries_at_cap():
    compiler = CubeCLCompiler(backend="auto")
    tensors = []
    with torch.no_grad():
        for value in range(513):
            tensor = torch.full((256,), float(value))
            tensors.append(tensor)
            compiler._prepare_runtime_input(tensor)
    assert len(tensors) == 513
    assert len(compiler._device_cache) == 512


def test_cross_engine_device_tensor_is_rejected():
    first = _cubecl_torch.CubeEngine("auto")
    second = _cubecl_torch.CubeEngine("auto")
    device = first.upload_tensor(torch.tensor([1.0]).numpy().tobytes(), [1], "float32")
    plan = second.compile_plan(1, 1, [], [0])
    with pytest.raises(ValueError, match="different CubeEngine"):
        plan.run_cached([device])


def test_non_cpu_inputs_are_rejected_when_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    with pytest.raises(NotImplementedError, match="CPU-hosted"):
        _compile(lambda x: x + 1)(torch.ones(2, device="cuda"))
