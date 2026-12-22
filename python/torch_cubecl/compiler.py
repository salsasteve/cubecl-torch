"""AOTAutograd compiler hook and FX graph lowering for the CubeCL PyTorch backend.

This module exists to lower PyTorch FX graphs produced by TorchDynamo and AOTAutograd
into flat SSA execution plans executed by the Rust `cubecl-torch` extension.
"""

from __future__ import annotations

import operator
import weakref
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.fx as fx
from functorch.compile import make_boxed_func
from torch._decomp import core_aten_decompositions, get_decompositions
from torch._dynamo.backends.common import aot_autograd
from torch.nn.attention import SDPBackend, sdpa_kernel

import torch.nn.functional as F
from torch_cubecl import _cubecl_torch


# --- Custom PyTorch ops for fused O(1)-VRAM FlashAttention forward & backward ---

@torch.library.custom_op("cubecl::sdpa_fwd", mutates_args=())
def _cubecl_sdpa_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=scale)


@_cubecl_sdpa_fwd.register_fake
def _cubecl_sdpa_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.custom_op("cubecl::sdpa_lse", mutates_args=())
def _cubecl_sdpa_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return _sdpa_reference_lse(q, k, is_causal, scale)


@_cubecl_sdpa_lse.register_fake
def _cubecl_sdpa_lse_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return q.new_empty(q.shape[:3], dtype=torch.float32)


@torch.library.custom_op("cubecl::sdpa_bwd_dq", mutates_args=())
def _cubecl_sdpa_bwd_dq(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    d_vec: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return _sdpa_reference_grads(q, k, v, dout, is_causal, scale)[0]


@_cubecl_sdpa_bwd_dq.register_fake
def _cubecl_sdpa_bwd_dq_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    d_vec: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.custom_op("cubecl::sdpa_bwd_dk", mutates_args=())
def _cubecl_sdpa_bwd_dk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    d_vec: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return _sdpa_reference_grads(q, k, v, dout, is_causal, scale)[1]


@_cubecl_sdpa_bwd_dk.register_fake
def _cubecl_sdpa_bwd_dk_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    d_vec: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return torch.empty_like(k)


@torch.library.custom_op("cubecl::sdpa_bwd_dv", mutates_args=())
def _cubecl_sdpa_bwd_dv(
    q: torch.Tensor,
    k: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = q @ k.transpose(-2, -1) * scale
    if is_causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    probabilities = (scores - lse.unsqueeze(-1)).exp()
    return probabilities.transpose(-2, -1) @ dout


@_cubecl_sdpa_bwd_dv.register_fake
def _cubecl_sdpa_bwd_dv_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    return torch.empty_like(k)


def _sdpa_reference_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> torch.Tensor:
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    scores = q @ k.transpose(-2, -1) * scale
    if is_causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    return torch.logsumexp(scores, dim=-1)


def _sdpa_reference_grads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dout: torch.Tensor,
    is_causal: bool,
    scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager fallback; compiled graphs lower the custom backward ops to Rust instead."""
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    lse = _sdpa_reference_lse(q, k, is_causal, scale).unsqueeze(-1)
    scores = q @ k.transpose(-2, -1) * scale
    if is_causal:
        mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    probabilities = (scores - lse).exp()
    d_vec = ((probabilities @ v) * dout).sum(dim=-1, keepdim=True)
    d_scores = probabilities * ((dout @ v.transpose(-2, -1)) - d_vec) * scale
    return (
        d_scores @ k,
        d_scores.transpose(-2, -1) @ q,
        probabilities.transpose(-2, -1) @ dout,
    )


def _sdpa_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    q, k, v, is_causal, scale = inputs
    ctx.save_for_backward(q, k, v, output)
    ctx.is_causal = is_causal
    ctx.scale = scale


def _sdpa_backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
    q, k, v, out = ctx.saved_tensors
    dout = grad_out.contiguous()
    lse = torch.ops.cubecl.sdpa_lse.default(q, k, ctx.is_causal, ctx.scale)
    d_vec = (out.float() * dout.float()).sum(dim=-1).contiguous()
    dq = torch.ops.cubecl.sdpa_bwd_dq.default(q, k, v, dout, lse, d_vec, ctx.is_causal, ctx.scale)
    dk = torch.ops.cubecl.sdpa_bwd_dk.default(q, k, v, dout, lse, d_vec, ctx.is_causal, ctx.scale)
    dv = torch.ops.cubecl.sdpa_bwd_dv.default(q, k, dout, lse, ctx.is_causal, ctx.scale)
    return dq, dk, dv, None, None


_cubecl_sdpa_fwd.register_autograd(_sdpa_backward, setup_context=_sdpa_setup_context)

_SDPA_CUSTOM_OP_MAP: dict[str, tuple[str, int]] = {
    "cubecl.sdpa_fwd.default": ("aten.sdpa_causal.default", 3),
    "cubecl.sdpa_lse.default": ("aten.sdpa_lse.default", 2),
    "cubecl.sdpa_bwd_dq.default": ("aten.sdpa_bwd_dq.default", 6),
    "cubecl.sdpa_bwd_dk.default": ("aten.sdpa_bwd_dk.default", 6),
    "cubecl.sdpa_bwd_dv.default": ("aten.sdpa_bwd_dv.default", 4),
}


def _rewrite_sdpa_for_training(gm: fx.GraphModule) -> None:
    """Rewrites eligible `F.scaled_dot_product_attention` nodes to `cubecl.sdpa_fwd`."""
    sdpa_targets = (
        F.scaled_dot_product_attention,
        torch._C._nn.scaled_dot_product_attention,
    )
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in sdpa_targets:
            continue
        args = node.args
        kwargs = node.kwargs
        if len(args) < 3:
            continue
        attn_mask = args[3] if len(args) > 3 else kwargs.get("attn_mask", None)
        dropout_p = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
        is_causal = bool(args[5] if len(args) > 5 else kwargs.get("is_causal", False))
        scale = args[6] if len(args) > 6 else kwargs.get("scale", None)
        enable_gqa = bool(kwargs.get("enable_gqa", False))
        if attn_mask is not None or float(dropout_p) != 0.0 or enable_gqa:
            continue
        q_val = args[0].meta.get("example_value")
        k_val = args[1].meta.get("example_value")
        v_val = args[2].meta.get("example_value")
        if (
            isinstance(q_val, torch.Tensor)
            and isinstance(k_val, torch.Tensor)
            and isinstance(v_val, torch.Tensor)
        ):
            if q_val.ndim != 4 or q_val.shape != k_val.shape or q_val.shape != v_val.shape:
                continue
            if isinstance(q_val.shape[-1], int) and q_val.shape[-1] > 128:
                continue
        scale_val = None if scale is None else float(scale)
        with gm.graph.inserting_before(node):
            q_c = gm.graph.call_method("contiguous", (args[0],))
            k_c = gm.graph.call_method("contiguous", (args[1],))
            v_c = gm.graph.call_method("contiguous", (args[2],))
            new_node = gm.graph.call_function(
                torch.ops.cubecl.sdpa_fwd.default,
                (q_c, k_c, v_c, is_causal, scale_val),
            )
        node.replace_all_uses_with(new_node)
        gm.graph.erase_node(node)
        changed = True
    if changed:
        gm.recompile()

# Canonical mapping between PyTorch dtypes and canonical dtype names used at the CPU<->GPU boundary.
_TORCH_TO_CANONICAL_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}

_CANONICAL_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    name: dtype for dtype, name in _TORCH_TO_CANONICAL_DTYPE.items()
}

# Normalization table for non-ATen Python/torch callables that may appear in FX graphs.
_FALLBACK_TARGET_MAP: dict[Any, str] = {
    operator.add: "aten.add.Tensor",
    operator.sub: "aten.sub.Tensor",
    operator.mul: "aten.mul.Tensor",
    operator.truediv: "aten.div.Tensor",
    operator.neg: "aten.neg.default",
    torch.add: "aten.add.Tensor",
    torch.sub: "aten.sub.Tensor",
    torch.mul: "aten.mul.Tensor",
    torch.div: "aten.div.Tensor",
    torch.neg: "aten.neg.default",
    torch.relu: "aten.relu.default",
    torch.nn.functional.relu: "aten.relu.default",
    torch.mm: "aten.mm.default",
    torch.bmm: "aten.bmm.default",
    torch.addmm: "aten.addmm.default",
    torch.t: "aten.t.default",
}

# Pure metadata/view-passthrough ATen ops emitted by AOTAutograd that alias their input slot.
_PASSTHROUGH_OPS: frozenset[str] = frozenset(
    {
        "aten.detach.default",
        "aten.alias.default",
        "aten.clone.default",
        "aten.lift_fresh_copy.default",
    }
)

# Upper clamp for open-ended Python slice bounds (e.g. sys.maxsize -> 2^63-1).
_MAX_SLICE_BOUND: int = 2_000_000_000

# Type alias for lowered Rust OpAttrs: (ints, floats, flag, optional_dtype_name).
OpAttrsTuple = tuple[list[int], list[float], bool, str | None]


def _empty_attrs() -> OpAttrsTuple:
    return ([], [], False, None)


def _dtype_to_name(dtype: torch.dtype | None) -> str | None:
    if dtype is None:
        return None
    name = _TORCH_TO_CANONICAL_DTYPE.get(dtype)
    if name is None:
        raise NotImplementedError(f"Unsupported PyTorch dtype attribute: {dtype!r}")
    return name


def _result_dtype(node: fx.Node) -> torch.dtype | None:
    value = node.meta.get("val", node.meta.get("example_value"))
    return value.dtype if isinstance(value, torch.Tensor) else None


def _build_decompositions(*, fuse_sdpa: bool = False) -> dict[Any, Callable[..., Any]]:
    """Builds the AOTAutograd decomposition table lowering high-level ATen ops to primitives."""
    decomps: dict[Any, Callable[..., Any]] = dict(core_aten_decompositions())
    if fuse_sdpa:
        decomps.pop(torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default, None)
    extra_ops = [
        torch.ops.aten._softmax.default,
        torch.ops.aten._log_softmax.default,
        torch.ops.aten._softmax_backward_data.default,
        torch.ops.aten._log_softmax_backward_data.default,
        torch.ops.aten.nll_loss_forward.default,
        torch.ops.aten.nll_loss_backward.default,
        torch.ops.aten.embedding_dense_backward.default,
        torch.ops.aten.native_layer_norm.default,
        torch.ops.aten.native_layer_norm_backward.default,
        torch.ops.aten.gelu.default,
        torch.ops.aten.gelu_backward.default,
        torch.ops.aten.silu.default,
        torch.ops.aten.silu_backward.default,
        torch.ops.aten.sigmoid_backward.default,
        torch.ops.aten.tanh_backward.default,
    ]
    decomps.update(get_decompositions(extra_ops))
    return decomps


def canonicalize_target(target: Any) -> str:
    """Normalizes an FX `call_function` target into a canonical ATen operator string."""
    if isinstance(target, torch._ops.OpOverload):
        schema_name = target._schema.name.replace("::", ".")
        name = f"{schema_name}.{target._overloadname}"
        # Normalize single-dim squeeze variants onto `aten.squeeze.dims`.
        if name in ("aten.squeeze.dim", "aten.squeeze.default"):
            return "aten.squeeze.dims"
        if name == "aten.reshape.default":
            return "aten.view.default"
        return name
    if target in _FALLBACK_TARGET_MAP:
        return _FALLBACK_TARGET_MAP[target]
    raise NotImplementedError(f"Unsupported FX target: {target!r}")


def _is_sym_val(val: Any) -> bool:
    return isinstance(val, (torch.SymInt, torch.SymFloat, torch.SymBool, int, float, bool))


def _resolve_val(value: Any, sym_env: dict[fx.Node, Any]) -> Any:
    return sym_env[value] if isinstance(value, fx.Node) else value


def _resolve_int(value: Any, sym_env: dict[fx.Node, Any]) -> int:
    return int(_resolve_val(value, sym_env))


def _resolve_float(value: Any, sym_env: dict[fx.Node, Any]) -> float:
    return float(_resolve_val(value, sym_env))


def _clamp_slice_int(value: Any, default: int, sym_env: dict[fx.Node, Any]) -> int:
    if value is None:
        return default
    v = _resolve_int(value, sym_env)
    if v > _MAX_SLICE_BOUND:
        return _MAX_SLICE_BOUND
    if v < -_MAX_SLICE_BOUND:
        return -_MAX_SLICE_BOUND
    return v


def _lower_op_args(
    op_name: str,
    node: fx.Node,
    sym_env: dict[fx.Node, Any],
) -> tuple[list[fx.Node], OpAttrsTuple]:
    """Extracts ordered tensor inputs and concrete `OpAttrsTuple` for an FX `call_function` node."""
    args = node.args
    kwargs = node.kwargs

    # --- Binary/ternary ops with optional scalar multipliers ---
    if op_name in ("aten.add.Tensor", "aten.sub.Tensor"):
        alpha = node.kwargs.get("alpha", 1)
        if alpha != 1:
            raise NotImplementedError(
                f"Operator '{op_name}' only supports alpha=1, got alpha={alpha!r}"
            )
        return ([args[0], args[1]], _empty_attrs())

    if op_name == "aten.addmm.default":
        beta = kwargs.get("beta", 1)
        alpha = node.kwargs.get("alpha", 1)
        if beta != 1 or alpha != 1:
            raise NotImplementedError(
                f"Operator '{op_name}' only supports beta=1 and alpha=1, "
                f"got beta={beta!r}, alpha={alpha!r}"
            )
        return ([args[0], args[1], args[2]], _empty_attrs())

    if op_name == "aten.threshold_backward.default":
        if len(args) >= 3 and args[2] != 0:
            raise NotImplementedError(
                f"Operator '{op_name}' only supports threshold=0, got {args[2]!r}"
            )
        return ([args[0], args[1]], _empty_attrs())

    # --- Scalar binary & comparison ops ---
    if op_name in (
        "aten.add.Scalar",
        "aten.sub.Scalar",
        "aten.mul.Scalar",
        "aten.div.Scalar",
        "aten.pow.Tensor_Scalar",
        "aten.bitwise_and.Scalar",
        "aten.fmod.Scalar",
        "aten.eq.Scalar",
        "aten.ne.Scalar",
        "aten.lt.Scalar",
        "aten.le.Scalar",
        "aten.gt.Scalar",
        "aten.ge.Scalar",
    ):
        scalar = _resolve_val(args[1], sym_env)
        int_list = [int(scalar)] if isinstance(scalar, (int, bool)) else []
        return ([args[0]], (int_list, [float(scalar)], False, None))

    if op_name == "aten.clamp.default":
        min_v = args[1] if len(args) > 1 else kwargs.get("min", None)
        max_v = args[2] if len(args) > 2 else kwargs.get("max", None)
        ints = [int(min_v is not None), int(max_v is not None)]
        floats = [
            _resolve_float(min_v, sym_env) if min_v is not None else 0.0,
            _resolve_float(max_v, sym_env) if max_v is not None else 0.0,
        ]
        return ([args[0]], (ints, floats, False, None))

    if op_name == "aten._to_copy.default":
        dtype_name = _dtype_to_name(kwargs.get("dtype", None))
        return ([args[0]], ([], [], False, dtype_name))

    # --- Tensor creation ops ---
    if op_name == "aten.full.default":
        shape = [_resolve_int(d, sym_env) for d in args[0]]
        fill_value = _resolve_float(args[1], sym_env)
        dtype_name = _dtype_to_name(kwargs.get("dtype", None) or _result_dtype(node))
        return ([], (shape, [fill_value], False, dtype_name))

    if op_name == "aten.full_like.default":
        fill_value = _resolve_float(args[1], sym_env)
        dtype_name = _dtype_to_name(kwargs.get("dtype", None) or _result_dtype(node))
        return ([args[0]], ([], [fill_value], False, dtype_name))

    if op_name == "aten.scalar_tensor.default":
        val = _resolve_float(args[0], sym_env)
        dtype_name = _dtype_to_name(kwargs.get("dtype", None) or _result_dtype(node))
        return ([], ([], [val], False, dtype_name))

    if op_name == "aten.arange.start_step":
        start = _resolve_float(args[0], sym_env)
        end = _resolve_float(args[1], sym_env)
        step = _resolve_float(args[2], sym_env) if len(args) > 2 else 1.0
        dtype_name = _dtype_to_name(kwargs.get("dtype", None) or _result_dtype(node))
        return ([], ([], [start, end, step], False, dtype_name))

    # --- Shape / view / slicing / concat / pad ops ---
    if op_name in ("aten.view.default", "aten.permute.default", "aten.expand.default", "aten.flip.default"):
        dims = [_resolve_int(d, sym_env) for d in args[1]]
        return ([args[0]], (dims, [], False, None))

    if op_name == "aten.unsqueeze.default":
        return ([args[0]], ([_resolve_int(args[1], sym_env)], [], False, None))

    if op_name == "aten.squeeze.dims":
        if len(args) == 1:
            dims: list[int] = []
        elif isinstance(args[1], (list, tuple)):
            dims = [_resolve_int(d, sym_env) for d in args[1]]
        else:
            dims = [_resolve_int(args[1], sym_env)]
        return ([args[0]], (dims, [], False, None))

    if op_name == "aten.slice.Tensor":
        dim = _resolve_int(args[1], sym_env) if len(args) > 1 else 0
        start = _clamp_slice_int(args[2] if len(args) > 2 else 0, 0, sym_env)
        end = _clamp_slice_int(args[3] if len(args) > 3 else None, _MAX_SLICE_BOUND, sym_env)
        step = _resolve_int(args[4], sym_env) if len(args) > 4 else 1
        return ([args[0]], ([dim, start, end, step], [], False, None))

    if op_name == "aten.slice_scatter.default":
        dim = _resolve_int(args[2], sym_env) if len(args) > 2 else 0
        start = _clamp_slice_int(args[3] if len(args) > 3 else 0, 0, sym_env)
        end = _clamp_slice_int(args[4] if len(args) > 4 else None, _MAX_SLICE_BOUND, sym_env)
        step = _resolve_int(args[5], sym_env) if len(args) > 5 else 1
        return ([args[0], args[1]], ([dim, start, end, step], [], False, None))

    if op_name == "aten.cat.default":
        tensors = list(args[0])
        dim = _resolve_int(args[1], sym_env) if len(args) > 1 else 0
        return (tensors, ([dim], [], False, None))

    if op_name == "aten.constant_pad_nd.default":
        pad = [_resolve_int(p, sym_env) for p in args[1]]
        val = _resolve_float(args[2], sym_env) if len(args) > 2 else 0.0
        return ([args[0]], (pad, [val], False, None))

    # --- Reduction ops ---
    if op_name in ("aten.sum.dim_IntList", "aten.mean.dim", "aten.amax.default"):
        raw_dims = args[1] if len(args) > 1 else None
        if raw_dims is None:
            dims = []
        elif isinstance(raw_dims, (list, tuple)):
            dims = [int(d) for d in raw_dims]
        else:
            dims = [int(raw_dims)]
        keepdim = bool(args[2]) if len(args) > 2 else bool(kwargs.get("keepdim", False))
        requested_dtype = kwargs.get("dtype", args[3] if len(args) > 3 else None)
        dtype_name = _dtype_to_name(requested_dtype)
        return ([args[0]], (dims, [], keepdim, dtype_name))

    if op_name in ("aten.any.dim", "aten.cumsum.default"):
        dim = int(args[1]) if len(args) > 1 else 0
        keepdim = bool(args[2]) if len(args) > 2 else bool(kwargs.get("keepdim", False))
        dtype_name = _dtype_to_name(kwargs.get("dtype", None)) if op_name == "aten.cumsum.default" else None
        return ([args[0]], ([dim], [], keepdim, dtype_name))

    # --- Indexing / embedding / gather / scatter ops ---
    if op_name == "aten.embedding.default":
        return ([args[0], args[1]], _empty_attrs())

    if op_name == "aten.gather.default":
        dim = int(args[1])
        return ([args[0], args[2]], ([dim], [], False, None))

    if op_name == "aten.scatter.value":
        dim = int(args[1])
        val = float(args[3])
        return ([args[0], args[2]], ([dim], [val], False, None))

    if op_name == "aten.index_select.default":
        dim = int(args[1])
        return ([args[0], args[2]], ([dim], [], False, None))

    if op_name == "aten.index.Tensor":
        if any(idx is None for idx in args[1]):
            raise NotImplementedError("CubeCL only supports leading, contiguous index tensors")
        indices_list = list(args[1])
        if not indices_list or len(indices_list) > 2:
            raise NotImplementedError(
                f"Operator '{op_name}' supports 1 or 2 index tensors, got {args[1]!r}"
            )
        return ([args[0], *indices_list], _empty_attrs())

    if op_name == "aten.index_put.default":
        if any(idx is None for idx in args[1]):
            raise NotImplementedError("CubeCL only supports leading, contiguous index tensors")
        indices_list = list(args[1])
        if not isinstance(args[1], (list, tuple)) or not (1 <= len(indices_list) <= 2):
            raise NotImplementedError(
                f"Operator '{op_name}' currently supports 1 or 2 index tensors, got {args[1]!r}"
            )
        accumulate = bool(args[3]) if len(args) > 3 else bool(kwargs.get("accumulate", False))
        return ([args[0], *indices_list, args[2]], ([], [], accumulate, None))

    # --- Default: pure tensor-only arguments ---
    tensor_args: list[fx.Node] = []
    for arg in args:
        if isinstance(arg, fx.Node):
            tensor_args.append(arg)
        else:
            raise NotImplementedError(
                f"Operator '{op_name}' received non-tensor argument {arg!r}; "
                "no attribute lowering is registered for this operator"
            )
    return (tensor_args, _empty_attrs())


def _tensor_to_payload(tensor: torch.Tensor) -> tuple[bytes, list[int], str]:
    """Serializes a PyTorch tensor into a contiguous host `(bytes, shape, dtype)` tuple."""
    dtype_name = _TORCH_TO_CANONICAL_DTYPE.get(tensor.dtype)
    if dtype_name is None:
        raise NotImplementedError(f"Unsupported PyTorch dtype: {tensor.dtype}")
    if tensor.device.type != "cpu":
        raise NotImplementedError(
            f"CubeCL expects CPU-hosted PyTorch inputs, got {tensor.device}"
        )

    cpu_contig = tensor.detach().contiguous()
    if tensor.dtype == torch.bfloat16:
        raw_bytes = cpu_contig.view(torch.uint16).numpy().tobytes()
    else:
        raw_bytes = cpu_contig.numpy().tobytes()
    return (raw_bytes, list(cpu_contig.shape), dtype_name)


def _payload_to_tensor(raw_bytes: bytes, shape: Sequence[int], dtype_name: str) -> torch.Tensor:
    """Reconstructs a contiguous CPU PyTorch tensor from a Rust output payload."""
    torch_dtype = _CANONICAL_TO_TORCH_DTYPE.get(dtype_name)
    if torch_dtype is None:
        raise NotImplementedError(f"Unsupported output dtype returned by Rust: {dtype_name!r}")

    if len(raw_bytes) == 0:
        return torch.empty(tuple(shape), dtype=torch_dtype)

    if torch_dtype == torch.bfloat16:
        arr = np.frombuffer(bytearray(raw_bytes), dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(tuple(shape))

    if torch_dtype == torch.bool:
        arr = np.frombuffer(bytearray(raw_bytes), dtype=np.bool_).copy()
        return torch.from_numpy(arr).reshape(tuple(shape))

    return torch.frombuffer(bytearray(raw_bytes), dtype=torch_dtype).reshape(tuple(shape))


def _find_rms_norm_fusions(
    gm: fx.GraphModule,
) -> tuple[dict[fx.Node, tuple[fx.Node, float]], set[fx.Node]]:
    """Detects 5-op `F.rms_norm` chains (`mul(x, rsqrt(add(mean(pow(x, 2)), eps)))`)."""
    fused_map: dict[fx.Node, tuple[fx.Node, float]] = {}
    skip_nodes: set[fx.Node] = set()
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        try:
            if canonicalize_target(n.target) != "aten.mul.Tensor" or len(n.args) != 2:
                continue
        except NotImplementedError:
            continue
        a0, a1 = n.args
        if not (isinstance(a0, fx.Node) and isinstance(a1, fx.Node)):
            continue
        x_node, rsqrt_node = (a0, a1)
        if rsqrt_node.op != "call_function" or getattr(rsqrt_node.target, "_schema", None) is None:
            x_node, rsqrt_node = (a1, a0)
        try:
            if canonicalize_target(rsqrt_node.target) != "aten.rsqrt.default":
                continue
            add_node = rsqrt_node.args[0]
            if not isinstance(add_node, fx.Node) or canonicalize_target(add_node.target) != "aten.add.Scalar":
                continue
            mean_node, eps_val = add_node.args[0], float(add_node.args[1])
            if not isinstance(mean_node, fx.Node) or canonicalize_target(mean_node.target) != "aten.mean.dim":
                continue
            x_val = x_node.meta.get("val", x_node.meta.get("example_value"))
            raw_dims = mean_node.args[1]
            dims = list(raw_dims) if isinstance(raw_dims, (list, tuple)) else [raw_dims]
            keepdim = bool(mean_node.args[2]) if len(mean_node.args) > 2 else False
            if not isinstance(x_val, torch.Tensor) or not keepdim:
                continue
            axes = {int(d) + x_val.ndim if int(d) < 0 else int(d) for d in dims}
            if axes != {x_val.ndim - 1}:
                continue
            pow_node = mean_node.args[0]
            if not isinstance(pow_node, fx.Node) or canonicalize_target(pow_node.target) != "aten.pow.Tensor_Scalar":
                continue
            if pow_node.args[0] is not x_node or float(pow_node.args[1]) != 2.0:
                continue
            if (
                len(pow_node.users) == 1
                and len(mean_node.users) == 1
                and len(add_node.users) == 1
                and len(rsqrt_node.users) == 1
            ):
                fused_map[n] = (x_node, eps_val)
                skip_nodes.update((pow_node, mean_node, add_node, rsqrt_node))
        except (NotImplementedError, IndexError, TypeError, ValueError):
            continue
    return fused_map, skip_nodes


def _is_single_use_mm_rhs_transpose(op_name: str, node: fx.Node) -> bool:
    """Returns True if `node` is a 2-D transpose whose sole consumer is `aten.mm.default` RHS."""
    if not (
        op_name == "aten.t.default"
        or (op_name == "aten.permute.default" and list(node.args[1]) == [1, 0])
    ):
        return False
    if len(node.users) != 1:
        return False
    only_user = next(iter(node.users))
    return (
        only_user.op == "call_function"
        and canonicalize_target(only_user.target) == "aten.mm.default"
        and len(only_user.args) == 2
        and only_user.args[1] is node
    )


class CubeCLCompiler:
    """Compiles PyTorch FX `GraphModule`s into executable Rust `CompiledPlan` callables.

    Maintains a single lazily initialized Rust `CubeEngine` per backend name so compiled
    subgraphs share the same CubeCL device client and compiled shader cache.
    """

    def __init__(self, backend: str = "auto") -> None:
        self._backend = backend
        self._engine: _cubecl_torch.CubeEngine | None = None
        self._supported_ops: frozenset[str] = frozenset(_cubecl_torch.supported_ops())
        # Version-checked GPU cache for persistent tensors (weights & buffers):
        # maps (data_ptr, shape, dtype) -> (weakref_to_tensor, tensor_version, DeviceTensor).
        self._device_cache: dict[
            tuple[int, tuple[int, ...], torch.dtype],
            tuple[weakref.ref[torch.Tensor], int, _cubecl_torch.DeviceTensor],
        ] = {}

    def _prepare_runtime_input(self, tensor: Any) -> Any:
        """Returns a cached GPU `DeviceTensor` for large static tensors, or a raw host payload."""
        if not isinstance(tensor, torch.Tensor):
            # SymInt / SymFloat scalar placeholders passed by TorchDynamo under dynamic shapes.
            dtype = torch.int64 if isinstance(tensor, int) else torch.float32
            tensor = torch.tensor(tensor, dtype=dtype)
        # Cache tensors >= 256 elements (covers weights, biases, embeddings, RoPE buffers)
        # while keeping tiny dynamic tensors fast without cache churn.
        if tensor.numel() >= 256:
            key = (tensor.data_ptr(), tuple(tensor.shape), tensor.dtype)
            entry = self._device_cache.get(key)
            if entry is not None:
                ref, version, dev_tensor = entry
                if ref() is tensor and version == tensor._version:
                    return dev_tensor
            # Evict stale/dead entries if cache grows large.
            if len(self._device_cache) >= 512:
                self._device_cache = {
                    k: v for k, v in self._device_cache.items() if v[0]() is not None
                }
                while len(self._device_cache) >= 512:
                    self._device_cache.pop(next(iter(self._device_cache)))
            raw_bytes, shape, dtype_name = _tensor_to_payload(tensor)
            dev_tensor = self.engine.upload_tensor(raw_bytes, shape, dtype_name)
            try:
                ref = weakref.ref(tensor)
                self._device_cache[key] = (ref, tensor._version, dev_tensor)
            except TypeError:
                pass
            return dev_tensor
        return _tensor_to_payload(tensor)

    @property
    def engine(self) -> _cubecl_torch.CubeEngine:
        """Returns the lazily initialized Rust `CubeEngine` instance."""
        if self._engine is None:
            self._engine = _cubecl_torch.CubeEngine(self._backend)
        return self._engine

    def _lower_plan(
        self,
        gm: fx.GraphModule,
        rms_fused_map: dict[fx.Node, tuple[fx.Node, float]],
        rms_skip_nodes: set[fx.Node],
        sym_nodes: set[fx.Node],
        sym_env: dict[fx.Node, Any],
    ) -> tuple[Any, list[int | None], bool]:
        """Lowers `gm` with concrete `sym_env` values into a Rust `CompiledPlan`."""
        node_to_slot: dict[fx.Node, int] = {}
        tuple_node_to_slots: dict[fx.Node, list[int]] = {}
        # Track single-use 2-D transposes (`permute(w, [1, 0])` or `t(w)`) so `mm(x, w.T)`
        # fuses directly into `aten.mm_nt.default(x, w)` without materializing `w.T`.
        deferred_transpose_src: dict[fx.Node, fx.Node] = {}
        next_slot = 0
        num_inputs = 0
        lowered_nodes: list[tuple[str, list[int], int, OpAttrsTuple]] = []
        output_slots: list[int] = []
        output_layout: list[int | None] = []
        returns_single = False

        def lower_cast(arg: fx.Node, dtype: torch.dtype) -> int:
            nonlocal next_slot
            slot = node_to_slot[arg]
            if _result_dtype(arg) == dtype:
                return slot
            cast_slot = next_slot
            next_slot += 1
            lowered_nodes.append(
                (
                    "aten._to_copy.default",
                    [slot],
                    cast_slot,
                    ([], [], False, _dtype_to_name(dtype)),
                )
            )
            return cast_slot

        for node in gm.graph.nodes:
            if node in rms_skip_nodes or node in sym_nodes:
                continue
            if node.op == "placeholder":
                node_to_slot[node] = next_slot
                next_slot += 1
                num_inputs += 1
            elif node.op == "call_function":
                if node in rms_fused_map:
                    x_node, eps_val = rms_fused_map[node]
                    out_slot = next_slot
                    next_slot += 1
                    node_to_slot[node] = out_slot
                    lowered_nodes.append(
                        ("aten.rms_norm.default", [node_to_slot[x_node]], out_slot, ([], [eps_val], False, None))
                    )
                    continue

                if node.target is operator.getitem:
                    parent, idx = node.args
                    if parent in tuple_node_to_slots:
                        index = _resolve_int(idx, sym_env)
                        slots = tuple_node_to_slots[parent]
                        if index >= len(slots):
                            raise NotImplementedError(
                                f"Tuple result {index} of {parent.target!r} is not supported"
                            )
                        node_to_slot[node] = slots[index]
                        continue
                    raise NotImplementedError(f"Unsupported getitem on {parent!r}[{idx!r}]")

                op_name = canonicalize_target(node.target)

                # Lower fused FlashAttention forward & backward custom ops directly to Rust.
                if op_name in _SDPA_CUSTOM_OP_MAP:
                    rust_op, n_tensors = _SDPA_CUSTOM_OP_MAP[op_name]
                    in_slots = [node_to_slot[node.args[i]] for i in range(n_tensors)]
                    is_causal = bool(node.args[n_tensors])
                    raw_scale = _resolve_val(node.args[n_tensors + 1], sym_env)
                    floats = [] if raw_scale is None else [float(raw_scale)]
                    out_slot = next_slot
                    next_slot += 1
                    node_to_slot[node] = out_slot
                    lowered_nodes.append(
                        (rust_op, in_slots, out_slot, ([], floats, is_causal, None))
                    )
                    continue

                # Lower fused inference FlashAttention directly to `aten.sdpa_causal.default`.
                if op_name == "aten._scaled_dot_product_flash_attention_for_cpu.default":
                    dropout_p = node.args[3] if len(node.args) > 3 else 0.0
                    if float(dropout_p) != 0.0:
                        raise NotImplementedError("CubeCL flash attention requires dropout_p=0")
                    q_slot = node_to_slot[node.args[0]]
                    k_slot = node_to_slot[node.args[1]]
                    v_slot = node_to_slot[node.args[2]]
                    is_causal = bool(node.args[4]) if len(node.args) > 4 else False
                    scale = node.kwargs.get("scale", None)
                    floats = [_resolve_float(scale, sym_env)] if scale is not None else []
                    out_slot = next_slot
                    next_slot += 1
                    lowered_nodes.append(
                        (
                            "aten.sdpa_causal.default",
                            [q_slot, k_slot, v_slot],
                            out_slot,
                            ([], floats, is_causal, None),
                        )
                    )
                    tuple_node_to_slots[node] = [out_slot]
                    continue

                # Defer 2-D transpose if its ONLY consumer is `aten.mm.default` as RHS.
                if _is_single_use_mm_rhs_transpose(op_name, node):
                    deferred_transpose_src[node] = node.args[0]
                    continue

                # Fuse `aten.mm.default(lhs, deferred_transpose(rhs))` -> `aten.mm_nt.default(lhs, rhs)`.
                if op_name == "aten.mm.default" and node.args[1] in deferred_transpose_src:
                    lhs_slot = node_to_slot[node.args[0]]
                    rhs_orig_slot = node_to_slot[deferred_transpose_src[node.args[1]]]
                    out_slot = next_slot
                    next_slot += 1
                    node_to_slot[node] = out_slot
                    lowered_nodes.append(
                        ("aten.mm_nt.default", [lhs_slot, rhs_orig_slot], out_slot, _empty_attrs())
                    )
                    continue
                if op_name == "aten.split_with_sizes.default":
                    src_slot = node_to_slot[node.args[0]]
                    sizes = [_resolve_int(s, sym_env) for s in node.args[1]]
                    dim = _resolve_int(node.args[2], sym_env) if len(node.args) > 2 else 0
                    part_slots: list[int] = []
                    offset = 0
                    for sz in sizes:
                        p_slot = next_slot
                        next_slot += 1
                        lowered_nodes.append(
                            (
                                "aten.slice.Tensor",
                                [src_slot],
                                p_slot,
                                ([dim, offset, offset + sz, 1], [], False, None),
                            )
                        )
                        part_slots.append(p_slot)
                        offset += sz
                    tuple_node_to_slots[node] = part_slots
                    continue
                if op_name in _PASSTHROUGH_OPS:
                    if not node.args or not isinstance(node.args[0], fx.Node):
                        raise NotImplementedError(
                            f"Passthrough op '{op_name}' expected a tensor node input"
                        )
                    node_to_slot[node] = node_to_slot[node.args[0]]
                    continue

                # Promote mixed (Tensor, scalar/SymInt) or (scalar/SymInt, Tensor) calls on `.Tensor` ops.
                if (
                    op_name
                    in (
                        "aten.add.Tensor",
                        "aten.sub.Tensor",
                        "aten.mul.Tensor",
                        "aten.div.Tensor",
                    )
                    and len(node.args) == 2
                ):
                    a0, a1 = node.args
                    a0_is_tensor = isinstance(a0, fx.Node) and a0 not in sym_nodes
                    a1_is_tensor = isinstance(a1, fx.Node) and a1 not in sym_nodes
                    if a0_is_tensor and not a1_is_tensor:
                        alpha = node.kwargs.get("alpha", 1)
                        scalar_val = _resolve_val(a1, sym_env) * alpha
                        scalar_op = op_name.replace(".Tensor", ".Scalar")
                        int_list = [int(scalar_val)] if isinstance(scalar_val, (int, bool)) else []
                        result_dtype = _result_dtype(node)
                        input_slot = lower_cast(a0, result_dtype) if result_dtype is not None else node_to_slot[a0]
                        out_slot = next_slot
                        next_slot += 1
                        node_to_slot[node] = out_slot
                        lowered_nodes.append(
                            (scalar_op, [input_slot], out_slot, (int_list, [float(scalar_val)], False, None))
                        )
                        continue
                    if not a0_is_tensor and a1_is_tensor:
                        alpha = node.kwargs.get("alpha", 1)
                        scalar_val = _resolve_val(a0, sym_env) * alpha
                        result_dtype = _result_dtype(node) or torch.float32
                        scalar_slot = next_slot
                        next_slot += 1
                        lowered_nodes.append(
                            (
                                "aten.scalar_tensor.default",
                                [],
                                scalar_slot,
                                ([], [float(scalar_val)], False, _dtype_to_name(result_dtype)),
                            )
                        )
                        input_slot = lower_cast(a1, result_dtype)
                        out_slot = next_slot
                        next_slot += 1
                        node_to_slot[node] = out_slot
                        lowered_nodes.append(
                            (op_name, [scalar_slot, input_slot], out_slot, _empty_attrs())
                        )
                        continue

                # Lower `aten.select.int(x, dim, idx)` -> `slice(dim, idx, idx+1, 1)` + `squeeze(dim)`.
                if op_name == "aten.select.int":
                    src_slot = node_to_slot[node.args[0]]
                    dim = _resolve_int(node.args[1], sym_env)
                    idx = _resolve_int(node.args[2], sym_env)
                    end = _MAX_SLICE_BOUND if idx == -1 else idx + 1
                    sliced_slot = next_slot
                    next_slot += 1
                    lowered_nodes.append(
                        ("aten.slice.Tensor", [src_slot], sliced_slot, ([dim, idx, end, 1], [], False, None))
                    )
                    out_slot = next_slot
                    next_slot += 1
                    node_to_slot[node] = out_slot
                    lowered_nodes.append(
                        ("aten.squeeze.dims", [sliced_slot], out_slot, ([dim], [], False, None))
                    )
                    continue

                # Lower `aten.select_scatter.default(base, src, dim, idx)` -> `unsqueeze(src, dim)` + `slice_scatter`.
                if op_name == "aten.select_scatter.default":
                    base_slot = node_to_slot[node.args[0]]
                    src_slot = node_to_slot[node.args[1]]
                    dim = _resolve_int(node.args[2], sym_env)
                    idx = _resolve_int(node.args[3], sym_env)
                    end = _MAX_SLICE_BOUND if idx == -1 else idx + 1
                    unsq_slot = next_slot
                    next_slot += 1
                    lowered_nodes.append(
                        ("aten.unsqueeze.default", [src_slot], unsq_slot, ([dim], [], False, None))
                    )
                    out_slot = next_slot
                    next_slot += 1
                    node_to_slot[node] = out_slot
                    lowered_nodes.append(
                        (
                            "aten.slice_scatter.default",
                            [base_slot, unsq_slot],
                            out_slot,
                            ([dim, idx, end, 1], [], False, None),
                        )
                    )
                    continue

                if op_name not in self._supported_ops:
                    raise NotImplementedError(
                        f"ATen operator '{op_name}' is not supported by cubecl-torch. "
                        f"Supported ops: {sorted(self._supported_ops)}"
                    )

                tensor_args, attrs = _lower_op_args(op_name, node, sym_env)
                binary_ops = {
                    "aten.add.Tensor",
                    "aten.sub.Tensor",
                    "aten.mul.Tensor",
                    "aten.div.Tensor",
                }
                compare_ops = {
                    "aten.eq.Tensor",
                    "aten.ne.Tensor",
                    "aten.lt.Tensor",
                    "aten.le.Tensor",
                    "aten.gt.Tensor",
                    "aten.ge.Tensor",
                }
                scalar_ops = {
                    "aten.add.Scalar",
                    "aten.sub.Scalar",
                    "aten.mul.Scalar",
                    "aten.div.Scalar",
                    "aten.pow.Tensor_Scalar",
                    "aten.bitwise_and.Scalar",
                    "aten.fmod.Scalar",
                    "aten.clamp.default",
                }
                scalar_compare_ops = {
                    "aten.eq.Scalar",
                    "aten.ne.Scalar",
                    "aten.lt.Scalar",
                    "aten.le.Scalar",
                    "aten.gt.Scalar",
                    "aten.ge.Scalar",
                }
                input_slots = [node_to_slot[arg] for arg in tensor_args]
                arg_dtypes = [_result_dtype(arg) for arg in tensor_args]
                if op_name in binary_ops | compare_ops and all(arg_dtypes):
                    common_dtype = torch.promote_types(arg_dtypes[0], arg_dtypes[1])
                    if op_name == "aten.div.Tensor":
                        common_dtype = _result_dtype(node) or common_dtype
                    input_slots = [
                        lower_cast(arg, common_dtype) for arg in tensor_args
                    ]
                elif op_name in scalar_ops and arg_dtypes[0] is not None:
                    result_dtype = _result_dtype(node)
                    if result_dtype is not None:
                        input_slots = [lower_cast(tensor_args[0], result_dtype)]
                elif op_name in scalar_compare_ops and arg_dtypes[0] is not None:
                    if not arg_dtypes[0].is_floating_point and not attrs[0]:
                        input_slots = [lower_cast(tensor_args[0], torch.float32)]
                elif op_name in ("aten.sum.dim_IntList", "aten.mean.dim", "aten.cumsum.default") and attrs[3]:
                    input_slots = [
                        lower_cast(tensor_args[0], _CANONICAL_TO_TORCH_DTYPE[attrs[3]])
                    ]
                elif op_name == "aten.where.self" and all(arg_dtypes):
                    branch_dtype = torch.promote_types(arg_dtypes[1], arg_dtypes[2])
                    input_slots = [
                        input_slots[0],
                        lower_cast(tensor_args[1], branch_dtype),
                        lower_cast(tensor_args[2], branch_dtype),
                    ]
                out_slot = next_slot
                next_slot += 1
                node_to_slot[node] = out_slot
                lowered_nodes.append((op_name, input_slots, out_slot, attrs))
            elif node.op == "output":
                raw_out = node.args[0]
                if isinstance(raw_out, fx.Node):
                    returns_single = True
                    output_slots = [node_to_slot[raw_out]]
                    output_layout = [0]
                elif isinstance(raw_out, (tuple, list)):
                    returns_single = False
                    for item in raw_out:
                        if item is None:
                            output_layout.append(None)
                        elif isinstance(item, fx.Node):
                            output_layout.append(len(output_slots))
                            output_slots.append(node_to_slot[item])
                        else:
                            raise ValueError(f"Unsupported FX output item: {item!r}")
                else:
                    raise ValueError(f"Unsupported FX output payload: {raw_out!r}")
            else:
                raise NotImplementedError(
                    f"Unsupported FX node kind '{node.op}' (target={node.target!r})"
                )

        if not output_slots and not output_layout:
            raise ValueError("FX graph produced no output slots")

        compiled_plan = self.engine.compile_plan(
            num_inputs,
            next_slot,
            lowered_nodes,
            output_slots,
        )
        return compiled_plan, output_layout, returns_single

    def compile_fx(
        self,
        gm: fx.GraphModule,
        example_inputs: list[torch.Tensor],
    ) -> Callable[..., Any]:
        """Lowers an ATen FX `GraphModule` into a Rust `CompiledPlan` callable.

        Supports both static graphs (single plan compiled up front) and `dynamic=True`
        symbolic-shape graphs (SymInt expressions evaluated at runtime with per-shape plan
        caching and zero TorchDynamo recompiles).
        """
        rms_fused_map, rms_skip_nodes = _find_rms_norm_fusions(gm)

        # Identify symbolic scalar placeholders and SymInt/SymFloat expression nodes.
        placeholder_index: dict[fx.Node, int] = {}
        sym_nodes: set[fx.Node] = set()
        sym_eval_steps: list[tuple[str, fx.Node, Any]] = []
        tensor_arg_indices: list[int] = []
        p_idx = 0
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                placeholder_index[node] = p_idx
                ex_val = example_inputs[p_idx] if p_idx < len(example_inputs) else None
                meta_val = node.meta.get("val", node.meta.get("example_value"))
                if _is_sym_val(ex_val) or _is_sym_val(meta_val):
                    sym_nodes.add(node)
                    sym_eval_steps.append(("placeholder", node, p_idx))
                else:
                    tensor_arg_indices.append(p_idx)
                p_idx += 1
            elif node.op == "call_function":
                meta_val = node.meta.get("val", node.meta.get("example_value"))
                if node.target is torch.ops.aten.sym_size.int:
                    sym_nodes.add(node)
                    sym_eval_steps.append(
                        ("sym_size", node, (placeholder_index[node.args[0]], int(node.args[1])))
                    )
                elif node.target is torch.ops.aten.sym_numel.default:
                    sym_nodes.add(node)
                    sym_eval_steps.append(("sym_numel", node, placeholder_index[node.args[0]]))
                elif _is_sym_val(meta_val) or (
                    sym_nodes
                    and node.args
                    and all(
                        (isinstance(a, fx.Node) and a in sym_nodes)
                        or isinstance(a, (int, float, bool))
                        for a in node.args
                    )
                    and not isinstance(node.target, torch._ops.OpOverload)
                ):
                    sym_nodes.add(node)
                    sym_eval_steps.append(("call", node, (node.target, node.args)))

        # Fast path: purely static graph — lower once at compile time.
        if not sym_nodes:
            compiled_plan, output_layout, returns_single = self._lower_plan(
                gm, rms_fused_map, rms_skip_nodes, sym_nodes, {}
            )

            def execute_static(*args: torch.Tensor) -> Any:
                prepared = [self._prepare_runtime_input(arg) for arg in args]
                raw_outputs = compiled_plan.run_cached(prepared)
                tensors = [
                    _payload_to_tensor(raw_bytes, shape, dtype_name)
                    for raw_bytes, shape, dtype_name in raw_outputs
                ]
                if returns_single:
                    return tensors[0]
                return tuple(None if idx is None else tensors[idx] for idx in output_layout)

            return make_boxed_func(execute_static)

        # Dynamic symbolic-shape path: resolve SymInts at runtime and cache per-shape plans.
        sym_order = [step[1] for step in sym_eval_steps]
        plan_cache: dict[tuple[Any, ...], tuple[Any, list[int | None], bool]] = {}

        def execute_dynamic(*args: Any) -> Any:
            sym_env: dict[fx.Node, Any] = {}
            for kind, snode, spec in sym_eval_steps:
                if kind == "placeholder":
                    sym_env[snode] = args[spec]
                elif kind == "sym_size":
                    t_idx, dim = spec
                    sym_env[snode] = args[t_idx].shape[dim]
                elif kind == "sym_numel":
                    sym_env[snode] = args[spec].numel()
                else:
                    fn, fn_args = spec
                    sym_env[snode] = fn(*(_resolve_val(a, sym_env) for a in fn_args))

            sym_key = tuple(sym_env[n] for n in sym_order)
            cached = plan_cache.get(sym_key)
            if cached is None:
                if len(plan_cache) >= 256:
                    plan_cache.pop(next(iter(plan_cache)))
                cached = self._lower_plan(gm, rms_fused_map, rms_skip_nodes, sym_nodes, sym_env)
                plan_cache[sym_key] = cached
            compiled_plan, output_layout, returns_single = cached

            prepared = [self._prepare_runtime_input(args[i]) for i in tensor_arg_indices]
            raw_outputs = compiled_plan.run_cached(prepared)
            tensors = [
                _payload_to_tensor(raw_bytes, shape, dtype_name)
                for raw_bytes, shape, dtype_name in raw_outputs
            ]
            if returns_single:
                return tensors[0]
            return tuple(None if idx is None else tensors[idx] for idx in output_layout)

        return make_boxed_func(execute_dynamic)

    def make_dynamo_backend(self) -> Callable[..., Any]:
        """Wraps `compile_fx` with AOTAutograd and core ATen decompositions."""
        aot_train = aot_autograd(
            fw_compiler=self.compile_fx,
            bw_compiler=self.compile_fx,
            decompositions=_build_decompositions(fuse_sdpa=False),
        )
        aot_infer = aot_autograd(
            fw_compiler=self.compile_fx,
            bw_compiler=self.compile_fx,
            decompositions=_build_decompositions(fuse_sdpa=True),
        )

        def backend(gm: fx.GraphModule, example_inputs: list[torch.Tensor]) -> Callable[..., Any]:
            if not torch.is_grad_enabled():
                return aot_infer(gm, example_inputs)
            _rewrite_sdpa_for_training(gm)
            with sdpa_kernel(SDPBackend.MATH):
                return aot_train(gm, example_inputs)

        return backend
