"""Public Python API and TorchDynamo backend registration for `torch_cubecl`.

This module exists to expose the `cubecl` backend for `torch.compile(model, backend="cubecl")`
and provide thin inspection helpers backed directly by the Rust `_cubecl_torch` extension.
"""

from __future__ import annotations

from typing import Any, Callable

import torch

from torch_cubecl import _cubecl_torch
from torch_cubecl.compiler import CubeCLCompiler

# Process-wide default compiler targeting the best available CubeCL backend (`"auto"`).
_DEFAULT_COMPILER = CubeCLCompiler(backend="auto")
_DEFAULT_AOT_BACKEND = _DEFAULT_COMPILER.make_dynamo_backend()


@torch._dynamo.register_backend(name="cubecl")
def cubecl_backend(
    gm: torch.fx.GraphModule,
    example_inputs: list[torch.Tensor],
) -> Callable[..., Any]:
    """TorchDynamo backend entry point registered as `torch.compile(..., backend="cubecl")`.

    Args:
        gm: FX `GraphModule` captured by TorchDynamo.
        example_inputs: Representative example input tensors traced by TorchDynamo.

    Returns:
        A compiled callable executing forward (and backward, when training) via CubeCL.
    """
    return _DEFAULT_AOT_BACKEND(gm, example_inputs)


def make_cubecl_backend(backend: str = "auto") -> Callable[..., Any]:
    """Creates a TorchDynamo backend pinned to a specific CubeCL runtime.

    Args:
        backend: CubeCL backend selector (`"auto"`, `"vulkan"`, `"wgpu"`, `"cpu"`,
            `"cuda"`, `"hip"`, `"metal"`).

    Returns:
        A TorchDynamo-compatible backend callable for `torch.compile(..., backend=...)`.
    """
    return CubeCLCompiler(backend=backend).make_dynamo_backend()


def supported_ops() -> list[str]:
    """Returns the sorted list of ATen operator names supported by the Rust `OpRegistry`.

    Returns:
        Sorted list of canonical ATen operator identifiers.
    """
    return list(_cubecl_torch.supported_ops())


def compiled_backends() -> list[str]:
    """Returns the list of CubeCL runtime backends compiled into `_cubecl_torch`.

    Returns:
        List of compiled backend names (for example `["vulkan", "wgpu"]`).
    """
    return list(_cubecl_torch.compiled_backends())


def active_backend_name(backend: str = "auto") -> str:
    """Initializes or queries a CubeCL engine and returns its hardware/runtime name.

    Args:
        backend: CubeCL backend selector (`"auto"`, `"vulkan"`, `"wgpu"`, `"cpu"`, etc.).

    Returns:
        Human-readable runtime and GPU adapter name reported by CubeCL.
    """
    if backend == "auto":
        return _DEFAULT_COMPILER.engine.backend_name()
    return _cubecl_torch.CubeEngine(backend).backend_name()


__all__ = [
    "CubeCLCompiler",
    "active_backend_name",
    "compiled_backends",
    "cubecl_backend",
    "make_cubecl_backend",
    "supported_ops",
]
