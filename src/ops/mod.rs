//! Operator kernel trait and central `ATen` operator registry.
//!
//! This module exists to enforce the Open/Closed Principle (adding a new `ATen` operator
//! requires only implementing [`OpKernel`] and registering it in [`OpRegistry`], never
//! modifying the graph executor) and to provide a single source of truth for supported
//! `ATen` operator names.

pub mod attention;
pub mod creation;
pub mod elementwise;
pub mod indexing;
pub mod matmul;
pub mod reduce;
pub mod shape;

use std::{collections::HashMap, sync::Arc};

use crate::{
    error::{CubeTorchError, Result},
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Strongly-typed static attributes attached to a lowered `ATen` [`crate::executor::GraphNode`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OpAttrs {
    /// Integer list attribute (e.g. target shapes, permutations, reduction dims, slice bounds).
    pub ints: Vec<i64>,
    /// Floating-point scalar attributes (e.g. scalar operands, fill values, clamp bounds).
    pub floats: Vec<f64>,
    /// Boolean flag attribute (e.g. `keepdim` for reductions, `accumulate` for `index_put`).
    pub flag: bool,
    /// Optional target [`DType`] (e.g. `_to_copy`, `full`, `full_like`, `arange`, `scalar_tensor`).
    pub dtype: Option<DType>,
}

/// Single-responsibility interface implemented by every `ATen` operator kernel.
///
/// Operators receive device-resident [`CubeTensor`] inputs and dispatch one or more
/// `#[cube]` kernels on the provided [`ComputeRuntime`], returning a newly allocated
/// device-resident [`CubeTensor`] without any host round-trip.
pub trait OpKernel: Send + Sync {
    /// Returns the canonical `ATen` operator name (for example `"aten.add.Tensor"`).
    fn name(&self) -> &'static str;

    /// Executes the operator on `inputs` using `runtime` and `attrs`, returning the device-resident output.
    ///
    /// Implementations must validate arity, dtypes, and shapes before launching kernels.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::InvalidArity`], [`CubeTorchError::UnsupportedDType`],
    /// [`CubeTorchError::ShapeMismatch`], or [`CubeTorchError::RuntimeExecution`] on failure.
    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor>;
}

/// Central lookup table mapping canonical `ATen` operator names to [`OpKernel`] implementations.
///
/// Serves as the single source of truth queried both by the Rust graph executor and by the
/// Python FX graph lowering pass so supported operator sets can never drift out of sync.
#[derive(Clone, Default)]
pub struct OpRegistry {
    /// Map from canonical `ATen` operator identifier to its registered kernel handler.
    kernels: HashMap<&'static str, Arc<dyn OpKernel>>,
}

impl OpRegistry {
    /// Creates an empty [`OpRegistry`] with no registered operators.
    pub fn new() -> Self {
        Self {
            kernels: HashMap::new(),
        }
    }

    /// Creates an [`OpRegistry`] pre-populated with all built-in element-wise and
    /// matrix multiplication `ATen` operators.
    pub fn with_default_ops() -> Self {
        let mut registry = Self::new();
        elementwise::register_elementwise_ops(&mut registry);
        matmul::register_matmul_ops(&mut registry);
        attention::register_attention_ops(&mut registry);
        shape::register_shape_ops(&mut registry);
        creation::register_creation_ops(&mut registry);
        reduce::register_reduce_ops(&mut registry);
        indexing::register_indexing_ops(&mut registry);
        registry
    }

    /// Registers an [`OpKernel`] under its canonical [`OpKernel::name`].
    ///
    /// If an operator with the same name was already registered, it is replaced.
    pub fn register<K: OpKernel + 'static>(&mut self, kernel: K) {
        self.kernels.insert(kernel.name(), Arc::new(kernel));
    }

    /// Looks up the [`OpKernel`] registered for `op_name`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::UnsupportedOp`] if no kernel is registered for `op_name`.
    pub fn get(&self, op_name: &str) -> Result<&Arc<dyn OpKernel>> {
        self.kernels
            .get(op_name)
            .ok_or_else(|| CubeTorchError::UnsupportedOp {
                op: op_name.to_string(),
            })
    }

    /// Returns `true` if `op_name` is registered in this registry.
    pub fn supports(&self, op_name: &str) -> bool {
        self.kernels.contains_key(op_name)
    }

    /// Returns a sorted list of all canonical `ATen` operator names supported by this registry.
    pub fn supported_ops(&self) -> Vec<&'static str> {
        let mut names: Vec<&'static str> = self.kernels.keys().copied().collect();
        names.sort_unstable();
        names
    }
}

/// Validates that `inputs` has exact length `expected` for operator `op`.
///
/// # Errors
///
/// Returns [`CubeTorchError::InvalidArity`] when `inputs.len() != expected`.
pub(crate) fn validate_arity(op: &str, inputs: &[&CubeTensor], expected: usize) -> Result<()> {
    if inputs.len() != expected {
        return Err(CubeTorchError::InvalidArity {
            op: op.to_string(),
            expected,
            actual: inputs.len(),
        });
    }
    Ok(())
}

/// Validates that every input tensor has a floating-point dtype (`F32`, `F16`, or `BF16`)
/// and contiguous storage.
///
/// # Errors
///
/// Returns [`CubeTorchError::UnsupportedDType`] if any input is not a floating-point dtype,
/// or [`CubeTorchError::ShapeMismatch`] if any input is non-contiguous.
pub(crate) fn validate_f32_contiguous(op: &str, inputs: &[&CubeTensor]) -> Result<()> {
    for (idx, tensor) in inputs.iter().enumerate() {
        if !tensor.dtype().is_float() {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} (input #{idx} of '{op}'; expected float32/float16/bfloat16)",
                    tensor.dtype().canonical_name()
                ),
            });
        }
        if !tensor.is_contiguous() {
            return Err(CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: format!("input #{idx} must be contiguous"),
            });
        }
    }
    Ok(())
}

/// Computes the promoted floating-point [`DType`] across `inputs` (preferring `F32` when mixed).
pub(crate) fn promoted_float_dtype(inputs: &[&CubeTensor]) -> DType {
    let first = inputs.first().map_or(DType::F32, |t| t.dtype());
    if inputs.iter().any(|t| t.dtype() != first) {
        DType::F32
    } else {
        first
    }
}

/// Validates that every input tensor has contiguous storage regardless of dtype.
///
/// # Errors
///
/// Returns [`CubeTorchError::ShapeMismatch`] if any input is non-contiguous.
pub(crate) fn validate_contiguous(op: &str, inputs: &[&CubeTensor]) -> Result<()> {
    for (idx, tensor) in inputs.iter().enumerate() {
        if !tensor.is_contiguous() {
            return Err(CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: format!("input #{idx} must be contiguous"),
            });
        }
    }
    Ok(())
}

/// Normalizes a possibly-negative `PyTorch` axis `dim` against tensor rank `rank`.
///
/// # Errors
///
/// Returns [`CubeTorchError::ShapeMismatch`] if `dim` is out of range `[-rank, rank)`.
pub(crate) fn normalize_dim(op: &str, dim: i64, rank: usize) -> Result<usize> {
    let rank_i64 = rank as i64;
    let normalized = if dim < 0 { dim + rank_i64 } else { dim };
    if normalized < 0 || normalized >= rank_i64 {
        return Err(CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!("dimension {dim} out of range for rank {rank}"),
        });
    }
    Ok(normalized as usize)
}

/// Pads a `rank <= 4` shape and stride pair to fixed 4-D arrays (`[1; 4]` dims, `[0; 4]` strides)
/// for zero-allocation scalar-argument GPU kernels.
pub(crate) fn pad_4d_shape_and_strides(shape: &[usize], strides: &[usize]) -> ([u32; 4], [u32; 4]) {
    let rank = shape.len();
    let pad = 4 - rank;
    let mut d = [1u32; 4];
    let mut s = [0u32; 4];
    for i in 0..rank {
        d[pad + i] = shape[i] as u32;
        s[pad + i] = strides[i] as u32;
    }
    (d, s)
}

/// Converts a slice of `usize` values to `Vec<u32>` for GPU metadata buffer upload.
///
/// # Errors
///
/// Returns [`CubeTorchError::ShapeMismatch`] if any value exceeds `u32::MAX`.
pub(crate) fn to_u32_vec(op: &str, values: &[usize]) -> Result<Vec<u32>> {
    values
        .iter()
        .map(|&v| {
            u32::try_from(v).map_err(|_| CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: format!("dimension or stride {v} exceeds u32::MAX"),
            })
        })
        .collect()
}
