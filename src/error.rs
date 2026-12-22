//! Unified error types for `cubecl-torch`.
//!
//! This module exists to provide a single, FFI-agnostic error hierarchy shared across
//! runtime management, tensor storage, operator dispatch, and graph execution without
//! coupling internal Rust components to `PyO3`.

use thiserror::Error;

/// Unified result alias used throughout the `cubecl-torch` crate.
pub type Result<T> = core::result::Result<T, CubeTorchError>;

/// Errors produced by `cubecl-torch` during device initialization, graph validation,
/// tensor transfers, or `CubeCL` kernel execution.
#[derive(Debug, Error)]
pub enum CubeTorchError {
    /// Requested compute backend or device is unavailable on this build or machine.
    #[error("compute device '{backend}' is unavailable: {detail}")]
    DeviceUnavailable {
        /// Canonical name of the requested backend (for example `"vulkan"` or `"cpu"`).
        backend: String,
        /// Diagnostic reason why the backend could not be initialized.
        detail: String,
    },

    /// An FX graph referenced an `ATen` operator not registered in [`crate::ops::OpRegistry`].
    #[error("unsupported ATen operator '{op}'")]
    UnsupportedOp {
        /// Canonical `ATen` operator identifier (for example `"aten.add.Tensor"`).
        op: String,
    },

    /// A tensor or operator requested an unsupported scalar data type.
    #[error("unsupported tensor dtype '{dtype}'")]
    UnsupportedDType {
        /// String representation of the requested dtype.
        dtype: String,
    },

    /// An operator received a different number of input tensors than its contract requires.
    #[error("operator '{op}' expected {expected} inputs, got {actual}")]
    InvalidArity {
        /// Canonical `ATen` operator identifier.
        op: String,
        /// Required number of tensor inputs.
        expected: usize,
        /// Actual number of tensor inputs supplied.
        actual: usize,
    },

    /// Input tensor shapes or strides violate an operator's mathematical preconditions.
    #[error("shape mismatch in operator '{op}': {detail}")]
    ShapeMismatch {
        /// Canonical `ATen` operator identifier.
        op: String,
        /// Human-readable description of the shape incompatibility.
        detail: String,
    },

    /// A lowered execution plan failed structural or slot-liveness validation.
    #[error("invalid execution plan: {detail}")]
    InvalidPlan {
        /// Human-readable description of the structural violation.
        detail: String,
    },

    /// A host byte buffer did not match the expected byte length for its shape and dtype.
    #[error("invalid buffer size: expected {expected_bytes} bytes, got {actual_bytes} bytes")]
    InvalidBufferSize {
        /// Expected byte length (`numel * dtype.size_bytes()`).
        expected_bytes: usize,
        /// Actual byte length supplied by the caller.
        actual_bytes: usize,
    },

    /// A `CubeCL` runtime operation (allocation, synchronization, or readback) failed.
    #[error("CubeCL runtime execution failed: {detail}")]
    RuntimeExecution {
        /// Underlying `CubeCL` runtime error message.
        detail: String,
    },
}
