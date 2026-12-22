//! Device-resident tensor handle wrapper, dtype registry, and shape/stride helpers.
//!
//! This module exists to provide a single source of truth for tensor metadata ([`DType`],
//! shape, strides, broadcasting) and CPU<->GPU transfers via [`CubeTensor`] and the
//! [`TensorStorage`] interface.

use cubecl::server::Handle;

use crate::{
    error::{CubeTorchError, Result},
    runtime::ComputeRuntime,
};

/// Single source of truth for scalar element types supported at the `cubecl-torch` boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE 754 floating-point (`torch.float32`).
    F32,
    /// 16-bit IEEE 754 floating-point (`torch.float16`).
    F16,
    /// 16-bit brain floating-point (`torch.bfloat16`).
    BF16,
    /// 32-bit signed integer (`torch.int32`).
    I32,
    /// 64-bit signed integer (`torch.int64`, stored on device as 32-bit `i32` for portable SPIR-V).
    I64,
    /// Boolean (`torch.bool`, stored on device as 32-bit `u32` `0`/`1` for portable SPIR-V).
    Bool,
}

impl DType {
    /// Parses a `PyTorch` or shorthand dtype string into a [`DType`].
    ///
    /// Accepts both PyTorch-prefixed names (e.g. `"torch.float32"`) and short names
    /// (e.g. `"float32"`, `"f32"`).
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::UnsupportedDType`] if `name` is not recognized.
    pub fn parse(name: &str) -> Result<Self> {
        let normalized = name
            .trim()
            .strip_prefix("torch.")
            .unwrap_or(name.trim())
            .to_ascii_lowercase();
        match normalized.as_str() {
            "float32" | "float" | "f32" => Ok(Self::F32),
            "float16" | "half" | "f16" => Ok(Self::F16),
            "bfloat16" | "bf16" => Ok(Self::BF16),
            "int32" | "int" | "i32" => Ok(Self::I32),
            "int64" | "long" | "i64" => Ok(Self::I64),
            "bool" => Ok(Self::Bool),
            _ => Err(CubeTorchError::UnsupportedDType {
                dtype: name.to_string(),
            }),
        }
    }

    /// Returns the canonical PyTorch-compatible dtype name (without the `torch.` prefix).
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::F32 => "float32",
            Self::F16 => "float16",
            Self::BF16 => "bfloat16",
            Self::I32 => "int32",
            Self::I64 => "int64",
            Self::Bool => "bool",
        }
    }

    /// Returns the host-side byte width of a single element of this dtype (matching PyTorch/NumPy).
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::I64 => 8,
            Self::Bool => 1,
        }
    }

    /// Returns `true` if this dtype is a floating-point type (`F32`, `F16`, or `BF16`).
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::BF16)
    }

    /// Returns the device-side byte width of a single element in `CubeCL` storage buffers.
    ///
    /// All dtypes are stored as 4-byte aligned 32-bit words (`f32` for floats, `i32` for ints,
    /// `u32` for bool) on device so every kernel is portable across Vulkan/SPIR-V and WebGPU
    /// without requiring optional 16-bit/64-bit shader storage extensions.
    pub const fn device_size_bytes(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::I32 | Self::I64 | Self::Bool => 4,
        }
    }
}

/// Focused read-only interface for device-resident tensor storage and layout metadata.
///
/// Separated from [`crate::ops::OpKernel`] and [`crate::executor::GraphExecutor`] per the
/// Interface Segregation Principle so operators only inspect the storage properties they need.
pub trait TensorStorage {
    /// Returns the underlying `CubeCL` device memory [`Handle`].
    fn handle(&self) -> &Handle;

    /// Returns the logical tensor dimensions.
    fn shape(&self) -> &[usize];

    /// Returns the element strides corresponding to [`TensorStorage::shape`].
    fn strides(&self) -> &[usize];

    /// Returns the scalar element type of the buffer.
    fn dtype(&self) -> DType;

    /// Returns the total number of logical elements in the tensor.
    fn numel(&self) -> usize;

    /// Returns `true` when the tensor's strides match standard row-major C-contiguous layout.
    fn is_contiguous(&self) -> bool;
}

/// Device-resident tensor backed by a `CubeCL` [`Handle`] with validated shape and stride metadata.
///
/// Intermediate tensors produced during graph execution stay entirely on the compute device
/// as `CubeTensor` instances; host transfers only occur at explicit graph boundaries via
/// [`CubeTensor::from_host_bytes`] and [`CubeTensor::to_host_bytes`].
#[derive(Debug, Clone)]
pub struct CubeTensor {
    /// Reference-counted `CubeCL` device buffer handle.
    handle: Handle,
    /// Logical dimensions of the tensor (empty slice represents a 0-D scalar).
    shape: Vec<usize>,
    /// Element strides along each dimension.
    strides: Vec<usize>,
    /// Scalar data type of elements stored in `handle`.
    dtype: DType,
    /// Cached total number of elements (`shape.iter().product()`).
    numel: usize,
}

impl CubeTensor {
    /// Computes standard row-major (C-contiguous) element strides for `shape`.
    pub fn compute_contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1usize; shape.len()];
        let mut running = 1usize;
        for idx in (0..shape.len()).rev() {
            strides[idx] = running;
            running = running.saturating_mul(shape[idx]);
        }
        strides
    }

    /// Validates that `shape`'s element count does not overflow `usize` and returns `numel`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::ShapeMismatch`] if multiplying dimensions overflows `usize`.
    pub fn checked_numel(shape: &[usize]) -> Result<usize> {
        shape.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim)
                .ok_or_else(|| CubeTorchError::ShapeMismatch {
                    op: "tensor".to_string(),
                    detail: format!("shape {shape:?} overflows usize element count"),
                })
        })
    }

    /// Computes the NumPy/PyTorch broadcast output shape for two input shapes.
    ///
    /// Dimensions are aligned from the trailing axis; two dimensions are compatible when
    /// they are equal or one of them is `1`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::ShapeMismatch`] if any aligned dimensions are incompatible.
    pub fn broadcast_shape(op: &str, lhs: &[usize], rhs: &[usize]) -> Result<Vec<usize>> {
        let out_rank = lhs.len().max(rhs.len());
        let mut out = vec![0usize; out_rank];

        for i in 0..out_rank {
            let l_dim = if i < out_rank - lhs.len() {
                1
            } else {
                lhs[i - (out_rank - lhs.len())]
            };
            let r_dim = if i < out_rank - rhs.len() {
                1
            } else {
                rhs[i - (out_rank - rhs.len())]
            };

            if l_dim == r_dim {
                out[i] = l_dim;
            } else if l_dim == 1 {
                out[i] = r_dim;
            } else if r_dim == 1 {
                out[i] = l_dim;
            } else {
                return Err(CubeTorchError::ShapeMismatch {
                    op: op.to_string(),
                    detail: format!("cannot broadcast shapes {lhs:?} and {rhs:?}"),
                });
            }
        }
        Ok(out)
    }

    /// Computes broadcast-aligned element strides for `src_shape` / `src_strides` when viewed
    /// over `target_shape`.
    ///
    /// Leading dimensions absent from `src_shape` and dimensions of size `1` receive stride `0`
    /// so element-wise kernels can index broadcasted operands uniformly without copying data.
    pub fn broadcast_strides(
        src_shape: &[usize],
        src_strides: &[usize],
        target_shape: &[usize],
    ) -> Vec<usize> {
        let target_rank = target_shape.len();
        let src_rank = src_shape.len();
        let offset = target_rank - src_rank;
        let mut aligned = vec![0usize; target_rank];

        for i in 0..src_rank {
            if src_shape[i] == target_shape[offset + i] {
                aligned[offset + i] = src_strides[i];
            } else {
                // Broadcast axis (`src_shape[i] == 1`) has stride 0.
                aligned[offset + i] = 0;
            }
        }
        aligned
    }

    /// Allocates an uninitialized contiguous tensor of `shape` and `dtype` on `runtime`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::ShapeMismatch`] if the shape's element or byte count overflows.
    pub fn empty(runtime: &dyn ComputeRuntime, shape: Vec<usize>, dtype: DType) -> Result<Self> {
        let numel = Self::checked_numel(&shape)?;
        let byte_len = numel
            .checked_mul(dtype.device_size_bytes())
            .ok_or_else(|| CubeTorchError::ShapeMismatch {
                op: "empty".to_string(),
                detail: format!("byte size for shape {shape:?} and {dtype:?} overflows usize"),
            })?;
        let strides = Self::compute_contiguous_strides(&shape);
        let handle = runtime.alloc_empty(byte_len);
        Ok(Self {
            handle,
            shape,
            strides,
            dtype,
            numel,
        })
    }

    /// Returns a zero-copy reshaped view of a contiguous tensor with the same total `numel`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::ShapeMismatch`] if this tensor is non-contiguous or if
    /// `new_shape`'s element count differs from `self.numel`.
    pub fn reshape_view(&self, new_shape: Vec<usize>) -> Result<Self> {
        if !self.is_contiguous() {
            return Err(CubeTorchError::ShapeMismatch {
                op: "view".to_string(),
                detail: "cannot zero-copy reshape a non-contiguous tensor".to_string(),
            });
        }
        let new_numel = Self::checked_numel(&new_shape)?;
        if new_numel != self.numel {
            return Err(CubeTorchError::ShapeMismatch {
                op: "view".to_string(),
                detail: format!(
                    "cannot reshape tensor of {} elements from {:?} to {:?} ({} elements)",
                    self.numel, self.shape, new_shape, new_numel
                ),
            });
        }
        let strides = Self::compute_contiguous_strides(&new_shape);
        Ok(Self {
            handle: self.handle.clone(),
            shape: new_shape,
            strides,
            dtype: self.dtype,
            numel: self.numel,
        })
    }

    /// Returns a zero-copy view with a new logical [`DType`] that shares the same 32-bit
    /// device storage representation (e.g. `F32 <-> F16 <-> BF16` or `I32 <-> I64`).
    pub fn relabel_dtype(&self, dtype: DType) -> Self {
        Self {
            handle: self.handle.clone(),
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            dtype,
            numel: self.numel,
        }
    }

    /// Uploads a contiguous host byte slice to `runtime` and wraps it as a [`CubeTensor`].
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::InvalidBufferSize`] if `bytes.len()` does not equal
    /// `numel * dtype.size_bytes()`, or [`CubeTorchError::ShapeMismatch`] if `shape` overflows.
    pub fn from_host_bytes(
        runtime: &dyn ComputeRuntime,
        bytes: &[u8],
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<Self> {
        let numel = Self::checked_numel(&shape)?;
        let expected_bytes =
            numel
                .checked_mul(dtype.size_bytes())
                .ok_or_else(|| CubeTorchError::ShapeMismatch {
                    op: "from_host_bytes".to_string(),
                    detail: format!("byte size for shape {shape:?} and {dtype:?} overflows usize"),
                })?;

        if bytes.len() != expected_bytes {
            return Err(CubeTorchError::InvalidBufferSize {
                expected_bytes,
                actual_bytes: bytes.len(),
            });
        }

        let strides = Self::compute_contiguous_strides(&shape);
        let handle = match dtype {
            DType::Bool => {
                let packed: Vec<u32> = bytes.iter().map(|&b| u32::from(b != 0)).collect();
                runtime.upload_bytes(bytemuck::cast_slice(&packed))
            }
            DType::I64 => {
                let packed = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let value = i64::from_ne_bytes(*chunk);
                        i32::try_from(value).map_err(|_| CubeTorchError::ShapeMismatch {
                            op: "from_host_bytes".to_string(),
                            detail: format!(
                                "int64 value {value} is outside the supported i32 range"
                            ),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                runtime.upload_bytes(bytemuck::cast_slice(&packed))
            }
            DType::F16 => {
                let packed: Vec<f32> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| half::f16::from_ne_bytes(*chunk).to_f32())
                    .collect();
                runtime.upload_bytes(bytemuck::cast_slice(&packed))
            }
            DType::BF16 => {
                let packed: Vec<f32> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|chunk| half::bf16::from_ne_bytes(*chunk).to_f32())
                    .collect();
                runtime.upload_bytes(bytemuck::cast_slice(&packed))
            }
            _ => runtime.upload_bytes(bytes),
        };
        Ok(Self {
            handle,
            shape,
            strides,
            dtype,
            numel,
        })
    }

    /// Uploads a typed `f32` host slice to `runtime` as a contiguous [`DType::F32`] tensor.
    ///
    /// # Errors
    ///
    /// Propagates buffer-size or shape-overflow errors from [`CubeTensor::from_host_bytes`].
    pub fn from_f32_slice(
        runtime: &dyn ComputeRuntime,
        data: &[f32],
        shape: Vec<usize>,
    ) -> Result<Self> {
        Self::from_host_bytes(runtime, bytemuck::cast_slice(data), shape, DType::F32)
    }

    /// Uploads a typed `i32` host slice to `runtime` as a contiguous tensor with `dtype`
    /// (`DType::I32` or `DType::I64`).
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::ShapeMismatch`] if `data.len()` does not match `shape`.
    pub fn from_i32_device_slice(
        runtime: &dyn ComputeRuntime,
        data: &[i32],
        shape: Vec<usize>,
        dtype: DType,
    ) -> Result<Self> {
        let numel = Self::checked_numel(&shape)?;
        if data.len() != numel {
            return Err(CubeTorchError::ShapeMismatch {
                op: "from_i32_device_slice".to_string(),
                detail: format!(
                    "expected {numel} elements for {shape:?}, got {}",
                    data.len()
                ),
            });
        }
        let strides = Self::compute_contiguous_strides(&shape);
        let handle = runtime.upload_bytes(bytemuck::cast_slice(data));
        Ok(Self {
            handle,
            shape,
            strides,
            dtype,
            numel,
        })
    }

    /// Downloads the tensor's raw host bytes from `runtime` back to host memory.
    ///
    /// Converts device-packed `Bool` (`u32`) and `I64` (`i32`) buffers back to their
    /// canonical `PyTorch` host representations (`u8` and `i64`).
    ///
    /// # Errors
    ///
    /// Propagates runtime readback errors from [`ComputeRuntime::download_bytes`].
    pub fn to_host_bytes(&self, runtime: &dyn ComputeRuntime) -> Result<Vec<u8>> {
        if self.byte_len() == 0 {
            return Ok(Vec::new());
        }
        let dev_bytes = runtime.download_bytes(self.handle.clone())?;
        Ok(self.host_bytes_from_device(dev_bytes))
    }

    /// Converts an already-downloaded device buffer to its canonical host representation.
    pub(crate) fn host_bytes_from_device(&self, mut dev_bytes: Vec<u8>) -> Vec<u8> {
        let expected_host = self.byte_len();
        if expected_host == 0 {
            return Vec::new();
        }
        dev_bytes.truncate(self.device_byte_len());
        match self.dtype {
            DType::Bool => {
                let words = bytemuck::cast_slice::<u8, u32>(&dev_bytes);
                words.iter().map(|&w| u8::from(w != 0)).collect()
            }
            DType::I64 => {
                let words = bytemuck::cast_slice::<u8, i32>(&dev_bytes);
                let mut out = Vec::with_capacity(expected_host);
                for &w in words {
                    out.extend_from_slice(&i64::from(w).to_ne_bytes());
                }
                out
            }
            DType::F16 => {
                let words = bytemuck::cast_slice::<u8, f32>(&dev_bytes);
                let mut out = Vec::with_capacity(expected_host);
                for &w in words {
                    out.extend_from_slice(&half::f16::from_f32(w).to_ne_bytes());
                }
                out
            }
            DType::BF16 => {
                let words = bytemuck::cast_slice::<u8, f32>(&dev_bytes);
                let mut out = Vec::with_capacity(expected_host);
                for &w in words {
                    out.extend_from_slice(&half::bf16::from_f32(w).to_ne_bytes());
                }
                out
            }
            _ => dev_bytes,
        }
    }

    /// Downloads a [`DType::F32`] tensor to a host `Vec<f32>`.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::UnsupportedDType`] if `self.dtype != DType::F32`, or
    /// propagates readback errors from [`CubeTensor::to_host_bytes`].
    pub fn to_f32_vec(&self, runtime: &dyn ComputeRuntime) -> Result<Vec<f32>> {
        if self.dtype != DType::F32 {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: self.dtype.canonical_name().to_string(),
            });
        }
        let bytes = self.to_host_bytes(runtime)?;
        Ok(bytemuck::cast_slice::<u8, f32>(&bytes).to_vec())
    }

    /// Returns the logical host byte length (`numel * dtype.size_bytes()`) of this tensor.
    pub fn byte_len(&self) -> usize {
        self.numel * self.dtype.size_bytes()
    }

    /// Returns the device storage byte length (`numel * dtype.device_size_bytes()`) of this tensor.
    pub fn device_byte_len(&self) -> usize {
        self.numel * self.dtype.device_size_bytes()
    }
}

impl TensorStorage for CubeTensor {
    fn handle(&self) -> &Handle {
        &self.handle
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn strides(&self) -> &[usize] {
        &self.strides
    }

    fn dtype(&self) -> DType {
        self.dtype
    }

    fn numel(&self) -> usize {
        self.numel
    }

    fn is_contiguous(&self) -> bool {
        self.strides == Self::compute_contiguous_strides(&self.shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn roundtrips_f16_bf16_i64_and_bool_host_bytes() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();

        // BF16 round-trip
        let bf16_in: Vec<half::bf16> = [-2.5f32, 0.0, 1.25, 3.5]
            .iter()
            .map(|&v| half::bf16::from_f32(v))
            .collect();
        let bf16_bytes: Vec<u8> = bf16_in.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let t_bf16 =
            CubeTensor::from_host_bytes(&rt, &bf16_bytes, vec![2, 2], DType::BF16).unwrap();
        assert_eq!(t_bf16.to_host_bytes(&rt).unwrap(), bf16_bytes);

        // F16 round-trip
        let f16_in: Vec<half::f16> = [-1.5f32, 0.25, 2.0, 4.5]
            .iter()
            .map(|&v| half::f16::from_f32(v))
            .collect();
        let f16_bytes: Vec<u8> = f16_in.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let t_f16 = CubeTensor::from_host_bytes(&rt, &f16_bytes, vec![4], DType::F16).unwrap();
        assert_eq!(t_f16.to_host_bytes(&rt).unwrap(), f16_bytes);

        // I64 round-trip
        let i64_in: [i64; 4] = [-7, 0, 42, 100000];
        let i64_bytes: Vec<u8> = i64_in.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let t_i64 = CubeTensor::from_host_bytes(&rt, &i64_bytes, vec![4], DType::I64).unwrap();
        assert_eq!(t_i64.to_host_bytes(&rt).unwrap(), i64_bytes);
        let too_large = 2_i64.pow(40).to_ne_bytes();
        assert!(CubeTensor::from_host_bytes(&rt, &too_large, vec![1], DType::I64).is_err());

        // Bool round-trip
        let bool_bytes = vec![0u8, 1, 1, 0];
        let t_bool =
            CubeTensor::from_host_bytes(&rt, &bool_bytes, vec![2, 2], DType::Bool).unwrap();
        assert_eq!(t_bool.to_host_bytes(&rt).unwrap(), bool_bytes);
    }

    #[test]
    fn reshape_view_and_zero_element_safety() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let t =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let v = t.reshape_view(vec![3, 2]).unwrap();
        assert_eq!(v.shape(), &[3, 2]);
        assert_eq!(
            v.to_f32_vec(&rt).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
        assert!(t.reshape_view(vec![5]).is_err());

        let empty = CubeTensor::empty(&rt, vec![0, 4], DType::F32).unwrap();
        assert_eq!(empty.numel(), 0);
        assert!(empty.to_host_bytes(&rt).unwrap().is_empty());
    }
}
