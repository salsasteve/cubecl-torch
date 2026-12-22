//! Tensor creation `ATen` operator kernels (`full`, `full_like`, `scalar_tensor`, `arange`).
//!
//! All 4-byte device storage dtypes (`F32`, `I32`, `I64`, `Bool`) share a single `u32`
//! bit-fill kernel for constant creation, keeping shader compilation minimal and portable.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{OpAttrs, OpKernel, OpRegistry, elementwise::launch_grid_1d, validate_arity},
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Fills a 32-bit word buffer with a constant bit pattern.
#[cube(launch_unchecked)]
fn fill_u32_kernel(out: &mut [u32], val: u32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = val;
    }
}

/// Generates an arithmetic progression `start + i * step` for `f32` outputs.
#[cube(launch_unchecked)]
fn arange_f32_kernel(out: &mut [f32], start: f32, step: f32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = start + (ABSOLUTE_POS as f32) * step;
    }
}

/// Generates an arithmetic progression `start + i * step` for `i32` / `i64` outputs.
#[cube(launch_unchecked)]
fn arange_i32_kernel(out: &mut [i32], start: i32, step: i32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = start + (ABSOLUTE_POS as i32) * step;
    }
}

/// Encodes a scalar `f64` value into its 32-bit device storage word for `dtype`.
pub(crate) fn encode_scalar_word(op: &str, value: f64, dtype: DType) -> Result<u32> {
    let _ = op;
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => Ok((value as f32).to_bits()),
        DType::I32 | DType::I64 => Ok((value as i32) as u32),
        DType::Bool => Ok(u32::from(value != 0.0)),
    }
}

/// Allocates a tensor of `shape` and `dtype` filled with `value`.
pub(crate) fn alloc_filled(
    op: &str,
    runtime: &dyn ComputeRuntime,
    shape: Vec<usize>,
    dtype: DType,
    value: f64,
) -> Result<CubeTensor> {
    let word = encode_scalar_word(op, value, dtype)?;
    let out = CubeTensor::empty(runtime, shape, dtype)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    let (cube_count, cube_dim) = launch_grid_1d(out.numel());
    unsafe {
        fill_u32_kernel::launch_unchecked(
            runtime.client(),
            cube_count,
            cube_dim,
            BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
            word,
        );
    }
    Ok(out)
}

/// [`OpKernel`] implementing `aten.full.default`.
struct FullKernel;

impl OpKernel for FullKernel {
    fn name(&self) -> &'static str {
        "aten.full.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 0)?;
        let shape: Vec<usize> = attrs
            .ints
            .iter()
            .map(|&d| {
                usize::try_from(d).map_err(|_| CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("negative dimension {d} in full shape"),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let value = attrs.floats.first().copied().unwrap_or(0.0);
        let dtype = attrs.dtype.unwrap_or(DType::F32);
        alloc_filled(self.name(), runtime, shape, dtype, value)
    }
}

/// [`OpKernel`] implementing `aten.full_like.default`.
struct FullLikeKernel;

impl OpKernel for FullLikeKernel {
    fn name(&self) -> &'static str {
        "aten.full_like.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        let shape = inputs[0].shape().to_vec();
        let dtype = attrs.dtype.unwrap_or(inputs[0].dtype());
        let value = attrs.floats.first().copied().unwrap_or(0.0);
        alloc_filled(self.name(), runtime, shape, dtype, value)
    }
}

/// [`OpKernel`] implementing `aten.scalar_tensor.default`.
struct ScalarTensorKernel;

impl OpKernel for ScalarTensorKernel {
    fn name(&self) -> &'static str {
        "aten.scalar_tensor.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 0)?;
        let value = attrs.floats.first().copied().unwrap_or(0.0);
        let dtype = attrs.dtype.unwrap_or(DType::F32);
        alloc_filled(self.name(), runtime, vec![], dtype, value)
    }
}

/// [`OpKernel`] implementing `aten.arange.start_step`.
struct ArangeKernel;

impl OpKernel for ArangeKernel {
    fn name(&self) -> &'static str {
        "aten.arange.start_step"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 0)?;
        if attrs.floats.len() < 3 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "expected [start, end, step] in attrs.floats".to_string(),
            });
        }
        let start = attrs.floats[0];
        let end = attrs.floats[1];
        let step = attrs.floats[2];
        if step == 0.0 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "arange step cannot be 0".to_string(),
            });
        }
        let len = if (step > 0.0 && end <= start) || (step < 0.0 && end >= start) {
            0usize
        } else {
            ((end - start) / step).ceil().max(0.0) as usize
        };
        let dtype = attrs.dtype.unwrap_or(DType::I64);
        let out = CubeTensor::empty(runtime, vec![len], dtype)?;
        if len == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(len);
        match dtype {
            DType::F32 | DType::F16 | DType::BF16 => unsafe {
                arange_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(out.handle().clone(), len),
                    start as f32,
                    step as f32,
                );
            },
            DType::I32 | DType::I64 => unsafe {
                arange_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(out.handle().clone(), len),
                    start as i32,
                    step as i32,
                );
            },
            other => {
                return Err(CubeTorchError::UnsupportedDType {
                    dtype: other.canonical_name().to_string(),
                });
            }
        }
        Ok(out)
    }
}

/// Registers all tensor creation `ATen` operators in `registry`.
pub(crate) fn register_creation_ops(registry: &mut OpRegistry) {
    registry.register(FullKernel);
    registry.register(FullLikeKernel);
    registry.register(ScalarTensorKernel);
    registry.register(ArangeKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn full_full_like_scalar_and_arange_match_expected() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let full = reg
            .get("aten.full.default")
            .unwrap()
            .execute(
                &rt,
                &[],
                &OpAttrs {
                    ints: vec![2, 3],
                    floats: vec![3.5],
                    flag: false,
                    dtype: Some(DType::F32),
                },
            )
            .unwrap();
        assert_eq!(full.shape(), &[2, 3]);
        assert_eq!(full.to_f32_vec(&rt).unwrap(), vec![3.5; 6]);

        let fl = reg
            .get("aten.full_like.default")
            .unwrap()
            .execute(
                &rt,
                &[&full],
                &OpAttrs {
                    floats: vec![-1.0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(fl.to_f32_vec(&rt).unwrap(), vec![-1.0; 6]);

        let sc = reg
            .get("aten.scalar_tensor.default")
            .unwrap()
            .execute(
                &rt,
                &[],
                &OpAttrs {
                    floats: vec![7.25],
                    dtype: Some(DType::F32),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(sc.shape(), &[] as &[usize]);
        assert_eq!(sc.to_f32_vec(&rt).unwrap(), vec![7.25]);

        let ar = reg
            .get("aten.arange.start_step")
            .unwrap()
            .execute(
                &rt,
                &[],
                &OpAttrs {
                    floats: vec![1.0, 9.0, 2.0],
                    dtype: Some(DType::F32),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(ar.to_f32_vec(&rt).unwrap(), vec![1.0, 3.0, 5.0, 7.0]);
    }
}
