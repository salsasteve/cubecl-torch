//! Reduction `ATen` operator kernels (`sum`, `mean`, `amax`, `any`).
//!
//! Multi-axis reductions are decomposed into a sequence of single-axis reductions so a single
//! 3-D `[outer, axis, inner]` kernel handles arbitrary tensor ranks and reduction dimension sets.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry,
        elementwise::{cube_count_1d, launch_grid_1d},
        normalize_dim, validate_arity, validate_contiguous, validate_f32_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Single-axis `f32` sum reduction over `[outer, axis_len, inner] -> [outer, inner]`.
#[cube(launch_unchecked)]
fn sum_axis_f32_kernel(input: &[f32], out: &mut [f32], axis_len: u32, inner: u32) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let outer_i = idx / inner;
        let base = outer_i * axis_len * inner + inner_i;
        let mut acc = 0.0f32;
        for a in 0..axis_len {
            acc += input[(base + a * inner) as usize];
        }
        out[ABSOLUTE_POS] = acc;
    }
}

/// Single-axis `i32`/`bool` sum reduction over `[outer, axis_len, inner] -> [outer, inner]`.
#[cube(launch_unchecked)]
fn sum_axis_i32_kernel(
    input: &[i32],
    out: &mut [i32],
    overflow: &mut [Atomic<u32>],
    axis_len: u32,
    inner: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let outer_i = idx / inner;
        let base = outer_i * axis_len * inner + inner_i;
        let mut acc = 0i32;
        for a in 0..axis_len {
            let value = input[(base + a * inner) as usize];
            let next = acc + value;
            if (value > 0 && next < acc) || (value < 0 && next > acc) {
                overflow[0].store(1u32);
            }
            acc = next;
        }
        out[ABSOLUTE_POS] = acc;
    }
}

/// Single-axis `f32` max reduction over `[outer, axis_len, inner] -> [outer, inner]`.
#[cube(launch_unchecked)]
fn amax_axis_f32_kernel(input: &[f32], out: &mut [f32], axis_len: u32, inner: u32) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let outer_i = idx / inner;
        let base = outer_i * axis_len * inner + inner_i;
        let mut best = input[base as usize];
        for a in 1..axis_len {
            let v = input[(base + a * inner) as usize];
            if v.is_nan() || v > best {
                best = v;
            }
        }
        out[ABSOLUTE_POS] = best;
    }
}

/// Single-axis boolean OR (`any`) reduction over `[outer, axis_len, inner] -> [outer, inner]`.
#[cube(launch_unchecked)]
fn any_axis_u32_kernel(input: &[u32], out: &mut [u32], axis_len: u32, inner: u32) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let outer_i = idx / inner;
        let base = outer_i * axis_len * inner + inner_i;
        let mut acc = 0u32;
        for a in 0..axis_len {
            if input[(base + a * inner) as usize] != 0u32 {
                acc = 1u32;
            }
        }
        out[ABSOLUTE_POS] = acc;
    }
}

/// Single-axis `f32` inclusive cumulative sum over `[outer, axis_len, inner]`.
#[cube(launch_unchecked)]
fn cumsum_axis_f32_kernel(
    input: &[f32],
    out: &mut [f32],
    axis_len: u32,
    inner: u32,
    outer_inner: u32,
) {
    if ABSOLUTE_POS < outer_inner as usize {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let outer_i = idx / inner;
        let base = outer_i * axis_len * inner + inner_i;
        let mut acc = 0.0f32;
        for a in 0..axis_len {
            let pos = (base + a * inner) as usize;
            acc += input[pos];
            out[pos] = acc;
        }
    }
}

/// Fused last-dimension `RMSNorm` kernel: `out[r, c] = x[r, c] * rsqrt(mean(x[r, :]^2) + eps)`.
///
/// One 64-thread workgroup cooperatively reduces each row in shared memory and normalizes it
/// in a single pass, replacing 6 separate kernel launches and 5 intermediate buffers per `RMSNorm`.
#[cube(launch_unchecked)]
fn rms_norm_last_dim_f32_kernel(input: &[f32], out: &mut [f32], cols: u32, eps: f32) {
    let mut partial = Shared::<[f32]>::new_slice(64usize);
    let row = CUBE_POS as u32;
    let tid = UNIT_POS_X;
    let base = row * cols;
    if (base as usize) >= input.len() {
        terminate!();
    }

    let mut local_sum = 0.0f32;
    let mut c = tid;
    while c < cols {
        let v = input[(base + c) as usize];
        local_sum += v * v;
        c += 64u32;
    }
    partial[tid as usize] = local_sum;
    sync_cube();

    // Parallel tree reduction over 64 threads.
    if tid < 32u32 {
        partial[tid as usize] += partial[(tid + 32u32) as usize];
    }
    sync_cube();
    if tid < 16u32 {
        partial[tid as usize] += partial[(tid + 16u32) as usize];
    }
    sync_cube();
    if tid < 8u32 {
        partial[tid as usize] += partial[(tid + 8u32) as usize];
    }
    sync_cube();
    if tid < 4u32 {
        partial[tid as usize] += partial[(tid + 4u32) as usize];
    }
    sync_cube();
    if tid < 2u32 {
        partial[tid as usize] += partial[(tid + 2u32) as usize];
    }
    sync_cube();
    if tid == 0u32 {
        let mean_sq = (partial[0] + partial[1]) / (cols as f32);
        partial[0] = 1.0f32 / (mean_sq + eps).sqrt();
    }
    sync_cube();

    let inv_rms = partial[0];
    let mut c2 = tid;
    while c2 < cols {
        let pos = (base + c2) as usize;
        out[pos] = input[pos] * inv_rms;
        c2 += 64u32;
    }
}

/// Scales an `f32` tensor by a constant reciprocal factor `scale` (used for `mean`).
#[cube(launch_unchecked)]
fn scale_f32_kernel(input: &[f32], out: &mut [f32], scale: f32) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] * scale;
    }
}

/// Parses and deduplicates reduction axes from `attrs.ints` (empty = all axes), returning
/// them sorted in descending order so each single-axis reduction preserves lower axis indices.
fn resolve_reduce_axes(op: &str, rank: usize, dims: &[i64]) -> Result<Vec<usize>> {
    let mut axes: Vec<usize> = if dims.is_empty() {
        (0..rank).collect()
    } else {
        let mut v = Vec::with_capacity(dims.len());
        for &d in dims {
            v.push(normalize_dim(op, d, rank)?);
        }
        v
    };
    axes.sort_unstable();
    axes.dedup();
    axes.reverse();
    Ok(axes)
}

/// Reduces a single axis `axis` of `cur` using `kind` (`0 = sum_f32`, `1 = amax`, `2 = any`, `3 = sum_i64`).
fn reduce_one_axis(
    op: &str,
    runtime: &dyn ComputeRuntime,
    cur: &CubeTensor,
    axis: usize,
    keepdim: bool,
    kind: u8,
) -> Result<CubeTensor> {
    let axis_len = cur.shape()[axis];
    let inner: usize = cur.shape()[axis + 1..].iter().product();
    let mut out_shape = cur.shape().to_vec();
    if keepdim {
        out_shape[axis] = 1;
    } else {
        out_shape.remove(axis);
    }
    let out_dtype = match kind {
        2 => DType::Bool,
        3 => DType::I64,
        _ => cur.dtype(),
    };
    let out = CubeTensor::empty(runtime, out_shape, out_dtype)?;
    if out.numel() == 0 {
        return Ok(out);
    }
    let (cube_count, cube_dim) = launch_grid_1d(out.numel());
    let _ = op;
    match kind {
        0 => unsafe {
            sum_axis_f32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(cur.handle().clone(), cur.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                axis_len as u32,
                inner as u32,
            );
        },
        1 => unsafe {
            amax_axis_f32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(cur.handle().clone(), cur.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                axis_len as u32,
                inner as u32,
            );
        },
        2 => unsafe {
            any_axis_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(cur.handle().clone(), cur.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                axis_len as u32,
                inner as u32,
            );
        },
        _ => {
            let overflow = runtime.upload_bytes(bytemuck::cast_slice(&[0u32]));
            unsafe {
                sum_axis_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(cur.handle().clone(), cur.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(overflow.clone(), 1),
                    axis_len as u32,
                    inner as u32,
                );
            }
            let flag = runtime.download_bytes(overflow)?;
            if bytemuck::cast_slice::<u8, u32>(&flag)[0] != 0 {
                return Err(CubeTorchError::RuntimeExecution {
                    detail: "integer sum exceeds the supported i32 accumulator".to_string(),
                });
            }
        }
    }
    Ok(out)
}

/// [`OpKernel`] implementing `aten.sum.dim_IntList`.
struct SumDimKernel;

impl OpKernel for SumDimKernel {
    fn name(&self) -> &'static str {
        "aten.sum.dim_IntList"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let kind = match input.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => 0u8,
            DType::Bool | DType::I32 | DType::I64 => 3u8,
        };
        let axes = resolve_reduce_axes(self.name(), input.shape().len(), &attrs.ints)?;
        if axes.is_empty() {
            return Ok(input.clone());
        }
        let mut cur = input.clone();
        for axis in axes {
            cur = reduce_one_axis(self.name(), runtime, &cur, axis, attrs.flag, kind)?;
        }
        Ok(cur)
    }
}

/// [`OpKernel`] implementing `aten.mean.dim`.
struct MeanDimKernel;

impl OpKernel for MeanDimKernel {
    fn name(&self) -> &'static str {
        "aten.mean.dim"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let axes = resolve_reduce_axes(self.name(), input.shape().len(), &attrs.ints)?;
        if axes.is_empty() {
            return Ok(input.clone());
        }
        let mut count = 1usize;
        for &axis in &axes {
            count *= input.shape()[axis];
        }
        let mut cur = input.clone();
        for axis in axes {
            cur = reduce_one_axis(self.name(), runtime, &cur, axis, attrs.flag, 0)?;
        }
        if cur.numel() == 0 || count == 1 {
            return Ok(cur);
        }
        let out = CubeTensor::empty(runtime, cur.shape().to_vec(), cur.dtype())?;
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        let inv = 1.0f32 / (count as f32);
        unsafe {
            scale_f32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(cur.handle().clone(), cur.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                inv,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.amax.default`.
struct AmaxKernel;

impl OpKernel for AmaxKernel {
    fn name(&self) -> &'static str {
        "aten.amax.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let axes = resolve_reduce_axes(self.name(), input.shape().len(), &attrs.ints)?;
        if axes.is_empty() {
            return Ok(input.clone());
        }
        let mut cur = input.clone();
        for axis in axes {
            if cur.shape()[axis] == 0 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: "cannot compute amax over zero-length dimension".to_string(),
                });
            }
            cur = reduce_one_axis(self.name(), runtime, &cur, axis, attrs.flag, 1)?;
        }
        Ok(cur)
    }
}

/// [`OpKernel`] implementing `aten.any.dim`.
struct AnyDimKernel;

impl OpKernel for AnyDimKernel {
    fn name(&self) -> &'static str {
        "aten.any.dim"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        if input.dtype() != DType::Bool {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} (aten.any.dim expects bool)",
                    input.dtype().canonical_name()
                ),
            });
        }
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, input.shape().len())?;
        reduce_one_axis(self.name(), runtime, input, axis, attrs.flag, 2)
    }
}

/// [`OpKernel`] implementing `aten.cumsum.default`.
struct CumsumKernel;

impl OpKernel for CumsumKernel {
    fn name(&self) -> &'static str {
        "aten.cumsum.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, input.shape().len())?;
        let axis_len = input.shape()[axis];
        let inner: usize = input.shape()[axis + 1..].iter().product();
        let outer: usize = input.shape()[..axis].iter().product();
        let outer_inner = outer * inner;

        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(outer_inner);
        unsafe {
            cumsum_axis_f32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                axis_len as u32,
                inner as u32,
                outer_inner as u32,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing fused `aten.rms_norm.default` (without affine weight).
struct RmsNormKernel;

impl OpKernel for RmsNormKernel {
    fn name(&self) -> &'static str {
        "aten.rms_norm.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let cols = *input
            .shape()
            .last()
            .ok_or_else(|| CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "rms_norm requires rank >= 1".to_string(),
            })?;
        let eps = attrs.floats.first().copied().unwrap_or(1e-6) as f32;
        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let rows = input.numel() / cols;
        let cube_count = cube_count_1d(rows as u32);
        let cube_dim = CubeDim::new_1d(64);
        unsafe {
            rms_norm_last_dim_f32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                cols as u32,
                eps,
            );
        }
        Ok(out)
    }
}

/// Registers all reduction `ATen` operators in `registry`.
pub(crate) fn register_reduce_ops(registry: &mut OpRegistry) {
    registry.register(SumDimKernel);
    registry.register(MeanDimKernel);
    registry.register(AmaxKernel);
    registry.register(AnyDimKernel);
    registry.register(CumsumKernel);
    registry.register(RmsNormKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn sum_mean_amax_cumsum_and_rms_norm() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let x =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();

        let sum = reg
            .get("aten.sum.dim_IntList")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(sum.to_f32_vec(&rt).unwrap(), vec![6.0, 15.0]);

        let mean = reg
            .get("aten.mean.dim")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(mean.to_f32_vec(&rt).unwrap(), vec![2.0, 5.0]);

        let amax = reg
            .get("aten.amax.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(amax.to_f32_vec(&rt).unwrap(), vec![3.0, 6.0]);

        let cs = reg
            .get("aten.cumsum.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(
            cs.to_f32_vec(&rt).unwrap(),
            vec![1.0, 3.0, 6.0, 4.0, 9.0, 15.0]
        );

        let rn = reg
            .get("aten.rms_norm.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    floats: vec![1e-6],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        let rn_vals = rn.to_f32_vec(&rt).unwrap();
        let inv_rms0 = 1.0f32 / ((1.0 + 4.0 + 9.0) / 3.0 + 1e-6f32).sqrt();
        assert!((rn_vals[0] - 1.0 * inv_rms0).abs() < 1e-5);
        assert!((rn_vals[2] - 3.0 * inv_rms0).abs() < 1e-5);
    }
}
