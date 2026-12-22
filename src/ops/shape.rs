//! Shape, view, layout, slicing, concatenation, and padding `ATen` operator kernels.
//!
//! Pure metadata ops (`view`, `unsqueeze`, `squeeze`) return zero-copy [`CubeTensor`] views.
//! Data-movement kernels (`permute`, `expand`, `slice`, `slice_scatter`, `cat`, `constant_pad_nd`)
//! operate on 32-bit storage words (`u32`) so they work uniformly across `F32`, `I32`, `I64`, and `Bool`.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, creation::encode_scalar_word, elementwise::launch_grid_1d,
        normalize_dim, pad_4d_shape_and_strides, to_u32_vec, validate_arity, validate_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, TensorStorage},
};

/// Zero-allocation 4-D strided copy kernel for `permute` and `expand` (rank <= 4).
#[cube(launch_unchecked)]
fn strided_copy_4d_u32_kernel(
    input: &[u32],
    out: &mut [u32],
    d1: u32,
    d2: u32,
    d3: u32,
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let c3 = rem % d3;
        rem /= d3;
        let c2 = rem % d2;
        rem /= d2;
        let c1 = rem % d1;
        let c0 = rem / d1;
        let in_idx = c0 * s0 + c1 * s1 + c2 * s2 + c3 * s3;
        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// General strided gather copy kernel for `permute` and `expand` over 32-bit storage words.
#[cube(launch_unchecked)]
fn strided_copy_u32_kernel(
    input: &[u32],
    out: &mut [u32],
    out_shape: &[u32],
    src_strides: &[u32],
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut in_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            in_idx += coord * src_strides[dim_idx];
        }

        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// Slices a contiguous tensor along a single axis `dim` with `(start, step)`.
///
/// Treats the tensor as 3-D `[outer, axis_len, inner]`.
#[cube(launch_unchecked)]
fn slice_u32_kernel(
    input: &[u32],
    out: &mut [u32],
    out_axis: u32,
    in_axis: u32,
    inner: u32,
    start: u32,
    step: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let tmp = idx / inner;
        let out_a = tmp % out_axis;
        let outer_i = tmp / out_axis;
        let in_a = start + out_a * step;
        let in_idx = (outer_i * in_axis + in_a) * inner + inner_i;
        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// Copies `base` into `out` and overwrites the slice `[start : start + src_axis*step : step]`
/// along `dim` with `src`.
#[allow(clippy::manual_is_multiple_of)]
#[cube(launch_unchecked)]
fn slice_scatter_u32_kernel(
    base: &[u32],
    src: &[u32],
    out: &mut [u32],
    base_axis: u32,
    src_axis: u32,
    inner: u32,
    start: u32,
    step: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let tmp = idx / inner;
        let a = tmp % base_axis;
        let outer_i = tmp / base_axis;

        let end = start + src_axis * step;
        if a >= start && a < end && (a - start) % step == 0u32 {
            let src_a = (a - start) / step;
            let src_idx = (outer_i * src_axis + src_a) * inner + inner_i;
            out[ABSOLUTE_POS] = src[src_idx as usize];
        } else {
            out[ABSOLUTE_POS] = base[ABSOLUTE_POS];
        }
    }
}

/// Copies a single chunk into its `[axis_offset .. axis_offset + chunk_axis]` window of `out`.
#[cube(launch_unchecked)]
fn cat_copy_chunk_u32_kernel(
    src: &[u32],
    out: &mut [u32],
    chunk_axis: u32,
    out_axis: u32,
    inner: u32,
    axis_offset: u32,
) {
    if ABSOLUTE_POS < src.len() {
        let idx = ABSOLUTE_POS as u32;
        let inner_i = idx % inner;
        let tmp = idx / inner;
        let a = tmp % chunk_axis;
        let outer_i = tmp / chunk_axis;
        let out_idx = (outer_i * out_axis + (axis_offset + a)) * inner + inner_i;
        out[out_idx as usize] = src[ABSOLUTE_POS];
    }
}

/// Pads an N-D tensor with a constant 32-bit word `pad_val`.
///
/// `pad_before[d]` is the left pad on dimension `d`; negative `pad_before` crops.
#[cube(launch_unchecked)]
fn pad_nd_u32_kernel(
    input: &[u32],
    out: &mut [u32],
    out_shape: &[u32],
    in_shape: &[u32],
    in_strides: &[u32],
    pad_before: &[i32],
    pad_val: u32,
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut in_idx = 0u32;
        let mut in_bounds = 1u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let out_d = out_shape[dim_idx];
            let coord = (rem % out_d) as i32;
            rem /= out_d;
            let src_coord = coord - pad_before[dim_idx];
            let in_d = in_shape[dim_idx] as i32;
            if src_coord < 0i32 || src_coord >= in_d {
                in_bounds = 0u32;
            } else {
                in_idx += (src_coord as u32) * in_strides[dim_idx];
            }
        }

        if in_bounds != 0u32 {
            out[ABSOLUTE_POS] = input[in_idx as usize];
        } else {
            out[ABSOLUTE_POS] = pad_val;
        }
    }
}

/// [`OpKernel`] implementing `aten.view.default` (zero-copy contiguous reshape with `-1` inference).
struct ViewKernel;

impl OpKernel for ViewKernel {
    fn name(&self) -> &'static str {
        "aten.view.default"
    }

    fn execute(
        &self,
        _runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];

        let mut inferred_idx: Option<usize> = None;
        let mut known_prod: usize = 1;
        let mut target_shape = Vec::with_capacity(attrs.ints.len());

        for (i, &d) in attrs.ints.iter().enumerate() {
            if d == -1 {
                if inferred_idx.is_some() {
                    return Err(CubeTorchError::ShapeMismatch {
                        op: self.name().to_string(),
                        detail: "multiple -1 dimensions in view".to_string(),
                    });
                }
                inferred_idx = Some(i);
                target_shape.push(0);
            } else if d < 0 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("invalid dimension {d} in view"),
                });
            } else {
                let du = d as usize;
                known_prod = known_prod.saturating_mul(du);
                target_shape.push(du);
            }
        }

        if let Some(idx) = inferred_idx {
            if known_prod == 0 || !input.numel().is_multiple_of(known_prod) {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "cannot infer -1 dimension for numel {} and shape {:?}",
                        input.numel(),
                        attrs.ints
                    ),
                });
            }
            target_shape[idx] = input.numel() / known_prod;
        }

        input.reshape_view(target_shape)
    }
}

/// [`OpKernel`] implementing `aten.unsqueeze.default`.
struct UnsqueezeKernel;

impl OpKernel for UnsqueezeKernel {
    fn name(&self) -> &'static str {
        "aten.unsqueeze.default"
    }

    fn execute(
        &self,
        _runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let dim = *attrs
            .ints
            .first()
            .ok_or_else(|| CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "missing dim attribute".to_string(),
            })?;
        let new_rank = input.shape().len() + 1;
        let axis = normalize_dim(self.name(), dim, new_rank)?;
        let mut new_shape = input.shape().to_vec();
        new_shape.insert(axis, 1);
        input.reshape_view(new_shape)
    }
}

/// [`OpKernel`] implementing `aten.squeeze.dims`.
struct SqueezeDimsKernel;

impl OpKernel for SqueezeDimsKernel {
    fn name(&self) -> &'static str {
        "aten.squeeze.dims"
    }

    fn execute(
        &self,
        _runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let rank = input.shape().len();
        let mut to_remove = vec![false; rank];
        if attrs.ints.is_empty() {
            for (i, &d) in input.shape().iter().enumerate() {
                if d == 1 {
                    to_remove[i] = true;
                }
            }
        } else {
            for &dim in &attrs.ints {
                let axis = normalize_dim(self.name(), dim, rank)?;
                if input.shape()[axis] == 1 {
                    to_remove[axis] = true;
                }
            }
        }
        let new_shape: Vec<usize> = input
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| if to_remove[i] { None } else { Some(d) })
            .collect();
        input.reshape_view(new_shape)
    }
}

/// [`OpKernel`] implementing `aten.permute.default`.
struct PermuteKernel;

impl OpKernel for PermuteKernel {
    fn name(&self) -> &'static str {
        "aten.permute.default"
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
        let rank = input.shape().len();
        if attrs.ints.len() != rank {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("permute dims {:?} length != rank {rank}", attrs.ints),
            });
        }
        let mut perm = Vec::with_capacity(rank);
        for &d in &attrs.ints {
            let axis = normalize_dim(self.name(), d, rank)?;
            if perm.contains(&axis) {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("duplicate dimension {axis} in permute"),
                });
            }
            perm.push(axis);
        }
        // Identity permutation fast-path
        if perm.iter().enumerate().all(|(i, &p)| i == p) {
            return Ok(input.clone());
        }
        let out_shape: Vec<usize> = perm.iter().map(|&p| input.shape()[p]).collect();
        let src_strides: Vec<usize> = perm.iter().map(|&p| input.strides()[p]).collect();
        let out = CubeTensor::empty(runtime, out_shape.clone(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        if rank <= 4 {
            let (d, s) = pad_4d_shape_and_strides(&out_shape, &src_strides);
            unsafe {
                strided_copy_4d_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    d[1],
                    d[2],
                    d[3],
                    s[0],
                    s[1],
                    s[2],
                    s[3],
                );
            }
        } else {
            let out_shape_u32 = to_u32_vec(self.name(), &out_shape)?;
            let src_strides_u32 = to_u32_vec(self.name(), &src_strides)?;
            let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&src_strides_u32));
            unsafe {
                strided_copy_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, rank),
                    BufferArg::from_raw_parts(strides_h, rank),
                    rank,
                );
            }
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.expand.default`.
struct ExpandKernel;

impl OpKernel for ExpandKernel {
    fn name(&self) -> &'static str {
        "aten.expand.default"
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
        let in_rank = input.shape().len();
        let out_rank = attrs.ints.len();
        if out_rank < in_rank {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("expand target rank {out_rank} < input rank {in_rank}"),
            });
        }
        let offset = out_rank - in_rank;
        let mut out_shape = Vec::with_capacity(out_rank);
        for (i, &d) in attrs.ints.iter().enumerate() {
            if d < -1 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("invalid dimension {d} in expand"),
                });
            }
            if d == -1 {
                if i < offset {
                    return Err(CubeTorchError::ShapeMismatch {
                        op: self.name().to_string(),
                        detail: "cannot use -1 for leading new dimension in expand".to_string(),
                    });
                }
                out_shape.push(input.shape()[i - offset]);
            } else {
                let target = d as usize;
                if i >= offset {
                    let input_dim = input.shape()[i - offset];
                    if input_dim != 1 && input_dim != target {
                        return Err(CubeTorchError::ShapeMismatch {
                            op: self.name().to_string(),
                            detail: format!(
                                "cannot expand aligned dimension {i} from {input_dim} to {target}"
                            ),
                        });
                    }
                }
                out_shape.push(target);
            }
        }
        if out_shape == input.shape() {
            return Ok(input.clone());
        }
        let out = CubeTensor::empty(runtime, out_shape.clone(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let src_strides = CubeTensor::broadcast_strides(input.shape(), input.strides(), &out_shape);
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        if out_rank <= 4 {
            let (d, s) = pad_4d_shape_and_strides(&out_shape, &src_strides);
            unsafe {
                strided_copy_4d_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    d[1],
                    d[2],
                    d[3],
                    s[0],
                    s[1],
                    s[2],
                    s[3],
                );
            }
        } else {
            let out_shape_u32 = to_u32_vec(self.name(), &out_shape)?;
            let src_strides_u32 = to_u32_vec(self.name(), &src_strides)?;
            let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&src_strides_u32));
            unsafe {
                strided_copy_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, out_rank),
                    BufferArg::from_raw_parts(strides_h, out_rank),
                    out_rank,
                );
            }
        }
        Ok(out)
    }
}

/// Normalizes `PyTorch` slice `(start, end, step)` bounds for an axis of length `dim_len`.
fn normalize_slice_bounds(
    dim_len: usize,
    start: i64,
    end: i64,
    step: i64,
) -> Result<(usize, usize, usize)> {
    if step <= 0 {
        return Err(CubeTorchError::ShapeMismatch {
            op: "aten.slice.Tensor".to_string(),
            detail: format!("slice step must be positive, got {step}"),
        });
    }
    let len_i64 = dim_len as i64;
    let s = if start < 0 {
        (start + len_i64).max(0)
    } else {
        start.min(len_i64)
    };
    let e = if end < 0 {
        (end + len_i64).max(0)
    } else {
        end.min(len_i64)
    };
    let out_len = if e <= s {
        0usize
    } else {
        ((e - s + step - 1) / step) as usize
    };
    Ok((s as usize, out_len, step as usize))
}

/// [`OpKernel`] implementing `aten.slice.Tensor`.
struct SliceKernel;

impl OpKernel for SliceKernel {
    fn name(&self) -> &'static str {
        "aten.slice.Tensor"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_contiguous(self.name(), inputs)?;
        if attrs.ints.len() < 4 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "expected [dim, start, end, step] in attrs.ints".to_string(),
            });
        }
        let input = inputs[0];
        let axis = normalize_dim(self.name(), attrs.ints[0], input.shape().len())?;
        let in_axis = input.shape()[axis];
        let (start, out_axis, step) =
            normalize_slice_bounds(in_axis, attrs.ints[1], attrs.ints[2], attrs.ints[3])?;

        if start == 0 && out_axis == in_axis && step == 1 {
            return Ok(input.clone());
        }

        let mut out_shape = input.shape().to_vec();
        out_shape[axis] = out_axis;
        let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let inner: usize = input.shape()[axis + 1..].iter().product();
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            slice_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                out_axis as u32,
                in_axis as u32,
                inner as u32,
                start as u32,
                step as u32,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.slice_scatter.default`.
struct SliceScatterKernel;

impl OpKernel for SliceScatterKernel {
    fn name(&self) -> &'static str {
        "aten.slice_scatter.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_contiguous(self.name(), inputs)?;
        if attrs.ints.len() < 4 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "expected [dim, start, end, step] in attrs.ints".to_string(),
            });
        }
        let base = inputs[0];
        let src = inputs[1];
        if base.dtype() != src.dtype() || base.shape().len() != src.shape().len() {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "base and src must share rank and dtype".to_string(),
            });
        }
        let axis = normalize_dim(self.name(), attrs.ints[0], base.shape().len())?;
        if base
            .shape()
            .iter()
            .zip(src.shape())
            .enumerate()
            .any(|(i, (&base_dim, &src_dim))| i != axis && base_dim != src_dim)
        {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "base and src non-axis dimensions must match".to_string(),
            });
        }
        let base_axis = base.shape()[axis];
        let (start, expected_src_axis, step) =
            normalize_slice_bounds(base_axis, attrs.ints[1], attrs.ints[2], attrs.ints[3])?;
        let src_axis = src.shape()[axis];
        if src_axis != expected_src_axis {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("src axis size {src_axis} != slice length {expected_src_axis}"),
            });
        }
        let out = CubeTensor::empty(runtime, base.shape().to_vec(), base.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let inner: usize = base.shape()[axis + 1..].iter().product();
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            slice_scatter_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                BufferArg::from_raw_parts(src.handle().clone(), src.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                base_axis as u32,
                src_axis as u32,
                inner as u32,
                start as u32,
                step as u32,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.cat.default`.
struct CatKernel;

impl OpKernel for CatKernel {
    fn name(&self) -> &'static str {
        "aten.cat.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        if inputs.is_empty() {
            return Err(CubeTorchError::InvalidArity {
                op: self.name().to_string(),
                expected: 1,
                actual: 0,
            });
        }
        validate_contiguous(self.name(), inputs)?;
        let first = inputs[0];
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, first.shape().len())?;

        let mut out_axis = 0usize;
        for t in inputs {
            if t.dtype() != first.dtype() || t.shape().len() != first.shape().len() {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: "cat inputs must share rank and dtype".to_string(),
                });
            }
            if t.shape()
                .iter()
                .zip(first.shape())
                .enumerate()
                .any(|(i, (&dim, &first_dim))| i != axis && dim != first_dim)
            {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: "cat input non-axis dimensions must match".to_string(),
                });
            }
            out_axis = out_axis.checked_add(t.shape()[axis]).ok_or_else(|| {
                CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: "cat axis size overflow".to_string(),
                }
            })?;
        }

        let mut out_shape = first.shape().to_vec();
        out_shape[axis] = out_axis;
        let out = CubeTensor::empty(runtime, out_shape, first.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let inner: usize = first.shape()[axis + 1..].iter().product();
        let mut offset = 0usize;
        for t in inputs {
            let chunk_axis = t.shape()[axis];
            if t.numel() > 0 {
                let (cube_count, cube_dim) = launch_grid_1d(t.numel());
                unsafe {
                    cat_copy_chunk_u32_kernel::launch_unchecked(
                        runtime.client(),
                        cube_count,
                        cube_dim,
                        BufferArg::from_raw_parts(t.handle().clone(), t.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                        chunk_axis as u32,
                        out_axis as u32,
                        inner as u32,
                        offset as u32,
                    );
                }
            }
            offset += chunk_axis;
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.constant_pad_nd.default`.
struct ConstantPadNdKernel;

impl OpKernel for ConstantPadNdKernel {
    fn name(&self) -> &'static str {
        "aten.constant_pad_nd.default"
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
        let rank = input.shape().len();
        if !attrs.ints.len().is_multiple_of(2) || attrs.ints.len() / 2 > rank {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("invalid pad spec {:?} for rank {rank}", attrs.ints),
            });
        }
        let mut out_shape = input.shape().to_vec();
        let mut pad_before = vec![0i32; rank];
        for pair_idx in 0..(attrs.ints.len() / 2) {
            let dim_idx = rank - 1 - pair_idx;
            let left = attrs.ints[2 * pair_idx];
            let right = attrs.ints[2 * pair_idx + 1];
            let new_len = (input.shape()[dim_idx] as i64) + left + right;
            if new_len < 0 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("padded dim {dim_idx} has negative size {new_len}"),
                });
            }
            out_shape[dim_idx] = new_len as usize;
            pad_before[dim_idx] = left as i32;
        }
        let pad_val_f64 = attrs.floats.first().copied().unwrap_or(0.0);
        let pad_word = encode_scalar_word(self.name(), pad_val_f64, input.dtype())?;
        let out = CubeTensor::empty(runtime, out_shape.clone(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let out_shape_u32 = to_u32_vec(self.name(), &out_shape)?;
        let in_shape_u32 = to_u32_vec(self.name(), input.shape())?;
        let in_strides_u32 = to_u32_vec(self.name(), input.strides())?;
        let out_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
        let in_h = runtime.upload_bytes(bytemuck::cast_slice(&in_shape_u32));
        let stride_h = runtime.upload_bytes(bytemuck::cast_slice(&in_strides_u32));
        let pad_h = runtime.upload_bytes(bytemuck::cast_slice(&pad_before));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            pad_nd_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(out_h, rank),
                BufferArg::from_raw_parts(in_h, rank),
                BufferArg::from_raw_parts(stride_h, rank),
                BufferArg::from_raw_parts(pad_h, rank),
                pad_word,
                rank,
            );
        }
        Ok(out)
    }
}

/// Reverses elements along axes flagged in `flip_mask` (`1` = flip, `0` = keep).
#[cube(launch_unchecked)]
fn flip_nd_u32_kernel(
    input: &[u32],
    out: &mut [u32],
    shape: &[u32],
    strides: &[u32],
    flip_mask: &[u32],
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut in_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            let src_coord = if flip_mask[dim_idx] != 0u32 {
                dim - 1u32 - coord
            } else {
                coord
            };
            in_idx += src_coord * strides[dim_idx];
        }

        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// [`OpKernel`] implementing `aten.flip.default`.
struct FlipKernel;

impl OpKernel for FlipKernel {
    fn name(&self) -> &'static str {
        "aten.flip.default"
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
        let rank = input.shape().len();
        if attrs.ints.is_empty() || input.numel() == 0 {
            return Ok(input.clone());
        }
        let mut mask = vec![0u32; rank];
        for &d in &attrs.ints {
            let axis = normalize_dim(self.name(), d, rank)?;
            mask[axis] = 1u32;
        }
        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        let shape_u32 = to_u32_vec(self.name(), input.shape())?;
        let strides_u32 = to_u32_vec(self.name(), input.strides())?;
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&shape_u32));
        let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&strides_u32));
        let mask_h = runtime.upload_bytes(bytemuck::cast_slice(&mask));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            flip_nd_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(shape_h, rank),
                BufferArg::from_raw_parts(strides_h, rank),
                BufferArg::from_raw_parts(mask_h, rank),
                rank,
            );
        }
        Ok(out)
    }
}

/// Registers all shape, view, slicing, concatenation, and padding `ATen` operators.
pub(crate) fn register_shape_ops(registry: &mut OpRegistry) {
    registry.register(ViewKernel);
    registry.register(UnsqueezeKernel);
    registry.register(SqueezeDimsKernel);
    registry.register(PermuteKernel);
    registry.register(ExpandKernel);
    registry.register(SliceKernel);
    registry.register(SliceScatterKernel);
    registry.register(CatKernel);
    registry.register(ConstantPadNdKernel);
    registry.register(FlipKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn view_permute_expand_slice_cat_pad_and_flip() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let x =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();

        // permute [2, 3] -> [3, 2]
        let p = reg
            .get("aten.permute.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1, 0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(p.shape(), &[3, 2]);
        assert_eq!(
            p.to_f32_vec(&rt).unwrap(),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );

        // slice dim=1, [1:3]
        let s = reg
            .get("aten.slice.Tensor")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1, 1, 3, 1],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(s.shape(), &[2, 2]);
        assert_eq!(s.to_f32_vec(&rt).unwrap(), vec![2.0, 3.0, 5.0, 6.0]);

        // flip dim=1
        let f = reg
            .get("aten.flip.default")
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
            f.to_f32_vec(&rt).unwrap(),
            vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0]
        );

        // cat along dim=0
        let c = reg
            .get("aten.cat.default")
            .unwrap()
            .execute(
                &rt,
                &[&x, &f],
                &OpAttrs {
                    ints: vec![0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(c.shape(), &[4, 3]);
        assert_eq!(
            c.to_f32_vec(&rt).unwrap()[0..6],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        // constant_pad_nd left=1 on last dim with value 9.0
        let pad = reg
            .get("aten.constant_pad_nd.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1, 0],
                    floats: vec![9.0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(pad.shape(), &[2, 4]);
        assert_eq!(
            pad.to_f32_vec(&rt).unwrap(),
            vec![9.0, 1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0]
        );

        // expand [1, 3] -> [2, 3]
        let row = CubeTensor::from_f32_slice(&rt, &[10.0, 20.0, 30.0], vec![1, 3]).unwrap();
        let ex = reg
            .get("aten.expand.default")
            .unwrap()
            .execute(
                &rt,
                &[&row],
                &OpAttrs {
                    ints: vec![2, 3],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(
            ex.to_f32_vec(&rt).unwrap(),
            vec![10.0, 20.0, 30.0, 10.0, 20.0, 30.0]
        );
    }

    #[test]
    fn permute_rejects_duplicate_and_out_of_range_dimensions() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let x = CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();

        for dims in [vec![0, 0], vec![0, 2]] {
            let result = PermuteKernel.execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: dims,
                    ..OpAttrs::default()
                },
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn expand_rejects_invalid_and_incompatible_dimensions() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let row = CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0], vec![1, 3]).unwrap();

        for dims in [vec![-2, 3], vec![2, 2], vec![-1, 1, 3]] {
            let result = ExpandKernel.execute(
                &rt,
                &[&row],
                &OpAttrs {
                    ints: dims,
                    ..OpAttrs::default()
                },
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn cat_rejects_mismatched_non_axis_dimensions() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let x = CubeTensor::from_f32_slice(&rt, &[1.0; 6], vec![2, 3]).unwrap();
        let y = CubeTensor::from_f32_slice(&rt, &[2.0; 8], vec![2, 4]).unwrap();

        let result = CatKernel.execute(
            &rt,
            &[&x, &y],
            &OpAttrs {
                ints: vec![0],
                ..OpAttrs::default()
            },
        );
        assert!(result.is_err());
    }
}
