//! Indexing, embedding, gather, scatter, and scatter-add `ATen` operator kernels.
//!
//! Includes race-free deterministic `index_put` accumulation (`embedding_dense_backward`)
//! that runs portably on Vulkan/SPIR-V without requiring floating-point atomics.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, creation::encode_scalar_word, elementwise::launch_grid_1d,
        normalize_dim, to_u32_vec, validate_arity, validate_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Embedding table lookup kernel: `out[i, d] = weight[indices[i], d]`.
#[cube(launch_unchecked)]
fn embedding_u32_kernel(weight: &[u32], indices: &[i32], out: &mut [u32], embed_dim: u32) {
    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let idx_i = pos / embed_dim;
        let d = pos % embed_dim;
        let row = indices[idx_i as usize] as u32;
        out[ABSOLUTE_POS] = weight[(row * embed_dim + d) as usize];
    }
}

/// General N-D gather along `axis`: `out[coords] = input[coords with axis = index[coords]]`.
#[cube(launch_unchecked)]
fn gather_u32_kernel(
    input: &[u32],
    index: &[i32],
    out: &mut [u32],
    out_shape: &[u32],
    in_strides: &[u32],
    #[comptime] rank: usize,
    #[comptime] axis: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut in_idx = 0u32;
        let gathered_coord = index[ABSOLUTE_POS] as u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            if dim_idx == axis {
                in_idx += gathered_coord * in_strides[dim_idx];
            } else {
                in_idx += coord * in_strides[dim_idx];
            }
        }

        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// Copies a 32-bit word buffer verbatim.
#[cube(launch_unchecked)]
fn copy_u32_kernel(src: &[u32], dst: &mut [u32]) {
    if ABSOLUTE_POS < dst.len() {
        dst[ABSOLUTE_POS] = src[ABSOLUTE_POS];
    }
}

/// Scatters a constant 32-bit `value` into `out` at positions specified by `index` along `axis`.
#[cube(launch_unchecked)]
fn scatter_value_u32_kernel(
    index: &[i32],
    out: &mut [u32],
    idx_shape: &[u32],
    out_strides: &[u32],
    value: u32,
    #[comptime] rank: usize,
    #[comptime] axis: usize,
) {
    if ABSOLUTE_POS < index.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut out_idx = 0u32;
        let target_coord = index[ABSOLUTE_POS] as u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = idx_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            if dim_idx == axis {
                out_idx += target_coord * out_strides[dim_idx];
            } else {
                out_idx += coord * out_strides[dim_idx];
            }
        }

        out[out_idx as usize] = value;
    }
}

/// Deterministic, race-free 2-D row scatter-add kernel for `aten.index_put.default`
/// (`accumulate=True`), used by `embedding_dense_backward`:
/// `out[row, d] = base[row, d] + sum_{k : indices[k] == row} values[k, d]`.
#[cube(launch_unchecked)]
fn index_put_row_accumulate_f32_kernel(
    base: &[f32],
    bucket_offsets: &[u32],
    bucket_indices: &[u32],
    values: &[f32],
    out: &mut [f32],
    dims: &[u32],
) {
    let embed_dim = dims[0];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let row = pos / embed_dim;
        let d = pos % embed_dim;
        let mut acc = base[ABSOLUTE_POS];
        for bucket_pos in bucket_offsets[row as usize]..bucket_offsets[row as usize + 1] {
            let k = bucket_indices[bucket_pos as usize];
            acc += values[(k * embed_dim + d) as usize];
        }
        out[ABSOLUTE_POS] = acc;
    }
}

/// Selects slices along `axis` using a 1-D `index` tensor (`aten.index_select.default`).
#[cube(launch_unchecked)]
fn index_select_u32_kernel(input: &[u32], index: &[i32], out: &mut [u32], dims: &[u32]) {
    let out_axis = dims[0];
    let in_axis = dims[1];
    let inner = dims[2];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let inner_i = pos % inner;
        let tmp = pos / inner;
        let out_a = tmp % out_axis;
        let outer_i = tmp / out_axis;
        let mut src_a = index[out_a as usize];
        if src_a < 0i32 {
            src_a += in_axis as i32;
        }
        let in_idx = (outer_i * in_axis + (src_a as u32)) * inner + inner_i;
        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// 2-index advanced gather kernel: `out[k, d] = input[idx0[k], idx1[k], d]`.
#[cube(launch_unchecked)]
fn index_2d_u32_kernel(input: &[u32], idx0: &[i32], idx1: &[i32], out: &mut [u32], dims: &[u32]) {
    let dim1 = dims[0];
    let inner = dims[1];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let k = pos / inner;
        let d = pos % inner;
        let i0 = idx0[k as usize] as u32;
        let i1 = idx1[k as usize] as u32;
        let in_idx = (i0 * dim1 + i1) * inner + d;
        out[ABSOLUTE_POS] = input[in_idx as usize];
    }
}

/// 2-index scatter kernel: `out[idx0[k], idx1[k], d] = values[k, d]`.
#[cube(launch_unchecked)]
fn index_put_2d_overwrite_u32_kernel(
    idx0: &[i32],
    idx1: &[i32],
    values: &[u32],
    out: &mut [u32],
    dims: &[u32],
) {
    let dim1 = dims[0];
    let inner = dims[1];

    if ABSOLUTE_POS < values.len() {
        let pos = ABSOLUTE_POS as u32;
        let k = pos / inner;
        let d = pos % inner;
        let i0 = idx0[k as usize] as u32;
        let i1 = idx1[k as usize] as u32;
        let out_idx = (i0 * dim1 + i1) * inner + d;
        out[out_idx as usize] = values[ABSOLUTE_POS];
    }
}

/// Deterministic 2-D row overwrite kernel for `aten.index_put.default` (`accumulate=False`).
#[cube(launch_unchecked)]
fn index_put_row_overwrite_f32_kernel(
    base: &[f32],
    bucket_offsets: &[u32],
    bucket_indices: &[u32],
    values: &[f32],
    out: &mut [f32],
    dims: &[u32],
) {
    let embed_dim = dims[0];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let row = pos / embed_dim;
        let d = pos % embed_dim;
        let mut val = base[ABSOLUTE_POS];
        for bucket_pos in bucket_offsets[row as usize]..bucket_offsets[row as usize + 1] {
            let k = bucket_indices[bucket_pos as usize];
            val = values[(k * embed_dim + d) as usize];
        }
        out[ABSOLUTE_POS] = val;
    }
}

fn validated_indices(
    op: &str,
    runtime: &dyn ComputeRuntime,
    index: &CubeTensor,
    axis_size: usize,
    label: &str,
    allow_negative: bool,
) -> Result<Vec<i32>> {
    if !matches!(index.dtype(), DType::I32 | DType::I64) {
        return Err(CubeTorchError::UnsupportedDType {
            dtype: format!(
                "{} ({op} {label} must be int32/int64)",
                index.dtype().canonical_name()
            ),
        });
    }

    // shortcut: host validation adds index readback; use checked device kernels if it dominates.
    let byte_len = index
        .numel()
        .checked_mul(std::mem::size_of::<i32>())
        .ok_or_else(|| CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!("{label} byte length overflows usize"),
        })?;
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    let bytes = runtime.download_bytes(index.handle().clone())?;
    if bytes.len() < byte_len {
        return Err(CubeTorchError::InvalidBufferSize {
            expected_bytes: byte_len,
            actual_bytes: bytes.len(),
        });
    }
    let axis_size = i64::try_from(axis_size).map_err(|_| CubeTorchError::ShapeMismatch {
        op: op.to_string(),
        detail: format!("indexed dimension size {axis_size} exceeds i64"),
    })?;

    bytes[..byte_len]
        .as_chunks::<{ std::mem::size_of::<i32>() }>()
        .0
        .iter()
        .enumerate()
        .map(|(position, word)| {
            let value = i32::from_ne_bytes(*word);
            let normalized = if allow_negative && value < 0 {
                i64::from(value) + axis_size
            } else {
                i64::from(value)
            };
            if normalized < 0 || normalized >= axis_size {
                return Err(CubeTorchError::ShapeMismatch {
                    op: op.to_string(),
                    detail: format!(
                        "{label}[{position}] = {value} is out of range for dimension of size {axis_size}"
                    ),
                });
            }
            i32::try_from(normalized).map_err(|_| CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: format!("normalized {label}[{position}] = {normalized} exceeds i32"),
            })
        })
        .collect()
}

fn stable_row_buckets(op: &str, indices: &[i32], rows: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    let offsets_len = rows
        .checked_add(1)
        .ok_or_else(|| CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: "row bucket offset length overflows usize".to_string(),
        })?;
    let mut offsets = vec![0u32; offsets_len];
    for &row in indices {
        let count = &mut offsets[row as usize + 1];
        *count = count
            .checked_add(1)
            .ok_or_else(|| CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: "row bucket count exceeds u32".to_string(),
            })?;
    }
    for row in 0..rows {
        offsets[row + 1] = offsets[row + 1].checked_add(offsets[row]).ok_or_else(|| {
            CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: "row bucket offset exceeds u32".to_string(),
            }
        })?;
    }

    let mut cursors = offsets.clone();
    let mut bucket_indices = vec![0u32; indices.len()];
    for (position, &row) in indices.iter().enumerate() {
        let row = row as usize;
        bucket_indices[cursors[row] as usize] =
            u32::try_from(position).map_err(|_| CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: "index position exceeds u32".to_string(),
            })?;
        cursors[row] += 1;
    }
    Ok((offsets, bucket_indices))
}

/// [`OpKernel`] implementing `aten.embedding.default`.
struct EmbeddingKernel;

impl OpKernel for EmbeddingKernel {
    fn name(&self) -> &'static str {
        "aten.embedding.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_contiguous(self.name(), inputs)?;
        let weight = inputs[0];
        let indices = inputs[1];

        if weight.shape().len() != 2 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("weight must be 2-D, got {:?}", weight.shape()),
            });
        }
        let normalized = validated_indices(
            self.name(),
            runtime,
            indices,
            weight.shape()[0],
            "indices",
            false,
        )?;
        let embed_dim = weight.shape()[1];
        let mut out_shape = indices.shape().to_vec();
        out_shape.push(embed_dim);
        let out = CubeTensor::empty(runtime, out_shape, weight.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let indices_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            embedding_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(weight.handle().clone(), weight.numel()),
                BufferArg::from_raw_parts(indices_h, indices.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                embed_dim as u32,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.gather.default`.
struct GatherKernel;

impl OpKernel for GatherKernel {
    fn name(&self) -> &'static str {
        "aten.gather.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let index = inputs[1];
        let rank = input.shape().len();
        if index.shape().len() != rank {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("input rank {rank} != index rank {}", index.shape().len()),
            });
        }
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, rank)?;
        for dim_idx in 0..rank {
            if dim_idx != axis && index.shape()[dim_idx] > input.shape()[dim_idx] {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "index shape {:?} exceeds input shape {:?} outside gather axis {axis}",
                        index.shape(),
                        input.shape()
                    ),
                });
            }
        }
        let normalized = validated_indices(
            self.name(),
            runtime,
            index,
            input.shape()[axis],
            "index",
            false,
        )?;
        let out = CubeTensor::empty(runtime, index.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let out_shape_u32 = to_u32_vec(self.name(), out.shape())?;
        let in_strides_u32 = to_u32_vec(self.name(), input.strides())?;
        let index_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized));
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
        let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&in_strides_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            gather_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(index_h, index.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(shape_h, rank),
                BufferArg::from_raw_parts(strides_h, rank),
                rank,
                axis,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.scatter.value`.
struct ScatterValueKernel;

impl OpKernel for ScatterValueKernel {
    fn name(&self) -> &'static str {
        "aten.scatter.value"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_contiguous(self.name(), inputs)?;
        let base = inputs[0];
        let index = inputs[1];
        let rank = base.shape().len();
        if index.shape().len() != rank {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("base rank {rank} != index rank {}", index.shape().len()),
            });
        }
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, rank)?;
        if index
            .shape()
            .iter()
            .zip(base.shape())
            .any(|(&index_dim, &base_dim)| index_dim > base_dim)
        {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "index shape {:?} exceeds base shape {:?}",
                    index.shape(),
                    base.shape()
                ),
            });
        }
        let normalized = validated_indices(
            self.name(),
            runtime,
            index,
            base.shape()[axis],
            "index",
            false,
        )?;
        let value = attrs.floats.first().copied().unwrap_or(0.0);
        let word = encode_scalar_word(self.name(), value, base.dtype())?;

        let out = CubeTensor::empty(runtime, base.shape().to_vec(), base.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        // First copy base -> out
        let (cc_copy, cd_copy) = launch_grid_1d(out.numel());
        unsafe {
            copy_u32_kernel::launch_unchecked(
                runtime.client(),
                cc_copy,
                cd_copy,
                BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
            );
        }

        if index.numel() == 0 {
            return Ok(out);
        }

        let idx_shape_u32 = to_u32_vec(self.name(), index.shape())?;
        let out_strides_u32 = to_u32_vec(self.name(), out.strides())?;
        let index_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized));
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&idx_shape_u32));
        let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&out_strides_u32));
        let (cc_sc, cd_sc) = launch_grid_1d(index.numel());
        unsafe {
            scatter_value_u32_kernel::launch_unchecked(
                runtime.client(),
                cc_sc,
                cd_sc,
                BufferArg::from_raw_parts(index_h, index.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(shape_h, rank),
                BufferArg::from_raw_parts(strides_h, rank),
                word,
                rank,
                axis,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.index_select.default`.
struct IndexSelectKernel;

impl OpKernel for IndexSelectKernel {
    fn name(&self) -> &'static str {
        "aten.index_select.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_contiguous(self.name(), inputs)?;
        let input = inputs[0];
        let index = inputs[1];
        if index.shape().len() != 1 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("index must be 1-D, got {:?}", index.shape()),
            });
        }
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, input.shape().len())?;
        let out_axis = index.numel();
        let in_axis = input.shape()[axis];
        let inner: usize = input.shape()[axis + 1..].iter().product();
        let normalized = validated_indices(self.name(), runtime, index, in_axis, "index", true)?;

        let mut out_shape = input.shape().to_vec();
        out_shape[axis] = out_axis;
        let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let dims_u32 = to_u32_vec(self.name(), &[out_axis, in_axis, inner])?;
        let index_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized));
        let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            index_select_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(index_h, index.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(dims_h, dims_u32.len()),
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.index.Tensor` for 1 or 2 leading index tensors.
struct IndexTensorKernel;

impl OpKernel for IndexTensorKernel {
    fn name(&self) -> &'static str {
        "aten.index.Tensor"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_contiguous(self.name(), inputs)?;
        if inputs.len() == 2 {
            // Single index tensor on axis 0 -> identical to embedding/row lookup.
            let input = inputs[0];
            let idx0 = inputs[1];
            if input.shape().is_empty() {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: "indexed tensor must have rank >= 1".to_string(),
                });
            }
            let normalized =
                validated_indices(self.name(), runtime, idx0, input.shape()[0], "idx0", true)?;
            let inner: usize = input.shape()[1..].iter().product();
            let mut out_shape = idx0.shape().to_vec();
            out_shape.extend_from_slice(&input.shape()[1..]);
            let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let inner_u32 = u32::try_from(inner).map_err(|_| CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("trailing dimension {inner} exceeds u32"),
            })?;
            let idx0_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                embedding_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(idx0_h, idx0.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    inner_u32,
                );
            }
            return Ok(out);
        }
        if inputs.len() == 3 {
            let input = inputs[0];
            let idx0 = inputs[1];
            let idx1 = inputs[2];
            if input.shape().len() < 2 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!("2-index gather requires rank >= 2, got {:?}", input.shape()),
                });
            }
            if idx0.shape() != idx1.shape() {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "2-index gather requires equal index shapes, got {:?} and {:?}",
                        idx0.shape(),
                        idx1.shape()
                    ),
                });
            }
            let normalized0 =
                validated_indices(self.name(), runtime, idx0, input.shape()[0], "idx0", true)?;
            let normalized1 =
                validated_indices(self.name(), runtime, idx1, input.shape()[1], "idx1", true)?;
            let dim1 = input.shape()[1];
            let inner: usize = input.shape()[2..].iter().product();
            let mut out_shape = idx0.shape().to_vec();
            out_shape.extend_from_slice(&input.shape()[2..]);
            let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let dims_u32 = to_u32_vec(self.name(), &[dim1, inner])?;
            let idx0_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized0));
            let idx1_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized1));
            let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                index_2d_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(idx0_h, idx0.numel()),
                    BufferArg::from_raw_parts(idx1_h, idx1.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(dims_h, dims_u32.len()),
                );
            }
            return Ok(out);
        }
        Err(CubeTorchError::InvalidArity {
            op: self.name().to_string(),
            expected: 3,
            actual: inputs.len(),
        })
    }
}

/// [`OpKernel`] implementing `aten.index_put.default` for 1-index row scatter/accumulate
/// and 2-index `(bi, ti)` overwrite.
struct IndexPutKernel;

impl OpKernel for IndexPutKernel {
    fn name(&self) -> &'static str {
        "aten.index_put.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_contiguous(self.name(), inputs)?;
        if inputs.len() == 4 {
            // 2-index overwrite: (base, idx0, idx1, values)
            if attrs.flag {
                return Err(CubeTorchError::UnsupportedOp {
                    op: "aten.index_put.default with two indices and accumulate=true".to_string(),
                });
            }
            let base = inputs[0];
            let idx0 = inputs[1];
            let idx1 = inputs[2];
            let values = inputs[3];
            if base.shape().len() < 2 {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "2-index index_put requires rank >= 2, got {:?}",
                        base.shape()
                    ),
                });
            }
            if idx0.shape() != idx1.shape() {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "2-index index_put requires equal index shapes, got {:?} and {:?}",
                        idx0.shape(),
                        idx1.shape()
                    ),
                });
            }
            let normalized0 =
                validated_indices(self.name(), runtime, idx0, base.shape()[0], "idx0", true)?;
            let normalized1 =
                validated_indices(self.name(), runtime, idx1, base.shape()[1], "idx1", true)?;
            let mut expected_values_shape = idx0.shape().to_vec();
            expected_values_shape.extend_from_slice(&base.shape()[2..]);
            if values.shape() != expected_values_shape {
                return Err(CubeTorchError::ShapeMismatch {
                    op: self.name().to_string(),
                    detail: format!(
                        "values shape {:?} != expected {:?} for index and base shapes",
                        values.shape(),
                        expected_values_shape
                    ),
                });
            }

            let dim1 = base.shape()[1];
            let inner: usize = base.shape()[2..].iter().product();
            let out = CubeTensor::empty(runtime, base.shape().to_vec(), base.dtype())?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let (cc_copy, cd_copy) = launch_grid_1d(out.numel());
            unsafe {
                copy_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cc_copy,
                    cd_copy,
                    BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            }
            if values.numel() > 0 {
                let dims_u32 = to_u32_vec(self.name(), &[dim1, inner])?;
                let idx0_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized0));
                let idx1_h = runtime.upload_bytes(bytemuck::cast_slice(&normalized1));
                let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
                let (cc_put, cd_put) = launch_grid_1d(values.numel());
                unsafe {
                    index_put_2d_overwrite_u32_kernel::launch_unchecked(
                        runtime.client(),
                        cc_put,
                        cd_put,
                        BufferArg::from_raw_parts(idx0_h, idx0.numel()),
                        BufferArg::from_raw_parts(idx1_h, idx1.numel()),
                        BufferArg::from_raw_parts(values.handle().clone(), values.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                        BufferArg::from_raw_parts(dims_h, dims_u32.len()),
                    );
                }
            }
            return Ok(out);
        }
        validate_arity(self.name(), inputs, 3)?;
        let base = inputs[0];
        let indices = inputs[1];
        let values = inputs[2];

        if !base.dtype().is_float() || !values.dtype().is_float() {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} / {}",
                    base.dtype().canonical_name(),
                    values.dtype().canonical_name()
                ),
            });
        }
        if base.shape().is_empty() {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: "base tensor must have rank >= 1".to_string(),
            });
        }

        let embed_dim: usize = base.shape()[1..].iter().product();
        let mut expected_values_shape = indices.shape().to_vec();
        expected_values_shape.extend_from_slice(&base.shape()[1..]);
        if values.shape() != expected_values_shape {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "values shape {:?} != expected {:?} for row index_put",
                    values.shape(),
                    expected_values_shape
                ),
            });
        }
        let normalized = validated_indices(
            self.name(),
            runtime,
            indices,
            base.shape()[0],
            "indices",
            true,
        )?;

        let out = CubeTensor::empty(runtime, base.shape().to_vec(), base.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let (bucket_offsets, bucket_indices) =
            stable_row_buckets(self.name(), &normalized, base.shape()[0])?;
        let dims_u32 = to_u32_vec(self.name(), &[embed_dim])?;
        let bucket_offsets_h = runtime.upload_bytes(bytemuck::cast_slice(&bucket_offsets));
        let bucket_indices_h = runtime.upload_bytes(bytemuck::cast_slice(&bucket_indices));
        let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        if attrs.flag {
            unsafe {
                index_put_row_accumulate_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                    BufferArg::from_raw_parts(bucket_offsets_h, bucket_offsets.len()),
                    BufferArg::from_raw_parts(bucket_indices_h, bucket_indices.len()),
                    BufferArg::from_raw_parts(values.handle().clone(), values.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(dims_h, dims_u32.len()),
                );
            }
        } else {
            unsafe {
                index_put_row_overwrite_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                    BufferArg::from_raw_parts(bucket_offsets_h, bucket_offsets.len()),
                    BufferArg::from_raw_parts(bucket_indices_h, bucket_indices.len()),
                    BufferArg::from_raw_parts(values.handle().clone(), values.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(dims_h, dims_u32.len()),
                );
            }
        }
        Ok(out)
    }
}

/// Registers all indexing, embedding, gather, and scatter `ATen` operators in `registry`.
pub(crate) fn register_indexing_ops(registry: &mut OpRegistry) {
    registry.register(EmbeddingKernel);
    registry.register(GatherKernel);
    registry.register(ScatterValueKernel);
    registry.register(IndexSelectKernel);
    registry.register(IndexTensorKernel);
    registry.register(IndexPutKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn embedding_index_select_and_index_put_accumulate() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let weight =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let idx = CubeTensor::from_i32_device_slice(&rt, &[2, 0, 2], vec![3], DType::I64).unwrap();

        let emb = reg
            .get("aten.embedding.default")
            .unwrap()
            .execute(&rt, &[&weight, &idx], &OpAttrs::default())
            .unwrap();
        assert_eq!(emb.shape(), &[3, 2]);
        assert_eq!(
            emb.to_f32_vec(&rt).unwrap(),
            vec![5.0, 6.0, 1.0, 2.0, 5.0, 6.0]
        );

        // Accumulate gradients into zeros [3, 2] at rows [2, 0, 2]
        let base = CubeTensor::from_f32_slice(&rt, &[0.0; 6], vec![3, 2]).unwrap();
        let vals = CubeTensor::from_f32_slice(&rt, &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0], vec![3, 2])
            .unwrap();
        let acc = reg
            .get("aten.index_put.default")
            .unwrap()
            .execute(
                &rt,
                &[&base, &idx, &vals],
                &OpAttrs {
                    flag: true,
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(
            acc.to_f32_vec(&rt).unwrap(),
            vec![2.0, 20.0, 0.0, 0.0, 4.0, 40.0]
        );
    }

    #[test]
    fn stable_row_buckets_preserve_duplicate_order() {
        let (offsets, indices) = stable_row_buckets("test", &[2, 0, 2, 3, 0], 4).unwrap();
        assert_eq!(offsets, vec![0, 2, 2, 4, 5]);
        assert_eq!(indices, vec![1, 4, 0, 2, 3]);
    }

    #[test]
    fn negative_advanced_indices_and_duplicate_accumulation() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();
        let weight =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let rows = CubeTensor::from_i32_device_slice(&rt, &[-1, 0], vec![2], DType::I64).unwrap();

        let selected = reg
            .get("aten.index_select.default")
            .unwrap()
            .execute(&rt, &[&weight, &rows], &OpAttrs::default())
            .unwrap();
        assert_eq!(selected.to_f32_vec(&rt).unwrap(), vec![5.0, 6.0, 1.0, 2.0]);

        let gathered = reg
            .get("aten.index.Tensor")
            .unwrap()
            .execute(&rt, &[&weight, &rows], &OpAttrs::default())
            .unwrap();
        assert_eq!(gathered.to_f32_vec(&rt).unwrap(), vec![5.0, 6.0, 1.0, 2.0]);

        let cols = CubeTensor::from_i32_device_slice(&rt, &[1, -2], vec![2], DType::I32).unwrap();
        let gathered_2d = reg
            .get("aten.index.Tensor")
            .unwrap()
            .execute(&rt, &[&weight, &rows, &cols], &OpAttrs::default())
            .unwrap();
        assert_eq!(gathered_2d.to_f32_vec(&rt).unwrap(), vec![6.0, 1.0]);

        let base = CubeTensor::from_f32_slice(&rt, &[0.0; 6], vec![3, 2]).unwrap();
        let put_values = CubeTensor::from_f32_slice(&rt, &[7.0, 8.0], vec![2]).unwrap();
        let put_2d = reg
            .get("aten.index_put.default")
            .unwrap()
            .execute(
                &rt,
                &[&base, &rows, &cols, &put_values],
                &OpAttrs::default(),
            )
            .unwrap();
        assert_eq!(
            put_2d.to_f32_vec(&rt).unwrap(),
            vec![8.0, 0.0, 0.0, 0.0, 0.0, 7.0]
        );

        let duplicate_rows =
            CubeTensor::from_i32_device_slice(&rt, &[-1, 0, -1], vec![3], DType::I64).unwrap();
        let vals = CubeTensor::from_f32_slice(&rt, &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0], vec![3, 2])
            .unwrap();
        let acc = reg
            .get("aten.index_put.default")
            .unwrap()
            .execute(
                &rt,
                &[&base, &duplicate_rows, &vals],
                &OpAttrs {
                    flag: true,
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(
            acc.to_f32_vec(&rt).unwrap(),
            vec![2.0, 20.0, 0.0, 0.0, 4.0, 40.0]
        );

        let err = reg
            .get("aten.index_put.default")
            .unwrap()
            .execute(
                &rt,
                &[&base, &rows, &cols, &put_values],
                &OpAttrs {
                    flag: true,
                    ..OpAttrs::default()
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("two indices and accumulate=true"));
    }

    #[test]
    fn out_of_range_indices_are_rejected() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();
        let input =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]).unwrap();
        let bad = CubeTensor::from_i32_device_slice(&rt, &[3], vec![1], DType::I64).unwrap();
        let bad_2d = CubeTensor::from_i32_device_slice(&rt, &[3], vec![1, 1], DType::I64).unwrap();
        let axis0 = OpAttrs {
            ints: vec![0],
            ..OpAttrs::default()
        };

        let errors = [
            reg.get("aten.embedding.default")
                .unwrap()
                .execute(&rt, &[&input, &bad], &OpAttrs::default())
                .unwrap_err(),
            reg.get("aten.gather.default")
                .unwrap()
                .execute(&rt, &[&input, &bad_2d], &axis0)
                .unwrap_err(),
            reg.get("aten.scatter.value")
                .unwrap()
                .execute(&rt, &[&input, &bad_2d], &axis0)
                .unwrap_err(),
            reg.get("aten.index_select.default")
                .unwrap()
                .execute(&rt, &[&input, &bad], &axis0)
                .unwrap_err(),
        ];
        for err in errors {
            assert!(err.to_string().contains("out of range"), "{err}");
        }
    }
}
