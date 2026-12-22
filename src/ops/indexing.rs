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
    indices: &[i32],
    values: &[f32],
    out: &mut [f32],
    dims: &[u32],
) {
    let n_idx = dims[0];
    let embed_dim = dims[1];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let row = (pos / embed_dim) as i32;
        let d = pos % embed_dim;
        let mut acc = base[ABSOLUTE_POS];
        for k in 0..n_idx {
            if indices[k as usize] == row {
                acc += values[(k * embed_dim + d) as usize];
            }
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
    indices: &[i32],
    values: &[f32],
    out: &mut [f32],
    dims: &[u32],
) {
    let n_idx = dims[0];
    let embed_dim = dims[1];

    if ABSOLUTE_POS < out.len() {
        let pos = ABSOLUTE_POS as u32;
        let row = (pos / embed_dim) as i32;
        let d = pos % embed_dim;
        let mut val = base[ABSOLUTE_POS];
        for k in 0..n_idx {
            if indices[k as usize] == row {
                val = values[(k * embed_dim + d) as usize];
            }
        }
        out[ABSOLUTE_POS] = val;
    }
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
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} (embedding indices must be int32/int64)",
                    indices.dtype().canonical_name()
                ),
            });
        }

        let embed_dim = weight.shape()[1];
        let mut out_shape = indices.shape().to_vec();
        out_shape.push(embed_dim);
        let out = CubeTensor::empty(runtime, out_shape, weight.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            embedding_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(weight.handle().clone(), weight.numel()),
                BufferArg::from_raw_parts(indices.handle().clone(), indices.numel()),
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
        let out = CubeTensor::empty(runtime, index.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let out_shape_u32 = to_u32_vec(self.name(), out.shape())?;
        let in_strides_u32 = to_u32_vec(self.name(), input.strides())?;
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
        let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&in_strides_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            gather_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(index.handle().clone(), index.numel()),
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
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, rank)?;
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
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&idx_shape_u32));
        let strides_h = runtime.upload_bytes(bytemuck::cast_slice(&out_strides_u32));
        let (cc_sc, cd_sc) = launch_grid_1d(index.numel());
        unsafe {
            scatter_value_u32_kernel::launch_unchecked(
                runtime.client(),
                cc_sc,
                cd_sc,
                BufferArg::from_raw_parts(index.handle().clone(), index.numel()),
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
        let dim = attrs.ints.first().copied().unwrap_or(0);
        let axis = normalize_dim(self.name(), dim, input.shape().len())?;
        let out_axis = index.numel();
        let in_axis = input.shape()[axis];
        let inner: usize = input.shape()[axis + 1..].iter().product();

        let mut out_shape = input.shape().to_vec();
        out_shape[axis] = out_axis;
        let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let dims_u32 = to_u32_vec(self.name(), &[out_axis, in_axis, inner])?;
        let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            index_select_u32_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(index.handle().clone(), index.numel()),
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
            let inner: usize = input.shape()[1..].iter().product();
            let mut out_shape = idx0.shape().to_vec();
            out_shape.extend_from_slice(&input.shape()[1..]);
            let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                embedding_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(idx0.handle().clone(), idx0.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    inner as u32,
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
            let dim1 = input.shape()[1];
            let inner: usize = input.shape()[2..].iter().product();
            let mut out_shape = idx0.shape().to_vec();
            out_shape.extend_from_slice(&input.shape()[2..]);
            let out = CubeTensor::empty(runtime, out_shape, input.dtype())?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let dims_u32 = to_u32_vec(self.name(), &[dim1, inner])?;
            let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                index_2d_u32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(idx0.handle().clone(), idx0.numel()),
                    BufferArg::from_raw_parts(idx1.handle().clone(), idx1.numel()),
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
            let base = inputs[0];
            let idx0 = inputs[1];
            let idx1 = inputs[2];
            let values = inputs[3];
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
                let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
                let (cc_put, cd_put) = launch_grid_1d(values.numel());
                unsafe {
                    index_put_2d_overwrite_u32_kernel::launch_unchecked(
                        runtime.client(),
                        cc_put,
                        cd_put,
                        BufferArg::from_raw_parts(idx0.handle().clone(), idx0.numel()),
                        BufferArg::from_raw_parts(idx1.handle().clone(), idx1.numel()),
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

        let n_idx = indices.numel();
        let embed_dim: usize = base.shape()[1..].iter().product();
        if values.numel() != n_idx * embed_dim {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "values numel {} != indices.numel() ({n_idx}) * trailing_dim ({embed_dim})",
                    values.numel()
                ),
            });
        }

        let out = CubeTensor::empty(runtime, base.shape().to_vec(), base.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let dims_u32 = to_u32_vec(self.name(), &[n_idx, embed_dim])?;
        let dims_h = runtime.upload_bytes(bytemuck::cast_slice(&dims_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        if attrs.flag {
            unsafe {
                index_put_row_accumulate_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(base.handle().clone(), base.numel()),
                    BufferArg::from_raw_parts(indices.handle().clone(), n_idx),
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
                    BufferArg::from_raw_parts(indices.handle().clone(), n_idx),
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
}
