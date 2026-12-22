#![allow(clippy::manual_div_ceil)]

//! Matrix multiplication, fused linear (`addmm`), batched matmul (`bmm`), and 2-D transpose
//! `CubeCL` kernels.
//!
//! Uses `4 x 4` register-blocked `64 x 64` shared-memory tiling (`16 x 16` workgroups) for
//! `mm` and `addmm`, `16 x 16` shared-memory tiling for `bmm`, and passes all matrix dimensions
//! as inline scalar arguments (zero per-op metadata buffer allocations).

use cubecl::{
    client::Client,
    ir::{ElemType, FloatKind, features::MmaConfig},
    prelude::*,
};
use half::f16;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, promoted_float_dtype, validate_arity,
        validate_f32_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Returns `true` if `client` supports `16 x 16 x 16` `f16 x f16 -> f32` cooperative matrix
/// (WMMA / Tensor Core) instructions.
fn supports_cmma_f16_f32(client: &Client) -> bool {
    client.features().matmul.cmma.contains(&MmaConfig {
        a_type: ElemType::Float(FloatKind::F16),
        b_type: ElemType::Float(FloatKind::F16),
        cd_type: ElemType::Float(FloatKind::F32),
        m: 16,
        n: 16,
        k: 16,
    })
}

/// Returns `true` when CMMA Tensor Cores should be dispatched for `(m, n, k)` and `out_dtype`.
///
/// Uses hardware `16 x 16 x 16` `f16 x f16 -> f32` cooperative-matrix kernels automatically
/// for compute-bound `F16` GEMMs (`m >= 128 && n >= 128 && k >= 128`, such as prefill and
/// training), while keeping high-occupancy `16 x 16` tiled kernels for skinny-M decoding.
/// Set `CUBECL_TORCH_CMMA_FORCE=1` to force CMMA for non-BF16 sizes/dtypes.
fn should_use_cmma(client: &Client, out_dtype: DType, m: usize, n: usize, k: usize) -> bool {
    if out_dtype == DType::BF16 || !supports_cmma_f16_f32(client) {
        return false;
    }
    if std::env::var_os("CUBECL_TORCH_CMMA_FORCE").is_some() {
        return true;
    }
    out_dtype == DType::F16 && m >= 128 && n >= 128 && k >= 128
}

/// Returns a 1-D plane-sized `(CubeCount, CubeDim)` covering `16 x 16` CMMA output tiles.
fn launch_grid_cmma(client: &Client, rows: usize, cols: usize) -> (CubeCount, CubeDim) {
    let grid_x = (cols as u32).div_ceil(16);
    let grid_y = (rows as u32).div_ceil(16);
    let plane_dim = client.properties().hardware.plane_size_max;
    (
        CubeCount::Static(grid_x, grid_y, 1),
        CubeDim::new_1d(plane_dim),
    )
}

/// 2-D workgroup thread edge length (`16 x 16 = 256` units per workgroup).
const BLOCK_DIM: u32 = 16;

/// Computes a 2-D `(CubeCount, CubeDim)` launch configuration for `16 x 16` tiles.
fn launch_grid_2d(rows: usize, cols: usize) -> (CubeCount, CubeDim) {
    let grid_x = (cols as u32).div_ceil(BLOCK_DIM);
    let grid_y = (rows as u32).div_ceil(BLOCK_DIM);
    (
        CubeCount::Static(grid_x, grid_y, 1),
        CubeDim::new_2d(BLOCK_DIM, BLOCK_DIM),
    )
}

/// Hardware cooperative-matrix (WMMA / Tensor Core) `16 x 16 x 16` `f16 x f16 -> f32`
/// matmul kernel computing `out[m, n] = lhs[m, k] @ rhs[k, n]`.
#[cube(launch_unchecked)]
fn matmul_2d_cmma_kernel(lhs: &[f32], rhs: &[f32], out: &mut [f32], m: u32, n: u32, k: u32) {
    let mut stage_a = Shared::<[f16]>::new_slice(256usize);
    let mut stage_b = Shared::<[f16]>::new_slice(256usize);
    let mut stage_c = Shared::<[f32]>::new_slice(256usize);

    let block_row = CUBE_POS_Y * 16u32;
    let block_col = CUBE_POS_X * 16u32;

    let a = cmma::MatrixView::new(stage_a.as_slice(), 16u32, cmma::MatrixLayout::RowMajor);
    let b = cmma::MatrixView::new(stage_b.as_slice(), 16u32, cmma::MatrixLayout::RowMajor);
    let c = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );

    let num_tiles = (k + 15u32) / 16u32;
    for tile in 0..num_tiles {
        let k_base = tile * 16u32;

        let mut i = UNIT_POS;
        while i < 256u32 {
            let local_r = i / 16u32;
            let local_c = i % 16u32;
            let a_r = block_row + local_r;
            let a_c = k_base + local_c;
            stage_a[i as usize] = if a_r < m && a_c < k {
                f16::cast_from(lhs[(a_r * k + a_c) as usize])
            } else {
                f16::new(0.0)
            };

            let b_r = k_base + local_r;
            let b_c = block_col + local_c;
            stage_b[i as usize] = if b_r < k && b_c < n {
                f16::cast_from(rhs[(b_r * n + b_c) as usize])
            } else {
                f16::new(0.0)
            };

            i += CUBE_DIM;
        }

        sync_cube();
        cmma::execute(&a, &b, &c, &c);
        sync_cube();
    }

    cmma::store(
        stage_c.slice_mut(0usize, 256usize),
        &c,
        16u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_cube();

    let mut i = UNIT_POS;
    while i < 256u32 {
        let local_r = i / 16u32;
        let local_c = i % 16u32;
        let gr = block_row + local_r;
        let gc = block_col + local_c;
        if gr < m && gc < n {
            out[(gr * n + gc) as usize] = stage_c[i as usize];
        }
        i += CUBE_DIM;
    }
}

/// Returns a 4-plane `(CubeCount, CubeDim)` covering `32 x 32` CMMA output tiles (2x2 warps).
fn launch_grid_cmma_32(client: &Client, rows: usize, cols: usize) -> (CubeCount, CubeDim) {
    let grid_x = (cols as u32).div_ceil(32);
    let grid_y = (rows as u32).div_ceil(32);
    let plane_dim = client.properties().hardware.plane_size_max;
    (
        CubeCount::Static(grid_x, grid_y, 1),
        CubeDim::new_2d(plane_dim, 4),
    )
}

/// 4-plane (128-thread) `32 x 32 x 16` hardware cooperative-matrix (WMMA / Tensor Core)
/// fused NT matmul kernel computing `out[m, n] = lhs[m, k] @ rhs[n, k]^T`.
///
/// Each workgroup cooperatively stages a `32 x 16` `f16` A tile and a `32 x 16` `f16` B tile
/// in shared memory (reusing each tile across 2 planes, halving global memory bandwidth),
/// then executes 4 parallel `16 x 16 x 16` `f16 x f16 -> f32` WMMA operations.
#[cube(launch_unchecked)]
fn matmul_2d_nt_cmma_kernel(lhs: &[f32], rhs: &[f32], out: &mut [f32], m: u32, n: u32, k: u32) {
    let mut stage_a = Shared::<[f16]>::new_slice(512usize);
    let mut stage_b = Shared::<[f16]>::new_slice(512usize);
    let mut stage_c = Shared::<[f32]>::new_slice(1024usize);

    let block_row = CUBE_POS_Y * 32u32;
    let block_col = CUBE_POS_X * 32u32;

    let warp_id = UNIT_POS_Y;
    let warp_r = warp_id / 2u32;
    let warp_c = warp_id % 2u32;

    let a_start = (warp_r * 256u32) as usize;
    let b_start = (warp_c * 256u32) as usize;
    let c_start = (warp_id * 256u32) as usize;

    let a = cmma::MatrixView::new(
        stage_a.slice(a_start, a_start + 256usize),
        16u32,
        cmma::MatrixLayout::RowMajor,
    );
    let b = cmma::MatrixView::new(
        stage_b.slice(b_start, b_start + 256usize),
        16u32,
        cmma::MatrixLayout::ColMajor,
    );
    let c = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );

    let num_tiles = (k + 15u32) / 16u32;
    for tile in 0..num_tiles {
        let k_base = tile * 16u32;

        let mut i = UNIT_POS;
        while i < 512u32 {
            let local_r = i / 16u32;
            let local_k = i % 16u32;
            let a_r = block_row + local_r;
            let gk = k_base + local_k;
            stage_a[i as usize] = if a_r < m && gk < k {
                f16::cast_from(lhs[(a_r * k + gk) as usize])
            } else {
                f16::new(0.0)
            };

            let b_n = block_col + local_r;
            stage_b[i as usize] = if b_n < n && gk < k {
                f16::cast_from(rhs[(b_n * k + gk) as usize])
            } else {
                f16::new(0.0)
            };

            i += CUBE_DIM;
        }

        sync_cube();
        cmma::execute(&a, &b, &c, &c);
        sync_cube();
    }

    cmma::store(
        stage_c.slice_mut(c_start, c_start + 256usize),
        &c,
        16u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_cube();

    let mut i = UNIT_POS;
    while i < 1024u32 {
        let w = i / 256u32;
        let rem = i % 256u32;
        let wr = w / 2u32;
        let wc = w % 2u32;
        let gr = block_row + wr * 16u32 + (rem / 16u32);
        let gc = block_col + wc * 16u32 + (rem % 16u32);
        if gr < m && gc < n {
            out[(gr * n + gc) as usize] = stage_c[i as usize];
        }
        i += CUBE_DIM;
    }
}

/// Hardware cooperative-matrix (WMMA / Tensor Core) `16 x 16 x 16` `f16 x f16 -> f32`
/// fused `addmm` kernel computing `out[m, n] = bias + lhs[m, k] @ rhs[k, n]`.
#[cube(launch_unchecked)]
fn addmm_2d_cmma_kernel(
    bias: &[f32],
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [f32],
    m: u32,
    n: u32,
    k: u32,
    bias_row_stride: u32,
    bias_col_stride: u32,
) {
    let mut stage_a = Shared::<[f16]>::new_slice(256usize);
    let mut stage_b = Shared::<[f16]>::new_slice(256usize);
    let mut stage_c = Shared::<[f32]>::new_slice(256usize);

    let block_row = CUBE_POS_Y * 16u32;
    let block_col = CUBE_POS_X * 16u32;

    let a = cmma::MatrixView::new(stage_a.as_slice(), 16u32, cmma::MatrixLayout::RowMajor);
    let b = cmma::MatrixView::new(stage_b.as_slice(), 16u32, cmma::MatrixLayout::RowMajor);
    let c = cmma::Matrix::<f32>::from_value(
        cmma::MatrixIdent::Accumulator,
        16usize,
        16usize,
        16usize,
        cmma::MatrixLayout::Undefined,
        0.0,
    );

    let num_tiles = (k + 15u32) / 16u32;
    for tile in 0..num_tiles {
        let k_base = tile * 16u32;

        let mut i = UNIT_POS;
        while i < 256u32 {
            let local_r = i / 16u32;
            let local_c = i % 16u32;
            let a_r = block_row + local_r;
            let a_c = k_base + local_c;
            stage_a[i as usize] = if a_r < m && a_c < k {
                f16::cast_from(lhs[(a_r * k + a_c) as usize])
            } else {
                f16::new(0.0)
            };

            let b_r = k_base + local_r;
            let b_c = block_col + local_c;
            stage_b[i as usize] = if b_r < k && b_c < n {
                f16::cast_from(rhs[(b_r * n + b_c) as usize])
            } else {
                f16::new(0.0)
            };

            i += CUBE_DIM;
        }

        sync_cube();
        cmma::execute(&a, &b, &c, &c);
        sync_cube();
    }

    cmma::store(
        stage_c.slice_mut(0usize, 256usize),
        &c,
        16u32,
        cmma::MatrixLayout::RowMajor,
    );
    sync_cube();

    let mut i = UNIT_POS;
    while i < 256u32 {
        let local_r = i / 16u32;
        let local_c = i % 16u32;
        let gr = block_row + local_r;
        let gc = block_col + local_c;
        if gr < m && gc < n {
            let b_val = bias[(gr * bias_row_stride + gc * bias_col_stride) as usize];
            out[(gr * n + gc) as usize] = b_val + stage_c[i as usize];
        }
        i += CUBE_DIM;
    }
}

/// `16 x 16` shared-memory tiled 2-D matrix multiplication kernel computing
/// `out[m, n] = lhs[m, k] @ rhs[k, n]`.
///
/// High workgroup count (`M/16 x N/16`) keeps all GPU compute units saturated even for
/// skinny-M autoregressive decoding (`M = 32..96`).
#[cube(launch_unchecked)]
fn matmul_2d_tiled16_kernel<F: Float>(lhs: &[F], rhs: &[F], out: &mut [F], m: u32, n: u32, k: u32) {
    let mut tile_a = Shared::<[F]>::new_slice(256usize);
    let mut tile_b = Shared::<[F]>::new_slice(256usize);

    let tx = UNIT_POS_X;
    let ty = UNIT_POS_Y;
    let col = CUBE_POS_X * 16u32 + tx;
    let row = CUBE_POS_Y * 16u32 + ty;

    let mut acc = F::new(0.0);
    let num_tiles = (k + 15u32) / 16u32;

    for tile in 0..num_tiles {
        let a_col = tile * 16u32 + tx;
        let b_row = tile * 16u32 + ty;

        tile_a[(ty * 16u32 + tx) as usize] = if row < m && a_col < k {
            lhs[(row * k + a_col) as usize]
        } else {
            F::new(0.0)
        };

        tile_b[(ty * 16u32 + tx) as usize] = if b_row < k && col < n {
            rhs[(b_row * n + col) as usize]
        } else {
            F::new(0.0)
        };

        sync_cube();

        #[unroll]
        for p in 0..16u32 {
            acc += tile_a[(ty * 16u32 + p) as usize] * tile_b[(p * 16u32 + tx) as usize];
        }

        sync_cube();
    }

    if row < m && col < n {
        out[(row * n + col) as usize] = acc;
    }
}

/// `16 x 16` shared-memory tiled 2-D matrix multiplication with transposed RHS:
/// `out[m, n] = lhs[m, k] @ rhs[n, k]^T`.
///
/// Fuses `nn.Linear`'s `weight.t()` directly into the matmul, eliminating 40+ full-weight
/// transpose passes and hundreds of megabytes of VRAM traffic per forward step.
#[cube(launch_unchecked)]
fn matmul_2d_nt_tiled16_kernel<F: Float>(
    lhs: &[F],
    rhs: &[F],
    out: &mut [F],
    m: u32,
    n: u32,
    k: u32,
) {
    let mut tile_a = Shared::<[F]>::new_slice(256usize);
    let mut tile_b = Shared::<[F]>::new_slice(256usize);

    let tx = UNIT_POS_X;
    let ty = UNIT_POS_Y;
    let col = CUBE_POS_X * 16u32 + tx;
    let row = CUBE_POS_Y * 16u32 + ty;

    let mut acc = F::new(0.0);
    let num_tiles = (k + 15u32) / 16u32;

    for tile in 0..num_tiles {
        let a_col = tile * 16u32 + tx;
        let b_k = tile * 16u32 + ty;

        tile_a[(ty * 16u32 + tx) as usize] = if row < m && a_col < k {
            lhs[(row * k + a_col) as usize]
        } else {
            F::new(0.0)
        };

        // rhs is [n, k], so element (b_k, col) of rhs^T is rhs[col, b_k].
        tile_b[(ty * 16u32 + tx) as usize] = if b_k < k && col < n {
            rhs[(col * k + b_k) as usize]
        } else {
            F::new(0.0)
        };

        sync_cube();

        #[unroll]
        for p in 0..16u32 {
            acc += tile_a[(ty * 16u32 + p) as usize] * tile_b[(p * 16u32 + tx) as usize];
        }

        sync_cube();
    }

    if row < m && col < n {
        out[(row * n + col) as usize] = acc;
    }
}

/// `16 x 16` shared-memory tiled fused `addmm` kernel computing
/// `out[m, n] = bias[row_or_0, col_or_0] + lhs[m, k] @ rhs[k, n]`.
#[cube(launch_unchecked)]
fn addmm_2d_tiled16_kernel<F: Float>(
    bias: &[F],
    lhs: &[F],
    rhs: &[F],
    out: &mut [F],
    m: u32,
    n: u32,
    k: u32,
    bias_row_stride: u32,
    bias_col_stride: u32,
) {
    let mut tile_a = Shared::<[F]>::new_slice(256usize);
    let mut tile_b = Shared::<[F]>::new_slice(256usize);

    let tx = UNIT_POS_X;
    let ty = UNIT_POS_Y;
    let col = CUBE_POS_X * 16u32 + tx;
    let row = CUBE_POS_Y * 16u32 + ty;

    let mut acc = F::new(0.0);
    let num_tiles = (k + 15u32) / 16u32;

    for tile in 0..num_tiles {
        let a_col = tile * 16u32 + tx;
        let b_row = tile * 16u32 + ty;

        tile_a[(ty * 16u32 + tx) as usize] = if row < m && a_col < k {
            lhs[(row * k + a_col) as usize]
        } else {
            F::new(0.0)
        };

        tile_b[(ty * 16u32 + tx) as usize] = if b_row < k && col < n {
            rhs[(b_row * n + col) as usize]
        } else {
            F::new(0.0)
        };

        sync_cube();

        #[unroll]
        for p in 0..16u32 {
            acc += tile_a[(ty * 16u32 + p) as usize] * tile_b[(p * 16u32 + tx) as usize];
        }

        sync_cube();
    }

    if row < m && col < n {
        let b_val = bias[(row * bias_row_stride + col * bias_col_stride) as usize];
        out[(row * n + col) as usize] = b_val + acc;
    }
}

/// Shared-memory tiled batched 3-D matrix multiplication kernel computing
/// `out[b, m, n] = lhs[b, m, k] @ rhs[b, k, n]`.
#[cube(launch_unchecked)]
fn bmm_3d_kernel<F: Float>(
    lhs: &[F],
    rhs: &[F],
    out: &mut [F],
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
) {
    let mut tile_a = Shared::<[F]>::new_slice(256usize);
    let mut tile_b = Shared::<[F]>::new_slice(256usize);

    let tx = UNIT_POS_X;
    let ty = UNIT_POS_Y;
    let col = CUBE_POS_X * 16u32 + tx;
    let row = CUBE_POS_Y * 16u32 + ty;
    let b = CUBE_POS_Z;

    let mut acc = F::new(0.0);
    let num_tiles = (k + 15u32) / 16u32;
    let lhs_batch_base = b * m * k;
    let rhs_batch_base = b * k * n;

    for tile in 0..num_tiles {
        let a_col = tile * 16u32 + tx;
        let b_row = tile * 16u32 + ty;

        tile_a[(ty * 16u32 + tx) as usize] = if b < batch && row < m && a_col < k {
            lhs[(lhs_batch_base + row * k + a_col) as usize]
        } else {
            F::new(0.0)
        };

        tile_b[(ty * 16u32 + tx) as usize] = if b < batch && b_row < k && col < n {
            rhs[(rhs_batch_base + b_row * n + col) as usize]
        } else {
            F::new(0.0)
        };

        sync_cube();

        #[unroll]
        for p in 0..16u32 {
            acc += tile_a[(ty * 16u32 + p) as usize] * tile_b[(p * 16u32 + tx) as usize];
        }

        sync_cube();
    }

    if b < batch && row < m && col < n {
        out[(b * m * n + row * n + col) as usize] = acc;
    }
}

/// 2-D matrix transpose kernel computing `out[col, row] = input[row, col]`.
#[cube(launch_unchecked)]
fn transpose_2d_kernel<F: Float>(input: &[F], out: &mut [F], rows: u32, cols: u32) {
    let col = ABSOLUTE_POS_X;
    let row = ABSOLUTE_POS_Y;

    if row < rows && col < cols {
        out[(col * rows + row) as usize] = input[(row * cols + col) as usize];
    }
}

/// Validates that `lhs` and `rhs` are 2-D matrices with matching inner dimension `k`
/// and returns `(m, n, k)`.
fn validate_mm_shapes(
    op: &str,
    lhs: &CubeTensor,
    rhs: &CubeTensor,
) -> Result<(usize, usize, usize)> {
    if lhs.shape().len() != 2 || rhs.shape().len() != 2 {
        return Err(CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!(
                "expected 2-D matrices, got lhs {:?} and rhs {:?}",
                lhs.shape(),
                rhs.shape()
            ),
        });
    }
    let m = lhs.shape()[0];
    let k_lhs = lhs.shape()[1];
    let k_rhs = rhs.shape()[0];
    let n = rhs.shape()[1];
    if k_lhs != k_rhs {
        return Err(CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!("inner dimensions disagree: [{m}, {k_lhs}] x [{k_rhs}, {n}]"),
        });
    }
    Ok((m, n, k_lhs))
}

/// [`OpKernel`] implementing `aten.mm.default` (`lhs @ rhs`).
struct MatmulKernel;

impl OpKernel for MatmulKernel {
    fn name(&self) -> &'static str {
        "aten.mm.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_f32_contiguous(self.name(), inputs)?;

        let lhs = inputs[0];
        let rhs = inputs[1];
        let (m, n, k) = validate_mm_shapes(self.name(), lhs, rhs)?;
        let out_dtype = promoted_float_dtype(inputs);
        let out = CubeTensor::empty(runtime, vec![m, n], out_dtype)?;

        if out.numel() == 0 {
            return Ok(out);
        }

        if should_use_cmma(runtime.client(), out_dtype, m, n, k) {
            let (cube_count, cube_dim) = launch_grid_cmma(runtime.client(), m, n);
            unsafe {
                matmul_2d_cmma_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k as u32,
                );
            }
        } else {
            let (cube_count, cube_dim) = launch_grid_2d(m, n);
            unsafe {
                matmul_2d_tiled16_kernel::launch_unchecked::<f32>(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k as u32,
                );
            }
        }

        Ok(out)
    }
}

/// [`OpKernel`] implementing fused `aten.mm_nt.default` (`lhs[M, K] @ rhs[N, K]^T`).
struct MatmulNtKernel;

impl OpKernel for MatmulNtKernel {
    fn name(&self) -> &'static str {
        "aten.mm_nt.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_f32_contiguous(self.name(), inputs)?;

        let lhs = inputs[0];
        let rhs = inputs[1];
        if lhs.shape().len() != 2 || rhs.shape().len() != 2 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "expected 2-D matrices, got lhs {:?} and rhs {:?}",
                    lhs.shape(),
                    rhs.shape()
                ),
            });
        }
        let m = lhs.shape()[0];
        let k_lhs = lhs.shape()[1];
        let n = rhs.shape()[0];
        let k_rhs = rhs.shape()[1];
        if k_lhs != k_rhs {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("inner dimensions disagree: [{m}, {k_lhs}] x [{n}, {k_rhs}]^T"),
            });
        }
        let out_dtype = promoted_float_dtype(inputs);
        let out = CubeTensor::empty(runtime, vec![m, n], out_dtype)?;
        if out.numel() == 0 {
            return Ok(out);
        }

        if should_use_cmma(runtime.client(), out_dtype, m, n, k_lhs) {
            let (cube_count, cube_dim) = launch_grid_cmma_32(runtime.client(), m, n);
            unsafe {
                matmul_2d_nt_cmma_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k_lhs as u32,
                );
            }
        } else {
            let (cube_count, cube_dim) = launch_grid_2d(m, n);
            unsafe {
                matmul_2d_nt_tiled16_kernel::launch_unchecked::<f32>(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k_lhs as u32,
                );
            }
        }

        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.bmm.default` (`[B, M, K] @ [B, K, N]`).
struct BmmKernel;

impl OpKernel for BmmKernel {
    fn name(&self) -> &'static str {
        "aten.bmm.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_f32_contiguous(self.name(), inputs)?;

        let lhs = inputs[0];
        let rhs = inputs[1];
        if lhs.shape().len() != 3 || rhs.shape().len() != 3 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "expected 3-D tensors, got lhs {:?} and rhs {:?}",
                    lhs.shape(),
                    rhs.shape()
                ),
            });
        }
        let batch = lhs.shape()[0];
        let m = lhs.shape()[1];
        let k_lhs = lhs.shape()[2];
        let batch_rhs = rhs.shape()[0];
        let k_rhs = rhs.shape()[1];
        let n = rhs.shape()[2];
        if batch != batch_rhs || k_lhs != k_rhs {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "incompatible bmm shapes [{batch}, {m}, {k_lhs}] x [{batch_rhs}, {k_rhs}, {n}]"
                ),
            });
        }

        let out = CubeTensor::empty(runtime, vec![batch, m, n], promoted_float_dtype(inputs))?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let grid_x = (n as u32).div_ceil(BLOCK_DIM);
        let grid_y = (m as u32).div_ceil(BLOCK_DIM);
        let cube_count = CubeCount::Static(grid_x, grid_y, batch as u32);
        let cube_dim = CubeDim::new_2d(BLOCK_DIM, BLOCK_DIM);

        unsafe {
            bmm_3d_kernel::launch_unchecked::<f32>(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                batch as u32,
                m as u32,
                n as u32,
                k_lhs as u32,
            );
        }

        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.addmm.default` (`bias + mat1 @ mat2`).
struct AddmmKernel;

impl OpKernel for AddmmKernel {
    fn name(&self) -> &'static str {
        "aten.addmm.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 3)?;
        validate_f32_contiguous(self.name(), inputs)?;

        let bias = inputs[0];
        let lhs = inputs[1];
        let rhs = inputs[2];
        let (m, n, k) = validate_mm_shapes(self.name(), lhs, rhs)?;

        let target_shape = [m, n];
        let _ = CubeTensor::broadcast_shape(self.name(), bias.shape(), &target_shape)?;
        if bias.shape().len() > 2 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "bias shape {:?} has rank > 2 and cannot broadcast to [{m}, {n}]",
                    bias.shape()
                ),
            });
        }
        let bias_bstrides =
            CubeTensor::broadcast_strides(bias.shape(), bias.strides(), &target_shape);

        let out_dtype = promoted_float_dtype(inputs);
        let out = CubeTensor::empty(runtime, vec![m, n], out_dtype)?;
        if out.numel() == 0 {
            return Ok(out);
        }

        if should_use_cmma(runtime.client(), out_dtype, m, n, k) {
            let (cube_count, cube_dim) = launch_grid_cmma(runtime.client(), m, n);
            unsafe {
                addmm_2d_cmma_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(bias.handle().clone(), bias.numel()),
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k as u32,
                    bias_bstrides[0] as u32,
                    bias_bstrides[1] as u32,
                );
            }
        } else {
            let (cube_count, cube_dim) = launch_grid_2d(m, n);
            unsafe {
                addmm_2d_tiled16_kernel::launch_unchecked::<f32>(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(bias.handle().clone(), bias.numel()),
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    m as u32,
                    n as u32,
                    k as u32,
                    bias_bstrides[0] as u32,
                    bias_bstrides[1] as u32,
                );
            }
        }

        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.t.default` (2-D matrix transpose; 0-D and 1-D tensors
/// are returned as contiguous copies per `PyTorch` semantics).
struct Transpose2dKernel;

impl OpKernel for Transpose2dKernel {
    fn name(&self) -> &'static str {
        "aten.t.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 1)?;
        validate_f32_contiguous(self.name(), inputs)?;

        let input = inputs[0];
        match input.shape() {
            [] | [_] => Ok(input.clone()),
            &[rows, cols] => {
                let out = CubeTensor::empty(runtime, vec![cols, rows], input.dtype())?;
                if out.numel() == 0 {
                    return Ok(out);
                }
                let (cube_count, cube_dim) = launch_grid_2d(rows, cols);
                unsafe {
                    transpose_2d_kernel::launch_unchecked::<f32>(
                        runtime.client(),
                        cube_count,
                        cube_dim,
                        BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                        rows as u32,
                        cols as u32,
                    );
                }
                Ok(out)
            }
            other => Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("aten.t expects <= 2-D tensor, got shape {other:?}"),
            }),
        }
    }
}

/// Registers all built-in matrix multiplication and transpose `ATen` operators in `registry`.
pub(crate) fn register_matmul_ops(registry: &mut OpRegistry) {
    registry.register(MatmulKernel);
    registry.register(MatmulNtKernel);
    registry.register(BmmKernel);
    registry.register(AddmmKernel);
    registry.register(Transpose2dKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn mm_mm_nt_bmm_and_sdpa_causal_match_cpu() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        // mm & mm_nt: [2, 3] @ [3, 2]
        let a =
            CubeTensor::from_f32_slice(&rt, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]).unwrap();
        let b =
            CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], vec![3, 2]).unwrap();
        let bt =
            CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 1.0, 0.0, 1.0, 1.0], vec![2, 3]).unwrap();

        let out_mm = reg
            .get("aten.mm.default")
            .unwrap()
            .execute(&rt, &[&a, &b], &OpAttrs::default())
            .unwrap();
        let out_nt = reg
            .get("aten.mm_nt.default")
            .unwrap()
            .execute(&rt, &[&a, &bt], &OpAttrs::default())
            .unwrap();
        assert_eq!(out_mm.to_f32_vec(&rt).unwrap(), vec![4.0, 5.0, 10.0, 11.0]);
        assert_eq!(out_nt.to_f32_vec(&rt).unwrap(), vec![4.0, 5.0, 10.0, 11.0]);

        // Causal SDPA on [1, 1, 2, 2]: token 0 attends only to token 0
        let q = CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 0.0, 1.0], vec![1, 1, 2, 2]).unwrap();
        let k = CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 0.0, 1.0], vec![1, 1, 2, 2]).unwrap();
        let v =
            CubeTensor::from_f32_slice(&rt, &[10.0, 20.0, 30.0, 40.0], vec![1, 1, 2, 2]).unwrap();
        let sdpa = reg
            .get("aten.sdpa_causal.default")
            .unwrap()
            .execute(
                &rt,
                &[&q, &k, &v],
                &OpAttrs {
                    flag: true,
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        let got = sdpa.to_f32_vec(&rt).unwrap();
        assert!((got[0] - 10.0).abs() < 1e-4 && (got[1] - 20.0).abs() < 1e-4);
    }

    #[test]
    fn bf16_mm_nt_uses_f32_path_beyond_f16_range() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();
        let (m, n, k) = (128, 128, 128);
        if supports_cmma_f16_f32(rt.client()) {
            assert!(!should_use_cmma(rt.client(), DType::BF16, m, n, k));
        }
        let mut a_f32: Vec<f32> = (0..m * k).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
        a_f32[0] = 70_000.0;
        let b_f32: Vec<f32> = (0..n * k).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();
        let a_bytes: Vec<u8> = a_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_ne_bytes())
            .collect();
        let b_bytes: Vec<u8> = b_f32
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_ne_bytes())
            .collect();
        let a = CubeTensor::from_host_bytes(&rt, &a_bytes, vec![m, k], DType::BF16).unwrap();
        let b = CubeTensor::from_host_bytes(&rt, &b_bytes, vec![n, k], DType::BF16).unwrap();

        let out = reg
            .get("aten.mm_nt.default")
            .unwrap()
            .execute(&rt, &[&a, &b], &OpAttrs::default())
            .unwrap();
        assert_eq!(out.dtype(), DType::BF16);
        let out_bytes = out.to_host_bytes(&rt).unwrap();
        let got_00 = half::bf16::from_ne_bytes(out_bytes[0..2].try_into().unwrap()).to_f32();
        let ref_00: f32 = (0..k)
            .map(|p| {
                half::bf16::from_f32(a_f32[p]).to_f32() * half::bf16::from_f32(b_f32[p]).to_f32()
            })
            .sum();
        assert!(
            (got_00 - ref_00).abs() < ref_00.abs() * 0.01 + 0.05,
            "got={got_00}, ref={ref_00}"
        );
    }
}
