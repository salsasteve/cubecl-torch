//! Generic `#[cube]` element-wise operator kernels: arithmetic, math activations,
//! scalar operations, comparisons, boolean/bitwise logic, conditional `where`, and casts.

use std::marker::PhantomData;

use cubecl::prelude::*;
use half::f16;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, pad_4d_shape_and_strides, promoted_float_dtype, to_u32_vec,
        validate_arity, validate_contiguous, validate_f32_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Default number of `CubeCL` units (threads) per 1-D workgroup for element-wise launches.
const ELEMENTWISE_WORKGROUP_SIZE: u32 = 256;

/// Maximum workgroups per dispatch axis supported across Vulkan and WebGPU (`u16::MAX`).
const MAX_DISPATCH_DIM: u32 = 65_535;

/// Factors `total_blocks` 1-D workgroups into a portable `CubeCount` whose every axis is
/// `<= 65_535`, avoiding Vulkan/WebGPU dispatch validation errors on large tensors.
pub(crate) fn cube_count_1d(total_blocks: u32) -> CubeCount {
    if total_blocks <= MAX_DISPATCH_DIM {
        CubeCount::Static(total_blocks.max(1), 1, 1)
    } else {
        let y = total_blocks.div_ceil(MAX_DISPATCH_DIM);
        let x = total_blocks.div_ceil(y);
        CubeCount::Static(x, y, 1)
    }
}

/// Computes a 1-D `(CubeCount, CubeDim)` launch configuration covering `numel` elements.
///
/// Callers must guard against `numel == 0` before launching.
pub(crate) fn launch_grid_1d(numel: usize) -> (CubeCount, CubeDim) {
    let blocks = numel.div_ceil(ELEMENTWISE_WORKGROUP_SIZE as usize) as u32;
    (
        cube_count_1d(blocks),
        CubeDim::new_1d(ELEMENTWISE_WORKGROUP_SIZE),
    )
}

/// Compile-time binary scalar operation executed inside [`binary_contiguous_kernel`] and
/// [`binary_broadcast_kernel`].
#[cube]
trait BinaryOp: 'static + Send + Sync {
    /// Applies the scalar binary operation to `lhs` and `rhs`.
    fn apply<F: Float>(lhs: F, rhs: F) -> F;
}

/// Compile-time unary scalar operation executed inside [`unary_kernel`].
#[cube]
trait UnaryOp: 'static + Send + Sync {
    /// Applies the scalar unary operation to `x`.
    fn apply<F: Float>(x: F) -> F;
}

/// Element-wise addition (`lhs + rhs`) for `aten.add.Tensor`.
struct AddOp;
#[cube]
impl BinaryOp for AddOp {
    fn apply<F: Float>(lhs: F, rhs: F) -> F {
        lhs + rhs
    }
}

/// Element-wise subtraction (`lhs - rhs`) for `aten.sub.Tensor`.
struct SubOp;
#[cube]
impl BinaryOp for SubOp {
    fn apply<F: Float>(lhs: F, rhs: F) -> F {
        lhs - rhs
    }
}

/// Element-wise multiplication (`lhs * rhs`) for `aten.mul.Tensor`.
struct MulOp;
#[cube]
impl BinaryOp for MulOp {
    fn apply<F: Float>(lhs: F, rhs: F) -> F {
        lhs * rhs
    }
}

/// Element-wise division (`lhs / rhs`) for `aten.div.Tensor`.
struct DivOp;
#[cube]
impl BinaryOp for DivOp {
    fn apply<F: Float>(lhs: F, rhs: F) -> F {
        lhs / rhs
    }
}

/// Element-wise `ReLU` backward (`grad_out` where `self_tensor > 0`, else `0`).
struct ReluBackwardOp;
#[cube]
impl BinaryOp for ReluBackwardOp {
    fn apply<F: Float>(grad_out: F, self_tensor: F) -> F {
        let zero = F::new(0.0);
        if self_tensor > zero { grad_out } else { zero }
    }
}

/// Element-wise rectified linear unit (`max(x, 0)`).
struct ReluOp;
#[cube]
impl UnaryOp for ReluOp {
    fn apply<F: Float>(x: F) -> F {
        let zero = F::new(0.0);
        if x > zero { x } else { zero }
    }
}

/// Element-wise negation (`-x`).
struct NegOp;
#[cube]
impl UnaryOp for NegOp {
    fn apply<F: Float>(x: F) -> F {
        F::new(0.0) - x
    }
}

/// Element-wise exponential (`exp(x)`).
struct ExpOp;
#[cube]
impl UnaryOp for ExpOp {
    fn apply<F: Float>(x: F) -> F {
        x.exp()
    }
}

/// Element-wise natural logarithm (`ln(x)`).
struct LogOp;
#[cube]
impl UnaryOp for LogOp {
    fn apply<F: Float>(x: F) -> F {
        x.ln()
    }
}

/// Element-wise square root (`sqrt(x)`).
struct SqrtOp;
#[cube]
impl UnaryOp for SqrtOp {
    fn apply<F: Float>(x: F) -> F {
        x.sqrt()
    }
}

/// Element-wise reciprocal square root (`1 / sqrt(x)`).
struct RsqrtOp;
#[cube]
impl UnaryOp for RsqrtOp {
    fn apply<F: Float>(x: F) -> F {
        F::new(1.0) / x.sqrt()
    }
}

/// Element-wise logistic sigmoid (`1 / (1 + exp(-x))`).
struct SigmoidOp;
#[cube]
impl UnaryOp for SigmoidOp {
    fn apply<F: Float>(x: F) -> F {
        F::new(1.0) / (F::new(1.0) + (F::new(0.0) - x).exp())
    }
}

/// Element-wise hyperbolic tangent (`tanh(x)`).
struct TanhOp;
#[cube]
impl UnaryOp for TanhOp {
    fn apply<F: Float>(x: F) -> F {
        x.tanh()
    }
}

/// Element-wise absolute value (`|x|`).
struct AbsOp;
#[cube]
impl UnaryOp for AbsOp {
    fn apply<F: Float>(x: F) -> F {
        x.abs()
    }
}

/// Element-wise sign (`-1`, `0`, or `+1`) for `aten.sign.default`.
struct SignOp;
#[cube]
impl UnaryOp for SignOp {
    fn apply<F: Float>(x: F) -> F {
        let zero = F::new(0.0);
        if x > zero {
            F::new(1.0)
        } else if x < zero {
            F::new(-1.0)
        } else {
            zero
        }
    }
}

/// Fast-path contiguous element-wise binary `CubeCL` kernel for identical input shapes.
#[cube(launch_unchecked)]
fn binary_contiguous_kernel<F: Float, Op: BinaryOp>(lhs: &[F], rhs: &[F], out: &mut [F]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = Op::apply::<F>(lhs[ABSOLUTE_POS], rhs[ABSOLUTE_POS]);
    }
}

/// Zero-allocation 4-D broadcasting binary kernel (padded to 4-D with leading 1s / 0 strides).
///
/// Passes all shape/stride metadata as inline scalar arguments, avoiding 3 Vulkan staging
/// buffer allocations and compute-pass splits on every broadcasted `add`/`sub`/`mul`/`div`.
#[cube(launch_unchecked)]
fn binary_broadcast_4d_kernel<F: Float, Op: BinaryOp>(
    lhs: &[F],
    rhs: &[F],
    out: &mut [F],
    d1: u32,
    d2: u32,
    d3: u32,
    ls0: u32,
    ls1: u32,
    ls2: u32,
    ls3: u32,
    rs0: u32,
    rs1: u32,
    rs2: u32,
    rs3: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let c3 = rem % d3;
        rem /= d3;
        let c2 = rem % d2;
        rem /= d2;
        let c1 = rem % d1;
        let c0 = rem / d1;
        let l_idx = c0 * ls0 + c1 * ls1 + c2 * ls2 + c3 * ls3;
        let r_idx = c0 * rs0 + c1 * rs1 + c2 * rs2 + c3 * rs3;
        out[ABSOLUTE_POS] = Op::apply::<F>(lhs[l_idx as usize], rhs[r_idx as usize]);
    }
}

/// General N-D broadcasting element-wise binary `CubeCL` kernel.
#[cube(launch_unchecked)]
fn binary_broadcast_kernel<F: Float, Op: BinaryOp>(
    lhs: &[F],
    rhs: &[F],
    out: &mut [F],
    out_shape: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut l_idx = 0u32;
        let mut r_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            l_idx += coord * lhs_strides[dim_idx];
            r_idx += coord * rhs_strides[dim_idx];
        }

        out[ABSOLUTE_POS] = Op::apply::<F>(lhs[l_idx as usize], rhs[r_idx as usize]);
    }
}

/// Integer N-D broadcasting binary kernel (`kind`: 0=add, 1=sub, 2=mul, 3=bitand).
#[cube(launch_unchecked)]
fn binary_i32_broadcast_kernel(
    lhs: &[i32],
    rhs: &[i32],
    out: &mut [i32],
    out_shape: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    #[comptime] rank: usize,
    #[comptime] kind: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut l_idx = 0u32;
        let mut r_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            l_idx += coord * lhs_strides[dim_idx];
            r_idx += coord * rhs_strides[dim_idx];
        }

        let a = lhs[l_idx as usize];
        let b = rhs[r_idx as usize];
        out[ABSOLUTE_POS] = match kind {
            0u32 => a + b,
            1u32 => a - b,
            2u32 => a * b,
            _ => a & b,
        };
    }
}

/// Boolean N-D broadcasting binary AND kernel (`logical_and` / `bitwise_and` on `Bool`).
#[cube(launch_unchecked)]
fn binary_bool_and_broadcast_kernel(
    lhs: &[u32],
    rhs: &[u32],
    out: &mut [u32],
    out_shape: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut l_idx = 0u32;
        let mut r_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            l_idx += coord * lhs_strides[dim_idx];
            r_idx += coord * rhs_strides[dim_idx];
        }

        let a = lhs[l_idx as usize];
        let b = rhs[r_idx as usize];
        out[ABSOLUTE_POS] = if a != 0u32 && b != 0u32 { 1u32 } else { 0u32 };
    }
}

/// Integer bitwise complement kernel.
#[cube(launch_unchecked)]
fn unary_i32_not_kernel(input: &[i32], out: &mut [i32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = !input[ABSOLUTE_POS];
    }
}

/// Boolean unary NOT kernel (`logical_not` / `bitwise_not` on `Bool`).
#[cube(launch_unchecked)]
fn unary_bool_not_kernel(input: &[u32], out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = if input[ABSOLUTE_POS] == 0u32 {
            1u32
        } else {
            0u32
        };
    }
}

/// Generic element-wise unary `CubeCL` kernel operating over contiguous `f32` buffers.
#[cube(launch_unchecked)]
fn unary_kernel<F: Float, Op: UnaryOp>(input: &[F], out: &mut [F]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = Op::apply::<F>(input[ABSOLUTE_POS]);
    }
}

/// Scalar `f32` binary kernel (`kind`: 0=add, 1=sub, 2=mul, 3=div, 4=pow).
#[cube(launch_unchecked)]
fn scalar_f32_kernel(input: &[f32], out: &mut [f32], scalar: f32, #[comptime] kind: u32) {
    if ABSOLUTE_POS < out.len() {
        let x = input[ABSOLUTE_POS];
        out[ABSOLUTE_POS] = match kind {
            0u32 => x + scalar,
            1u32 => x - scalar,
            2u32 => x * scalar,
            3u32 => x / scalar,
            4u32 => {
                if scalar == 2.0f32 {
                    x * x
                } else {
                    x.powf(scalar)
                }
            }
            _ => x % scalar,
        };
    }
}

/// Scalar `i32` binary kernel (`kind`: 0=add, 1=sub, 2=mul, 3=bitand, 4=fmod).
#[cube(launch_unchecked)]
fn scalar_i32_kernel(input: &[i32], out: &mut [i32], scalar: i32, #[comptime] kind: u32) {
    if ABSOLUTE_POS < out.len() {
        let x = input[ABSOLUTE_POS];
        out[ABSOLUTE_POS] = match kind {
            0u32 => x + scalar,
            1u32 => x - scalar,
            2u32 => x * scalar,
            3u32 => x & scalar,
            _ => x % scalar,
        };
    }
}

/// Clamp kernel on `f32` with optional min/max flags.
#[cube(launch_unchecked)]
fn clamp_f32_kernel(
    input: &[f32],
    out: &mut [f32],
    min_val: f32,
    max_val: f32,
    has_min: u32,
    has_max: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut v = input[ABSOLUTE_POS];
        if has_min != 0u32 && v < min_val {
            v = min_val;
        }
        if has_max != 0u32 && v > max_val {
            v = max_val;
        }
        out[ABSOLUTE_POS] = v;
    }
}

/// Clamp kernel on `i32`/`i64` with optional min/max flags.
#[cube(launch_unchecked)]
fn clamp_i32_kernel(
    input: &[i32],
    out: &mut [i32],
    min_val: i32,
    max_val: i32,
    has_min: u32,
    has_max: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut v = input[ABSOLUTE_POS];
        if has_min != 0u32 && v < min_val {
            v = min_val;
        }
        if has_max != 0u32 && v > max_val {
            v = max_val;
        }
        out[ABSOLUTE_POS] = v;
    }
}

/// Scalar comparison kernel on `f32` (`kind`: 0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge).
#[cube(launch_unchecked)]
fn cmp_scalar_f32_kernel(input: &[f32], out: &mut [u32], scalar: f32, #[comptime] kind: u32) {
    if ABSOLUTE_POS < out.len() {
        let x = input[ABSOLUTE_POS];
        let res = match kind {
            0u32 => x == scalar,
            1u32 => x != scalar,
            2u32 => x < scalar,
            3u32 => x <= scalar,
            4u32 => x > scalar,
            _ => x >= scalar,
        };
        out[ABSOLUTE_POS] = if res { 1u32 } else { 0u32 };
    }
}

/// Scalar comparison kernel on `i32`/`i64` (`kind`: 0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge).
#[cube(launch_unchecked)]
fn cmp_scalar_i32_kernel(input: &[i32], out: &mut [u32], scalar: i32, #[comptime] kind: u32) {
    if ABSOLUTE_POS < out.len() {
        let x = input[ABSOLUTE_POS];
        let res = match kind {
            0u32 => x == scalar,
            1u32 => x != scalar,
            2u32 => x < scalar,
            3u32 => x <= scalar,
            4u32 => x > scalar,
            _ => x >= scalar,
        };
        out[ABSOLUTE_POS] = if res { 1u32 } else { 0u32 };
    }
}

/// Tensor-tensor N-D broadcast comparison kernel on `f32`.
#[cube(launch_unchecked)]
fn cmp_tensor_f32_kernel(
    lhs: &[f32],
    rhs: &[f32],
    out: &mut [u32],
    out_shape: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    #[comptime] rank: usize,
    #[comptime] kind: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut l_idx = 0u32;
        let mut r_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            l_idx += coord * lhs_strides[dim_idx];
            r_idx += coord * rhs_strides[dim_idx];
        }

        let a = lhs[l_idx as usize];
        let b = rhs[r_idx as usize];
        let res = match kind {
            0u32 => a == b,
            1u32 => a != b,
            2u32 => a < b,
            3u32 => a <= b,
            4u32 => a > b,
            _ => a >= b,
        };
        out[ABSOLUTE_POS] = if res { 1u32 } else { 0u32 };
    }
}

/// Tensor-tensor N-D broadcast comparison kernel on `i32`/`i64`.
#[cube(launch_unchecked)]
fn cmp_tensor_i32_kernel(
    lhs: &[i32],
    rhs: &[i32],
    out: &mut [u32],
    out_shape: &[u32],
    lhs_strides: &[u32],
    rhs_strides: &[u32],
    #[comptime] rank: usize,
    #[comptime] kind: u32,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut l_idx = 0u32;
        let mut r_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            l_idx += coord * lhs_strides[dim_idx];
            r_idx += coord * rhs_strides[dim_idx];
        }

        let a = lhs[l_idx as usize];
        let b = rhs[r_idx as usize];
        let res = match kind {
            0u32 => a == b,
            1u32 => a != b,
            2u32 => a < b,
            3u32 => a <= b,
            4u32 => a > b,
            _ => a >= b,
        };
        out[ABSOLUTE_POS] = if res { 1u32 } else { 0u32 };
    }
}

/// N-D broadcasting conditional select (`cond ? x : y`) over 32-bit storage words.
#[cube(launch_unchecked)]
fn where_u32_broadcast_kernel(
    cond: &[u32],
    x: &[u32],
    y: &[u32],
    out: &mut [u32],
    out_shape: &[u32],
    c_strides: &[u32],
    x_strides: &[u32],
    y_strides: &[u32],
    #[comptime] rank: usize,
) {
    if ABSOLUTE_POS < out.len() {
        let mut rem = ABSOLUTE_POS as u32;
        let mut c_idx = 0u32;
        let mut x_idx = 0u32;
        let mut y_idx = 0u32;

        #[unroll]
        for rev in 0..rank {
            let dim_idx = comptime!(rank - 1 - rev);
            let dim = out_shape[dim_idx];
            let coord = rem % dim;
            rem /= dim;
            c_idx += coord * c_strides[dim_idx];
            x_idx += coord * x_strides[dim_idx];
            y_idx += coord * y_strides[dim_idx];
        }

        out[ABSOLUTE_POS] = if cond[c_idx as usize] != 0u32 {
            x[x_idx as usize]
        } else {
            y[y_idx as usize]
        };
    }
}

/// Rounds device `f32` values through real F16 storage and back.
#[cube(launch_unchecked)]
fn cast_f16_round_kernel(input: &[f32], out: &mut [f32]) {
    let mut values = Shared::<[f16]>::new_slice(256usize);
    if ABSOLUTE_POS < out.len() {
        values[UNIT_POS as usize] = f16::cast_from(input[ABSOLUTE_POS]);
    }
    sync_cube();
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = f32::cast_from(values[UNIT_POS as usize]);
    }
}

/// Rounds device `f32` values to BF16 precision with integer bit operations.
#[cube(launch_unchecked)]
fn cast_bf16_round_kernel(input: &[f32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        let value = input[ABSOLUTE_POS];
        let bits = value.to_bits();
        let rounded = (bits + 0x7fffu32 + ((bits >> 16u32) & 1u32)) & 0xffff0000u32;
        out[ABSOLUTE_POS] = if value.is_nan() {
            value
        } else {
            f32::from_bits(rounded)
        };
    }
}

/// Cast kernel: `f32 -> i32`.
#[cube(launch_unchecked)]
fn cast_f32_to_i32_kernel(input: &[f32], out: &mut [i32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] as i32;
    }
}

/// Cast kernel: `f32 -> bool (u32)`.
#[cube(launch_unchecked)]
fn cast_f32_to_bool_kernel(input: &[f32], out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = if input[ABSOLUTE_POS] != 0.0f32 {
            1u32
        } else {
            0u32
        };
    }
}

/// Cast kernel: `i32 -> f32`.
#[cube(launch_unchecked)]
fn cast_i32_to_f32_kernel(input: &[i32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = input[ABSOLUTE_POS] as f32;
    }
}

/// Cast kernel: `i32 -> bool (u32)`.
#[cube(launch_unchecked)]
fn cast_i32_to_bool_kernel(input: &[i32], out: &mut [u32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = if input[ABSOLUTE_POS] != 0i32 {
            1u32
        } else {
            0u32
        };
    }
}

/// Cast kernel: `bool (u32) -> f32`.
#[cube(launch_unchecked)]
fn cast_bool_to_f32_kernel(input: &[u32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = if input[ABSOLUTE_POS] != 0u32 {
            1.0f32
        } else {
            0.0f32
        };
    }
}

/// Cast kernel: `bool (u32) -> i32`.
#[cube(launch_unchecked)]
fn cast_bool_to_i32_kernel(input: &[u32], out: &mut [i32]) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = if input[ABSOLUTE_POS] != 0u32 {
            1i32
        } else {
            0i32
        };
    }
}

/// Generic [`OpKernel`] adapter for binary element-wise float (and optional int) operators.
struct BinaryElementwiseKernel<Op: BinaryOp> {
    /// Canonical `ATen` operator name registered in [`OpRegistry`].
    name: &'static str,
    /// Optional integer op kind (`0=add, 1=sub, 2=mul`) when integer inputs are supplied.
    int_kind: Option<u32>,
    /// Marker tying this kernel handler to its compile-time [`BinaryOp`].
    _op: PhantomData<Op>,
}

impl<Op: BinaryOp> BinaryElementwiseKernel<Op> {
    /// Constructs a new binary element-wise kernel adapter.
    const fn new(name: &'static str, int_kind: Option<u32>) -> Self {
        Self {
            name,
            int_kind,
            _op: PhantomData,
        }
    }
}

impl<Op: BinaryOp> OpKernel for BinaryElementwiseKernel<Op> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 2)?;
        validate_contiguous(self.name, inputs)?;

        let lhs = inputs[0];
        let rhs = inputs[1];
        let out_shape = CubeTensor::broadcast_shape(self.name, lhs.shape(), rhs.shape())?;

        // Integer fast-path for add/sub/mul
        if matches!(lhs.dtype(), DType::I32 | DType::I64)
            && matches!(rhs.dtype(), DType::I32 | DType::I64)
        {
            let kind = self
                .int_kind
                .ok_or_else(|| CubeTorchError::UnsupportedDType {
                    dtype: format!("{} (in '{}')", lhs.dtype().canonical_name(), self.name),
                })?;
            let out_dtype = if lhs.dtype() == DType::I64 || rhs.dtype() == DType::I64 {
                DType::I64
            } else {
                DType::I32
            };
            let out = CubeTensor::empty(runtime, out_shape.clone(), out_dtype)?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let lhs_bstrides =
                CubeTensor::broadcast_strides(lhs.shape(), lhs.strides(), &out_shape);
            let rhs_bstrides =
                CubeTensor::broadcast_strides(rhs.shape(), rhs.strides(), &out_shape);
            let out_shape_u32 = to_u32_vec(self.name, &out_shape)?;
            let lhs_strides_u32 = to_u32_vec(self.name, &lhs_bstrides)?;
            let rhs_strides_u32 = to_u32_vec(self.name, &rhs_bstrides)?;
            let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let l_h = runtime.upload_bytes(bytemuck::cast_slice(&lhs_strides_u32));
            let r_h = runtime.upload_bytes(bytemuck::cast_slice(&rhs_strides_u32));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                binary_i32_broadcast_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, out_shape.len()),
                    BufferArg::from_raw_parts(l_h, out_shape.len()),
                    BufferArg::from_raw_parts(r_h, out_shape.len()),
                    out_shape.len(),
                    kind,
                );
            }
            return Ok(out);
        }

        validate_f32_contiguous(self.name, inputs)?;
        let out = CubeTensor::empty(runtime, out_shape.clone(), promoted_float_dtype(inputs))?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        let client = runtime.client();

        if lhs.shape() == rhs.shape() {
            unsafe {
                binary_contiguous_kernel::launch_unchecked::<f32, Op>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            }
        } else if out_shape.len() <= 4 {
            let lhs_bstrides =
                CubeTensor::broadcast_strides(lhs.shape(), lhs.strides(), &out_shape);
            let rhs_bstrides =
                CubeTensor::broadcast_strides(rhs.shape(), rhs.strides(), &out_shape);
            let (d, ls) = pad_4d_shape_and_strides(&out_shape, &lhs_bstrides);
            let (_, rs) = pad_4d_shape_and_strides(&out_shape, &rhs_bstrides);
            unsafe {
                binary_broadcast_4d_kernel::launch_unchecked::<f32, Op>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    d[1],
                    d[2],
                    d[3],
                    ls[0],
                    ls[1],
                    ls[2],
                    ls[3],
                    rs[0],
                    rs[1],
                    rs[2],
                    rs[3],
                );
            }
        } else {
            let lhs_bstrides =
                CubeTensor::broadcast_strides(lhs.shape(), lhs.strides(), &out_shape);
            let rhs_bstrides =
                CubeTensor::broadcast_strides(rhs.shape(), rhs.strides(), &out_shape);

            let out_shape_u32 = to_u32_vec(self.name, &out_shape)?;
            let lhs_strides_u32 = to_u32_vec(self.name, &lhs_bstrides)?;
            let rhs_strides_u32 = to_u32_vec(self.name, &rhs_bstrides)?;

            let shape_handle = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let lhs_stride_handle = runtime.upload_bytes(bytemuck::cast_slice(&lhs_strides_u32));
            let rhs_stride_handle = runtime.upload_bytes(bytemuck::cast_slice(&rhs_strides_u32));
            let rank = out_shape.len();

            unsafe {
                binary_broadcast_kernel::launch_unchecked::<f32, Op>(
                    client,
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_handle, rank),
                    BufferArg::from_raw_parts(lhs_stride_handle, rank),
                    BufferArg::from_raw_parts(rhs_stride_handle, rank),
                    rank,
                );
            }
        }

        Ok(out)
    }
}

/// Generic [`OpKernel`] adapter for any unary element-wise [`UnaryOp`].
struct UnaryElementwiseKernel<Op: UnaryOp> {
    /// Canonical `ATen` operator name registered in [`OpRegistry`].
    name: &'static str,
    /// Marker tying this kernel handler to its compile-time [`UnaryOp`].
    _op: PhantomData<Op>,
}

impl<Op: UnaryOp> UnaryElementwiseKernel<Op> {
    /// Constructs a new unary element-wise kernel adapter.
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            _op: PhantomData,
        }
    }
}

impl<Op: UnaryOp> OpKernel for UnaryElementwiseKernel<Op> {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 1)?;
        validate_f32_contiguous(self.name, inputs)?;

        let input = inputs[0];
        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            unary_kernel::launch_unchecked::<f32, Op>(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] for scalar binary ops (`add.Scalar`, `sub.Scalar`, `mul.Scalar`, `div.Scalar`,
/// `pow.Tensor_Scalar`, `bitwise_and.Scalar`).
struct ScalarBinaryKernel {
    /// Canonical `ATen` operator name.
    name: &'static str,
    /// Operation discriminator (`0=add, 1=sub, 2=mul, 3=div, 4=pow, 5=bitand`).
    kind: u32,
}

impl OpKernel for ScalarBinaryKernel {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 1)?;
        validate_contiguous(self.name, inputs)?;
        let input = inputs[0];
        let scalar = attrs.floats.first().copied().unwrap_or(0.0);
        if matches!(input.dtype(), DType::I32 | DType::I64)
            && (attrs.ints.is_empty() || self.kind == 3)
        {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} with floating-point scalar in '{}'; promote the input first",
                    input.dtype().canonical_name(),
                    self.name
                ),
            });
        }

        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());

        match input.dtype() {
            DType::F32 | DType::F16 | DType::BF16 if self.kind <= 4 || self.kind == 6 => unsafe {
                scalar_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    scalar as f32,
                    self.kind,
                );
            },
            DType::I32 | DType::I64 if self.kind <= 2 || self.kind == 5 || self.kind == 6 => {
                let ikind = match self.kind {
                    5 => 3u32,
                    6 => 4u32,
                    k => k,
                };
                let iscalar = attrs
                    .ints
                    .first()
                    .copied()
                    .map(|v| v as i32)
                    .unwrap_or(scalar as i32);
                unsafe {
                    scalar_i32_kernel::launch_unchecked(
                        runtime.client(),
                        cube_count,
                        cube_dim,
                        BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                        iscalar,
                        ikind,
                    );
                }
            }
            other => {
                return Err(CubeTorchError::UnsupportedDType {
                    dtype: format!("{} (in '{}')", other.canonical_name(), self.name),
                });
            }
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.clamp.default`.
struct ClampKernel;

impl OpKernel for ClampKernel {
    fn name(&self) -> &'static str {
        "aten.clamp.default"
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
        let has_min = attrs.ints.first().copied().unwrap_or(0) != 0;
        let has_max = attrs.ints.get(1).copied().unwrap_or(0) != 0;
        let min_f64 = attrs.floats.first().copied().unwrap_or(0.0);
        let max_f64 = attrs.floats.get(1).copied().unwrap_or(0.0);
        if matches!(input.dtype(), DType::I32 | DType::I64)
            && (min_f64.fract() != 0.0 || max_f64.fract() != 0.0)
        {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} with fractional clamp bounds; promote the input first",
                    input.dtype().canonical_name()
                ),
            });
        }

        let out = CubeTensor::empty(runtime, input.shape().to_vec(), input.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        match input.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => unsafe {
                clamp_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    min_f64 as f32,
                    max_f64 as f32,
                    u32::from(has_min),
                    u32::from(has_max),
                );
            },
            DType::I32 | DType::I64 => unsafe {
                clamp_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    min_f64 as i32,
                    max_f64 as i32,
                    u32::from(has_min),
                    u32::from(has_max),
                );
            },
            other => {
                return Err(CubeTorchError::UnsupportedDType {
                    dtype: format!("{} (in 'aten.clamp.default')", other.canonical_name()),
                });
            }
        }
        Ok(out)
    }
}

/// [`OpKernel`] for scalar comparison ops (`eq`, `ne`, `lt`, `le`, `gt`, `ge`).
struct ScalarCmpKernel {
    /// Canonical `ATen` operator name.
    name: &'static str,
    /// Comparison kind (`0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge`).
    kind: u32,
}

impl OpKernel for ScalarCmpKernel {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 1)?;
        validate_contiguous(self.name, inputs)?;
        let input = inputs[0];
        let scalar = attrs.floats.first().copied().unwrap_or(0.0);
        if matches!(input.dtype(), DType::I32 | DType::I64 | DType::Bool) && attrs.ints.is_empty() {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} with floating-point scalar in '{}'; promote the input first",
                    input.dtype().canonical_name(),
                    self.name
                ),
            });
        }
        let out = CubeTensor::empty(runtime, input.shape().to_vec(), DType::Bool)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        match input.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => unsafe {
                cmp_scalar_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    scalar as f32,
                    self.kind,
                );
            },
            DType::I32 | DType::I64 | DType::Bool => unsafe {
                cmp_scalar_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    scalar as i32,
                    self.kind,
                );
            },
        }
        Ok(out)
    }
}

/// [`OpKernel`] for tensor-tensor comparison ops (`eq.Tensor`, `ne.Tensor`, `lt.Tensor`,
/// `le.Tensor`, `gt.Tensor`, `ge.Tensor`).
struct TensorCmpKernel {
    /// Canonical `ATen` operator name.
    name: &'static str,
    /// Comparison kind (`0=eq, 1=ne, 2=lt, 3=le, 4=gt, 5=ge`).
    kind: u32,
}

impl OpKernel for TensorCmpKernel {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 2)?;
        validate_contiguous(self.name, inputs)?;
        let lhs = inputs[0];
        let rhs = inputs[1];
        if lhs.dtype() != rhs.dtype() {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} vs {} in '{}'; promote operands first",
                    lhs.dtype().canonical_name(),
                    rhs.dtype().canonical_name(),
                    self.name
                ),
            });
        }
        let out_shape = CubeTensor::broadcast_shape(self.name, lhs.shape(), rhs.shape())?;
        let out = CubeTensor::empty(runtime, out_shape.clone(), DType::Bool)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let lhs_bstrides = CubeTensor::broadcast_strides(lhs.shape(), lhs.strides(), &out_shape);
        let rhs_bstrides = CubeTensor::broadcast_strides(rhs.shape(), rhs.strides(), &out_shape);
        let out_shape_u32 = to_u32_vec(self.name, &out_shape)?;
        let l_u32 = to_u32_vec(self.name, &lhs_bstrides)?;
        let r_u32 = to_u32_vec(self.name, &rhs_bstrides)?;
        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
        let l_h = runtime.upload_bytes(bytemuck::cast_slice(&l_u32));
        let r_h = runtime.upload_bytes(bytemuck::cast_slice(&r_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        let rank = out_shape.len();

        match lhs.dtype() {
            DType::F32 | DType::F16 | DType::BF16 => unsafe {
                cmp_tensor_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, rank),
                    BufferArg::from_raw_parts(l_h, rank),
                    BufferArg::from_raw_parts(r_h, rank),
                    rank,
                    self.kind,
                );
            },
            DType::I32 | DType::I64 | DType::Bool => unsafe {
                cmp_tensor_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, rank),
                    BufferArg::from_raw_parts(l_h, rank),
                    BufferArg::from_raw_parts(r_h, rank),
                    rank,
                    self.kind,
                );
            },
        }
        Ok(out)
    }
}

/// [`OpKernel`] for `aten.logical_not.default` and `aten.bitwise_not.default` on `Bool`.
struct BoolNotKernel {
    /// Canonical `ATen` operator name.
    name: &'static str,
}

impl OpKernel for BoolNotKernel {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 1)?;
        validate_contiguous(self.name, inputs)?;
        let input = inputs[0];
        let integer_bitwise = self.name == "aten.bitwise_not.default"
            && matches!(input.dtype(), DType::I32 | DType::I64);
        if input.dtype() != DType::Bool && !integer_bitwise {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!("{} (in '{}')", input.dtype().canonical_name(), self.name),
            });
        }
        let out_dtype = if integer_bitwise {
            input.dtype()
        } else {
            DType::Bool
        };
        let out = CubeTensor::empty(runtime, input.shape().to_vec(), out_dtype)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        unsafe {
            if integer_bitwise {
                unary_i32_not_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            } else {
                unary_bool_not_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            }
        }
        Ok(out)
    }
}

/// [`OpKernel`] for `aten.logical_and.default` and `aten.bitwise_and.Tensor`.
struct AndKernel {
    /// Canonical `ATen` operator name.
    name: &'static str,
}

impl OpKernel for AndKernel {
    fn name(&self) -> &'static str {
        self.name
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name, inputs, 2)?;
        validate_contiguous(self.name, inputs)?;
        let lhs = inputs[0];
        let rhs = inputs[1];
        let out_shape = CubeTensor::broadcast_shape(self.name, lhs.shape(), rhs.shape())?;
        let lhs_bstrides = CubeTensor::broadcast_strides(lhs.shape(), lhs.strides(), &out_shape);
        let rhs_bstrides = CubeTensor::broadcast_strides(rhs.shape(), rhs.strides(), &out_shape);
        let out_shape_u32 = to_u32_vec(self.name, &out_shape)?;
        let l_u32 = to_u32_vec(self.name, &lhs_bstrides)?;
        let r_u32 = to_u32_vec(self.name, &rhs_bstrides)?;
        let rank = out_shape.len();

        if lhs.dtype() == DType::Bool && rhs.dtype() == DType::Bool {
            let out = CubeTensor::empty(runtime, out_shape, DType::Bool)?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let l_h = runtime.upload_bytes(bytemuck::cast_slice(&l_u32));
            let r_h = runtime.upload_bytes(bytemuck::cast_slice(&r_u32));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                binary_bool_and_broadcast_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, rank),
                    BufferArg::from_raw_parts(l_h, rank),
                    BufferArg::from_raw_parts(r_h, rank),
                    rank,
                );
            }
            return Ok(out);
        }

        if matches!(lhs.dtype(), DType::I32 | DType::I64)
            && matches!(rhs.dtype(), DType::I32 | DType::I64)
        {
            let out_dtype = if lhs.dtype() == DType::I64 || rhs.dtype() == DType::I64 {
                DType::I64
            } else {
                DType::I32
            };
            let out = CubeTensor::empty(runtime, out_shape, out_dtype)?;
            if out.numel() == 0 {
                return Ok(out);
            }
            let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
            let l_h = runtime.upload_bytes(bytemuck::cast_slice(&l_u32));
            let r_h = runtime.upload_bytes(bytemuck::cast_slice(&r_u32));
            let (cube_count, cube_dim) = launch_grid_1d(out.numel());
            unsafe {
                binary_i32_broadcast_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(lhs.handle().clone(), lhs.numel()),
                    BufferArg::from_raw_parts(rhs.handle().clone(), rhs.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    BufferArg::from_raw_parts(shape_h, rank),
                    BufferArg::from_raw_parts(l_h, rank),
                    BufferArg::from_raw_parts(r_h, rank),
                    rank,
                    3u32,
                );
            }
            return Ok(out);
        }

        Err(CubeTorchError::UnsupportedDType {
            dtype: format!("{} (in '{}')", lhs.dtype().canonical_name(), self.name),
        })
    }
}

/// [`OpKernel`] implementing `aten.where.self` (`cond ? x : y` with N-D broadcasting).
struct WhereKernel;

impl OpKernel for WhereKernel {
    fn name(&self) -> &'static str {
        "aten.where.self"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        _attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 3)?;
        validate_contiguous(self.name(), inputs)?;
        let cond = inputs[0];
        let x = inputs[1];
        let y = inputs[2];

        if cond.dtype() != DType::Bool {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} (where condition must be bool)",
                    cond.dtype().canonical_name()
                ),
            });
        }
        if x.dtype() != y.dtype() {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} vs {} (where branches must share dtype)",
                    x.dtype().canonical_name(),
                    y.dtype().canonical_name()
                ),
            });
        }

        let xy_shape = CubeTensor::broadcast_shape(self.name(), x.shape(), y.shape())?;
        let out_shape = CubeTensor::broadcast_shape(self.name(), cond.shape(), &xy_shape)?;
        let out = CubeTensor::empty(runtime, out_shape.clone(), x.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }

        let c_bstrides = CubeTensor::broadcast_strides(cond.shape(), cond.strides(), &out_shape);
        let x_bstrides = CubeTensor::broadcast_strides(x.shape(), x.strides(), &out_shape);
        let y_bstrides = CubeTensor::broadcast_strides(y.shape(), y.strides(), &out_shape);
        let out_shape_u32 = to_u32_vec(self.name(), &out_shape)?;
        let c_u32 = to_u32_vec(self.name(), &c_bstrides)?;
        let x_u32 = to_u32_vec(self.name(), &x_bstrides)?;
        let y_u32 = to_u32_vec(self.name(), &y_bstrides)?;
        let rank = out_shape.len();

        let shape_h = runtime.upload_bytes(bytemuck::cast_slice(&out_shape_u32));
        let c_h = runtime.upload_bytes(bytemuck::cast_slice(&c_u32));
        let x_h = runtime.upload_bytes(bytemuck::cast_slice(&x_u32));
        let y_h = runtime.upload_bytes(bytemuck::cast_slice(&y_u32));
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());

        unsafe {
            where_u32_broadcast_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
                BufferArg::from_raw_parts(cond.handle().clone(), cond.numel()),
                BufferArg::from_raw_parts(x.handle().clone(), x.numel()),
                BufferArg::from_raw_parts(y.handle().clone(), y.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                BufferArg::from_raw_parts(shape_h, rank),
                BufferArg::from_raw_parts(c_h, rank),
                BufferArg::from_raw_parts(x_h, rank),
                BufferArg::from_raw_parts(y_h, rank),
                rank,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten._to_copy.default` (dtype conversion).
struct ToCopyKernel;

impl OpKernel for ToCopyKernel {
    fn name(&self) -> &'static str {
        "aten._to_copy.default"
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
        let target = attrs.dtype.unwrap_or(input.dtype());

        if target == input.dtype() {
            return Ok(input.clone());
        }
        if (matches!(input.dtype(), DType::I32 | DType::I64)
            && matches!(target, DType::I32 | DType::I64))
            || (input.dtype().is_float() && target == DType::F32)
        {
            return Ok(input.relabel_dtype(target));
        }

        let out = CubeTensor::empty(runtime, input.shape().to_vec(), target)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let (cube_count, cube_dim) = launch_grid_1d(out.numel());
        match (input.dtype(), target) {
            (DType::F32 | DType::F16 | DType::BF16, DType::F16 | DType::BF16) => unsafe {
                if target == DType::BF16 {
                    cast_bf16_round_kernel::launch_unchecked(
                        runtime.client(),
                        cube_count,
                        cube_dim,
                        BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    );
                } else {
                    cast_f16_round_kernel::launch_unchecked(
                        runtime.client(),
                        cube_count,
                        cube_dim,
                        BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                        BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                    );
                }
            },
            (DType::F32 | DType::F16 | DType::BF16, DType::I32 | DType::I64) => unsafe {
                cast_f32_to_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (DType::F32 | DType::F16 | DType::BF16, DType::Bool) => unsafe {
                cast_f32_to_bool_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (DType::I32 | DType::I64, DType::F32 | DType::F16 | DType::BF16) => unsafe {
                cast_i32_to_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (DType::I32 | DType::I64, DType::Bool) => unsafe {
                cast_i32_to_bool_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (DType::Bool, DType::F32 | DType::F16 | DType::BF16) => unsafe {
                cast_bool_to_f32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (DType::Bool, DType::I32 | DType::I64) => unsafe {
                cast_bool_to_i32_kernel::launch_unchecked(
                    runtime.client(),
                    cube_count,
                    cube_dim,
                    BufferArg::from_raw_parts(input.handle().clone(), input.numel()),
                    BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                );
            },
            (src, dst) => {
                return Err(CubeTorchError::UnsupportedDType {
                    dtype: format!(
                        "{} -> {} (in 'aten._to_copy.default')",
                        src.canonical_name(),
                        dst.canonical_name()
                    ),
                });
            }
        }
        Ok(out)
    }
}

/// Registers all built-in element-wise `ATen` operators in `registry`.
pub(crate) fn register_elementwise_ops(registry: &mut OpRegistry) {
    // Binary tensor ops
    registry.register(BinaryElementwiseKernel::<AddOp>::new(
        "aten.add.Tensor",
        Some(0),
    ));
    registry.register(BinaryElementwiseKernel::<SubOp>::new(
        "aten.sub.Tensor",
        Some(1),
    ));
    registry.register(BinaryElementwiseKernel::<MulOp>::new(
        "aten.mul.Tensor",
        Some(2),
    ));
    registry.register(BinaryElementwiseKernel::<DivOp>::new(
        "aten.div.Tensor",
        None,
    ));
    registry.register(BinaryElementwiseKernel::<ReluBackwardOp>::new(
        "aten.threshold_backward.default",
        None,
    ));

    // Unary math / activation ops
    registry.register(UnaryElementwiseKernel::<ReluOp>::new("aten.relu.default"));
    registry.register(UnaryElementwiseKernel::<NegOp>::new("aten.neg.default"));
    registry.register(UnaryElementwiseKernel::<ExpOp>::new("aten.exp.default"));
    registry.register(UnaryElementwiseKernel::<LogOp>::new("aten.log.default"));
    registry.register(UnaryElementwiseKernel::<SqrtOp>::new("aten.sqrt.default"));
    registry.register(UnaryElementwiseKernel::<RsqrtOp>::new("aten.rsqrt.default"));
    registry.register(UnaryElementwiseKernel::<SigmoidOp>::new(
        "aten.sigmoid.default",
    ));
    registry.register(UnaryElementwiseKernel::<TanhOp>::new("aten.tanh.default"));
    registry.register(UnaryElementwiseKernel::<AbsOp>::new("aten.abs.default"));
    registry.register(UnaryElementwiseKernel::<SignOp>::new("aten.sign.default"));

    // Scalar binary & clamp ops
    registry.register(ScalarBinaryKernel {
        name: "aten.add.Scalar",
        kind: 0,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.sub.Scalar",
        kind: 1,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.mul.Scalar",
        kind: 2,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.div.Scalar",
        kind: 3,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.pow.Tensor_Scalar",
        kind: 4,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.bitwise_and.Scalar",
        kind: 5,
    });
    registry.register(ScalarBinaryKernel {
        name: "aten.fmod.Scalar",
        kind: 6,
    });
    registry.register(ClampKernel);

    // Scalar comparison ops
    registry.register(ScalarCmpKernel {
        name: "aten.eq.Scalar",
        kind: 0,
    });
    registry.register(ScalarCmpKernel {
        name: "aten.ne.Scalar",
        kind: 1,
    });
    registry.register(ScalarCmpKernel {
        name: "aten.lt.Scalar",
        kind: 2,
    });
    registry.register(ScalarCmpKernel {
        name: "aten.le.Scalar",
        kind: 3,
    });
    registry.register(ScalarCmpKernel {
        name: "aten.gt.Scalar",
        kind: 4,
    });
    registry.register(ScalarCmpKernel {
        name: "aten.ge.Scalar",
        kind: 5,
    });

    // Tensor comparison ops
    registry.register(TensorCmpKernel {
        name: "aten.eq.Tensor",
        kind: 0,
    });
    registry.register(TensorCmpKernel {
        name: "aten.ne.Tensor",
        kind: 1,
    });
    registry.register(TensorCmpKernel {
        name: "aten.lt.Tensor",
        kind: 2,
    });
    registry.register(TensorCmpKernel {
        name: "aten.le.Tensor",
        kind: 3,
    });
    registry.register(TensorCmpKernel {
        name: "aten.gt.Tensor",
        kind: 4,
    });
    registry.register(TensorCmpKernel {
        name: "aten.ge.Tensor",
        kind: 5,
    });

    // Boolean / bitwise logic, conditional select, and cast
    registry.register(BoolNotKernel {
        name: "aten.logical_not.default",
    });
    registry.register(BoolNotKernel {
        name: "aten.bitwise_not.default",
    });
    registry.register(AndKernel {
        name: "aten.logical_and.default",
    });
    registry.register(AndKernel {
        name: "aten.bitwise_and.Tensor",
    });
    registry.register(WhereKernel);
    registry.register(ToCopyKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn unary_math_scalar_clamp_cmp_where_and_cast() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let x = CubeTensor::from_f32_slice(&rt, &[-2.0, 0.0, 1.0, 4.0], vec![4]).unwrap();

        let clamped = reg
            .get("aten.clamp.default")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    ints: vec![1, 1],
                    floats: vec![-1.0, 2.0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(clamped.to_f32_vec(&rt).unwrap(), vec![-1.0, 0.0, 1.0, 2.0]);

        let cond = reg
            .get("aten.gt.Scalar")
            .unwrap()
            .execute(
                &rt,
                &[&x],
                &OpAttrs {
                    floats: vec![0.0],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(cond.to_host_bytes(&rt).unwrap(), vec![0, 0, 1, 1]);

        let zeros = CubeTensor::from_f32_slice(&rt, &[0.0; 4], vec![4]).unwrap();
        let selected = reg
            .get("aten.where.self")
            .unwrap()
            .execute(&rt, &[&cond, &x, &zeros], &OpAttrs::default())
            .unwrap();
        assert_eq!(selected.to_f32_vec(&rt).unwrap(), vec![0.0, 0.0, 1.0, 4.0]);

        let as_f32 = reg
            .get("aten._to_copy.default")
            .unwrap()
            .execute(
                &rt,
                &[&cond],
                &OpAttrs {
                    dtype: Some(DType::F32),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(as_f32.to_f32_vec(&rt).unwrap(), vec![0.0, 0.0, 1.0, 1.0]);

        let precise = CubeTensor::from_f32_slice(&rt, &[1.0001], vec![1]).unwrap();
        let as_f16 = reg
            .get("aten._to_copy.default")
            .unwrap()
            .execute(
                &rt,
                &[&precise],
                &OpAttrs {
                    dtype: Some(DType::F16),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        let rounded = reg
            .get("aten._to_copy.default")
            .unwrap()
            .execute(
                &rt,
                &[&as_f16],
                &OpAttrs {
                    dtype: Some(DType::F32),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(rounded.to_f32_vec(&rt).unwrap(), vec![1.0]);

        let as_bf16 = reg
            .get("aten._to_copy.default")
            .unwrap()
            .execute(
                &rt,
                &[&precise],
                &OpAttrs {
                    dtype: Some(DType::BF16),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        let rounded_bf16 = reg
            .get("aten._to_copy.default")
            .unwrap()
            .execute(
                &rt,
                &[&as_bf16],
                &OpAttrs {
                    dtype: Some(DType::F32),
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert_eq!(rounded_bf16.to_f32_vec(&rt).unwrap(), vec![1.0]);

        let remainder = reg
            .get("aten.fmod.Scalar")
            .unwrap()
            .execute(
                &rt,
                &[&precise],
                &OpAttrs {
                    floats: vec![0.5],
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        assert!((remainder.to_f32_vec(&rt).unwrap()[0] - 0.0001).abs() < 1e-6);

        let ints = CubeTensor::from_i32_device_slice(&rt, &[0, 1], vec![2], DType::I32).unwrap();
        let inverted = reg
            .get("aten.bitwise_not.default")
            .unwrap()
            .execute(&rt, &[&ints], &OpAttrs::default())
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, i32>(&inverted.to_host_bytes(&rt).unwrap()),
            &[-1, -2]
        );
    }
}
