//! Fused scaled dot-product attention (`FlashAttention` forward & backward) `CubeCL` kernels.
//!
//! Isolated from [`crate::ops::matmul`] per the Single Responsibility Principle so attention
//! kernels evolve independently of general matrix multiplication. All forward and backward
//! passes operate online without materializing `O(T^2)` attention matrices in VRAM.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, promoted_float_dtype, validate_arity,
        validate_f32_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Reduces 128 values in `partial[0..128]` down to their sum (`partial[0] + partial[1]`).
#[cube]
fn reduce_sum_128(partial: &mut Shared<[f32]>, tid: u32) -> f32 {
    sync_cube();
    if tid < 64u32 {
        partial[tid as usize] += partial[(tid + 64u32) as usize];
    }
    sync_cube();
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
    partial[0] + partial[1]
}

/// Single-pass online `FlashAttention` forward kernel for `[B, H, T, D]` (`D <= 128`).
///
/// Each 128-thread workgroup computes one query row `(b, h, q_pos)` with online softmax
/// rescaling, avoiding any `T x T` attention score materialization in VRAM.
#[cube(launch_unchecked)]
fn sdpa_flash_128_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    t_len: u32,
    h_num: u32,
    d_head: u32,
    is_causal: u32,
    scale: f32,
) {
    let mut partial = Shared::<[f32]>::new_slice(128usize);

    let q_pos = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_X;

    let head_base = (b * h_num + h) * t_len * d_head;
    let q_val = if tid < d_head {
        q[(head_base + q_pos * d_head + tid) as usize]
    } else {
        0.0f32
    };

    let mut m_i = f32::new(f64::NEG_INFINITY);
    let mut l_i = f32::new(0.0);
    let mut acc = f32::new(0.0);

    let k_end = if is_causal != 0u32 {
        q_pos + 1u32
    } else {
        t_len
    };

    for k_pos in 0..k_end {
        let kv_offset = head_base + k_pos * d_head + tid;
        let k_val = if tid < d_head {
            k[kv_offset as usize]
        } else {
            0.0f32
        };

        partial[tid as usize] = q_val * k_val;
        let score = reduce_sum_128(&mut partial, tid) * scale;
        let m_new = if score > m_i { score } else { m_i };
        let alpha = (m_i - m_new).exp();
        let p = (score - m_new).exp();
        l_i = l_i * alpha + p;

        let v_val = if tid < d_head {
            v[kv_offset as usize]
        } else {
            0.0f32
        };
        acc = acc * alpha + p * v_val;
        m_i = m_new;
        sync_cube();
    }

    if tid < d_head {
        out[(head_base + q_pos * d_head + tid) as usize] = acc / l_i;
    }
}

/// Computes per-query log-sum-exp `LSE[b, h, q] = m_i + ln(l_i)` in `O(B * H * T)` memory
/// so `FlashAttention` backward never materializes `T x T` attention probabilities.
#[cube(launch_unchecked)]
fn sdpa_lse_128_kernel(
    q: &[f32],
    k: &[f32],
    lse: &mut [f32],
    t_len: u32,
    h_num: u32,
    d_head: u32,
    is_causal: u32,
    scale: f32,
) {
    let mut partial = Shared::<[f32]>::new_slice(128usize);

    let q_pos = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_X;

    let head_base = (b * h_num + h) * t_len * d_head;
    let q_val = if tid < d_head {
        q[(head_base + q_pos * d_head + tid) as usize]
    } else {
        0.0f32
    };

    let mut m_i = f32::new(f64::NEG_INFINITY);
    let mut l_i = f32::new(0.0);

    let k_end = if is_causal != 0u32 {
        q_pos + 1u32
    } else {
        t_len
    };

    for k_pos in 0..k_end {
        let k_val = if tid < d_head {
            k[(head_base + k_pos * d_head + tid) as usize]
        } else {
            0.0f32
        };
        partial[tid as usize] = q_val * k_val;
        let score = reduce_sum_128(&mut partial, tid) * scale;
        let m_new = if score > m_i { score } else { m_i };
        let alpha = (m_i - m_new).exp();
        let p = (score - m_new).exp();
        l_i = l_i * alpha + p;
        m_i = m_new;
        sync_cube();
    }

    if tid == 0u32 {
        lse[((b * h_num + h) * t_len + q_pos) as usize] = m_i + l_i.ln();
    }
}

/// Fused `FlashAttention` backward kernel computing `dQ[b, h, q_pos, :]` in `O(1)` extra VRAM.
#[cube(launch_unchecked)]
fn sdpa_bwd_dq_128_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    lse: &[f32],
    d_vec: &[f32],
    dq: &mut [f32],
    t_len: u32,
    h_num: u32,
    d_head: u32,
    is_causal: u32,
    scale: f32,
) {
    let mut partial = Shared::<[f32]>::new_slice(128usize);

    let q_pos = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_X;

    let bh = b * h_num + h;
    let head_base = bh * t_len * d_head;
    let q_off = head_base + q_pos * d_head + tid;
    let q_val = if tid < d_head {
        q[q_off as usize]
    } else {
        0.0f32
    };
    let do_val = if tid < d_head {
        dout[q_off as usize]
    } else {
        0.0f32
    };
    let lse_i = lse[(bh * t_len + q_pos) as usize];
    let d_i = d_vec[(bh * t_len + q_pos) as usize];

    let mut dq_acc = f32::new(0.0);
    let k_end = if is_causal != 0u32 {
        q_pos + 1u32
    } else {
        t_len
    };

    for k_pos in 0..k_end {
        let kv_off = head_base + k_pos * d_head + tid;
        let k_val = if tid < d_head {
            k[kv_off as usize]
        } else {
            0.0f32
        };
        let v_val = if tid < d_head {
            v[kv_off as usize]
        } else {
            0.0f32
        };

        partial[tid as usize] = q_val * k_val;
        let score = reduce_sum_128(&mut partial, tid) * scale;
        let p = (score - lse_i).exp();
        sync_cube();

        partial[tid as usize] = do_val * v_val;
        let dp = reduce_sum_128(&mut partial, tid);
        let ds = p * (dp - d_i) * scale;
        dq_acc += ds * k_val;
        sync_cube();
    }

    if tid < d_head {
        dq[q_off as usize] = dq_acc;
    }
}

/// Fused `FlashAttention` backward kernel computing `dK[b, h, k_pos, :]` race-free (zero atomics).
#[cube(launch_unchecked)]
fn sdpa_bwd_dk_128_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    lse: &[f32],
    d_vec: &[f32],
    dk: &mut [f32],
    t_len: u32,
    h_num: u32,
    d_head: u32,
    is_causal: u32,
    scale: f32,
) {
    let mut partial = Shared::<[f32]>::new_slice(128usize);

    let k_pos = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_X;

    let bh = b * h_num + h;
    let head_base = bh * t_len * d_head;
    let kv_off = head_base + k_pos * d_head + tid;
    let k_val = if tid < d_head {
        k[kv_off as usize]
    } else {
        0.0f32
    };
    let v_val = if tid < d_head {
        v[kv_off as usize]
    } else {
        0.0f32
    };

    let mut dk_acc = f32::new(0.0);
    let q_start = if is_causal != 0u32 { k_pos } else { 0u32 };

    for q_pos in q_start..t_len {
        let q_off = head_base + q_pos * d_head + tid;
        let q_val = if tid < d_head {
            q[q_off as usize]
        } else {
            0.0f32
        };
        let do_val = if tid < d_head {
            dout[q_off as usize]
        } else {
            0.0f32
        };
        let lse_i = lse[(bh * t_len + q_pos) as usize];
        let d_i = d_vec[(bh * t_len + q_pos) as usize];

        partial[tid as usize] = q_val * k_val;
        let score = reduce_sum_128(&mut partial, tid) * scale;
        let p = (score - lse_i).exp();
        sync_cube();

        partial[tid as usize] = do_val * v_val;
        let dp = reduce_sum_128(&mut partial, tid);
        let ds = p * (dp - d_i) * scale;
        dk_acc += ds * q_val;
        sync_cube();
    }

    if tid < d_head {
        dk[kv_off as usize] = dk_acc;
    }
}

/// Fused `FlashAttention` backward kernel computing `dV[b, h, k_pos, :]` race-free (zero atomics).
#[cube(launch_unchecked)]
fn sdpa_bwd_dv_128_kernel(
    q: &[f32],
    k: &[f32],
    dout: &[f32],
    lse: &[f32],
    dv: &mut [f32],
    t_len: u32,
    h_num: u32,
    d_head: u32,
    is_causal: u32,
    scale: f32,
) {
    let mut partial = Shared::<[f32]>::new_slice(128usize);

    let k_pos = CUBE_POS_X;
    let h = CUBE_POS_Y;
    let b = CUBE_POS_Z;
    let tid = UNIT_POS_X;

    let bh = b * h_num + h;
    let head_base = bh * t_len * d_head;
    let kv_off = head_base + k_pos * d_head + tid;
    let k_val = if tid < d_head {
        k[kv_off as usize]
    } else {
        0.0f32
    };

    let mut dv_acc = f32::new(0.0);
    let q_start = if is_causal != 0u32 { k_pos } else { 0u32 };

    for q_pos in q_start..t_len {
        let q_off = head_base + q_pos * d_head + tid;
        let q_val = if tid < d_head {
            q[q_off as usize]
        } else {
            0.0f32
        };
        let do_val = if tid < d_head {
            dout[q_off as usize]
        } else {
            0.0f32
        };
        let lse_i = lse[(bh * t_len + q_pos) as usize];

        partial[tid as usize] = q_val * k_val;
        let score = reduce_sum_128(&mut partial, tid) * scale;
        let p = (score - lse_i).exp();
        dv_acc += p * do_val;
        sync_cube();
    }

    if tid < d_head {
        dv[kv_off as usize] = dv_acc;
    }
}

/// Validates matching 4-D `[B, H, T, D]` (`D <= 128`) attention tensors and extracts `(B, H, T, D)`.
fn validate_sdpa_4d(op: &str, tensors: &[&CubeTensor]) -> Result<(usize, usize, usize, usize)> {
    let q = tensors[0];
    if q.shape().len() != 4 || tensors.iter().any(|t| t.shape() != q.shape()) {
        return Err(CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!(
                "expected matching 4-D [B, H, T, D] tensors, got q={:?}",
                q.shape()
            ),
        });
    }
    let (b, h, t, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
    if d > 128 {
        return Err(CubeTorchError::ShapeMismatch {
            op: op.to_string(),
            detail: format!("fused SDPA supports head_dim <= 128, got {d}"),
        });
    }
    Ok((b, h, t, d))
}

/// Resolves the attention scaling factor from `attrs.floats[0]` or defaults to `1 / sqrt(d)`.
fn resolve_sdpa_scale(attrs: &OpAttrs, d: usize) -> f32 {
    attrs
        .floats
        .first()
        .map_or((1.0 / (d as f64).sqrt()) as f32, |&s| s as f32)
}

/// Validates F32 backward auxiliary tensors with exact `[B, H, T]` shapes.
fn validate_sdpa_3d_f32(
    op: &str,
    tensors: &[&CubeTensor],
    expected_shape: &[usize; 3],
) -> Result<()> {
    for tensor in tensors {
        if tensor.dtype() != DType::F32 {
            return Err(CubeTorchError::UnsupportedDType {
                dtype: format!(
                    "{} (backward LSE/d_vec must be float32)",
                    tensor.dtype().canonical_name()
                ),
            });
        }
        if tensor.shape() != expected_shape {
            return Err(CubeTorchError::ShapeMismatch {
                op: op.to_string(),
                detail: format!(
                    "expected backward LSE/d_vec shape {expected_shape:?}, got {:?}",
                    tensor.shape()
                ),
            });
        }
    }
    Ok(())
}

/// [`OpKernel`] implementing fused `FlashAttention` `aten.sdpa_causal.default` on `[B, H, T, D]`.
struct SdpaFlashKernel;

impl OpKernel for SdpaFlashKernel {
    fn name(&self) -> &'static str {
        "aten.sdpa_causal.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 3)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let (b, h, t, d) = validate_sdpa_4d(self.name(), inputs)?;
        let (q, k, v) = (inputs[0], inputs[1], inputs[2]);
        let out = CubeTensor::empty(runtime, q.shape().to_vec(), promoted_float_dtype(inputs))?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = resolve_sdpa_scale(attrs, d);
        let is_causal = u32::from(attrs.flag);
        unsafe {
            sdpa_flash_128_kernel::launch_unchecked(
                runtime.client(),
                CubeCount::Static(t as u32, h as u32, b as u32),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(q.handle().clone(), q.numel()),
                BufferArg::from_raw_parts(k.handle().clone(), k.numel()),
                BufferArg::from_raw_parts(v.handle().clone(), v.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                t as u32,
                h as u32,
                d as u32,
                is_causal,
                scale,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.sdpa_lse.default(q, k) -> [B, H, T]` log-sum-exp.
struct SdpaLseKernel;

impl OpKernel for SdpaLseKernel {
    fn name(&self) -> &'static str {
        "aten.sdpa_lse.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 2)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let (b, h, t, d) = validate_sdpa_4d(self.name(), inputs)?;
        let (q, k) = (inputs[0], inputs[1]);
        let out = CubeTensor::empty(runtime, vec![b, h, t], DType::F32)?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = resolve_sdpa_scale(attrs, d);
        let is_causal = u32::from(attrs.flag);
        unsafe {
            sdpa_lse_128_kernel::launch_unchecked(
                runtime.client(),
                CubeCount::Static(t as u32, h as u32, b as u32),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(q.handle().clone(), q.numel()),
                BufferArg::from_raw_parts(k.handle().clone(), k.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                t as u32,
                h as u32,
                d as u32,
                is_causal,
                scale,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.sdpa_bwd_dq.default(q, k, v, dout, lse, d_vec) -> dQ`.
struct SdpaBwdDqKernel;

impl OpKernel for SdpaBwdDqKernel {
    fn name(&self) -> &'static str {
        "aten.sdpa_bwd_dq.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 6)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let (b, h, t, d) = validate_sdpa_4d(self.name(), &inputs[..4])?;
        let (q, k, v, dout, lse, d_vec) = (
            inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        );
        validate_sdpa_3d_f32(self.name(), &[lse, d_vec], &[b, h, t])?;
        let out = CubeTensor::empty(runtime, q.shape().to_vec(), q.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = resolve_sdpa_scale(attrs, d);
        let is_causal = u32::from(attrs.flag);
        unsafe {
            sdpa_bwd_dq_128_kernel::launch_unchecked(
                runtime.client(),
                CubeCount::Static(t as u32, h as u32, b as u32),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(q.handle().clone(), q.numel()),
                BufferArg::from_raw_parts(k.handle().clone(), k.numel()),
                BufferArg::from_raw_parts(v.handle().clone(), v.numel()),
                BufferArg::from_raw_parts(dout.handle().clone(), dout.numel()),
                BufferArg::from_raw_parts(lse.handle().clone(), lse.numel()),
                BufferArg::from_raw_parts(d_vec.handle().clone(), d_vec.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                t as u32,
                h as u32,
                d as u32,
                is_causal,
                scale,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.sdpa_bwd_dk.default(q, k, v, dout, lse, d_vec) -> dK`.
struct SdpaBwdDkKernel;

impl OpKernel for SdpaBwdDkKernel {
    fn name(&self) -> &'static str {
        "aten.sdpa_bwd_dk.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 6)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let (b, h, t, d) = validate_sdpa_4d(self.name(), &inputs[..4])?;
        let (q, k, v, dout, lse, d_vec) = (
            inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5],
        );
        validate_sdpa_3d_f32(self.name(), &[lse, d_vec], &[b, h, t])?;
        let out = CubeTensor::empty(runtime, k.shape().to_vec(), k.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = resolve_sdpa_scale(attrs, d);
        let is_causal = u32::from(attrs.flag);
        unsafe {
            sdpa_bwd_dk_128_kernel::launch_unchecked(
                runtime.client(),
                CubeCount::Static(t as u32, h as u32, b as u32),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(q.handle().clone(), q.numel()),
                BufferArg::from_raw_parts(k.handle().clone(), k.numel()),
                BufferArg::from_raw_parts(v.handle().clone(), v.numel()),
                BufferArg::from_raw_parts(dout.handle().clone(), dout.numel()),
                BufferArg::from_raw_parts(lse.handle().clone(), lse.numel()),
                BufferArg::from_raw_parts(d_vec.handle().clone(), d_vec.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                t as u32,
                h as u32,
                d as u32,
                is_causal,
                scale,
            );
        }
        Ok(out)
    }
}

/// [`OpKernel`] implementing `aten.sdpa_bwd_dv.default(q, k, dout, lse) -> dV`.
struct SdpaBwdDvKernel;

impl OpKernel for SdpaBwdDvKernel {
    fn name(&self) -> &'static str {
        "aten.sdpa_bwd_dv.default"
    }

    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        inputs: &[&CubeTensor],
        attrs: &OpAttrs,
    ) -> Result<CubeTensor> {
        validate_arity(self.name(), inputs, 4)?;
        validate_f32_contiguous(self.name(), inputs)?;
        let (b, h, t, d) = validate_sdpa_4d(self.name(), &inputs[..3])?;
        let (q, k, dout, lse) = (inputs[0], inputs[1], inputs[2], inputs[3]);
        validate_sdpa_3d_f32(self.name(), &[lse], &[b, h, t])?;
        let out = CubeTensor::empty(runtime, k.shape().to_vec(), k.dtype())?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = resolve_sdpa_scale(attrs, d);
        let is_causal = u32::from(attrs.flag);
        unsafe {
            sdpa_bwd_dv_128_kernel::launch_unchecked(
                runtime.client(),
                CubeCount::Static(t as u32, h as u32, b as u32),
                CubeDim::new_1d(128),
                BufferArg::from_raw_parts(q.handle().clone(), q.numel()),
                BufferArg::from_raw_parts(k.handle().clone(), k.numel()),
                BufferArg::from_raw_parts(dout.handle().clone(), dout.numel()),
                BufferArg::from_raw_parts(lse.handle().clone(), lse.numel()),
                BufferArg::from_raw_parts(out.handle().clone(), out.numel()),
                t as u32,
                h as u32,
                d as u32,
                is_causal,
                scale,
            );
        }
        Ok(out)
    }
}

/// Registers all attention `ATen` operators in `registry`.
pub(crate) fn register_attention_ops(registry: &mut OpRegistry) {
    registry.register(SdpaFlashKernel);
    registry.register(SdpaLseKernel);
    registry.register(SdpaBwdDqKernel);
    registry.register(SdpaBwdDkKernel);
    registry.register(SdpaBwdDvKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn sdpa_scale_honors_supplied_values_and_defaults_only_when_empty() {
        for scale in [0.0, -0.25, 2.0] {
            let attrs = OpAttrs {
                floats: vec![scale],
                ..OpAttrs::default()
            };
            assert_eq!(resolve_sdpa_scale(&attrs, 4), scale as f32);
        }
        assert_eq!(resolve_sdpa_scale(&OpAttrs::default(), 4), 0.5);
    }

    #[test]
    fn sdpa_backward_aux_validation_requires_exact_f32_bht() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let valid = CubeTensor::from_f32_slice(&rt, &[0.0], vec![1, 1, 1]).unwrap();
        let bf16 = CubeTensor::from_host_bytes(&rt, &[0, 0], vec![1, 1, 1], DType::BF16).unwrap();
        let wrong_shape = CubeTensor::from_f32_slice(&rt, &[0.0, 0.0], vec![1, 1, 2]).unwrap();

        assert!(validate_sdpa_3d_f32("test", &[&valid, &valid], &[1, 1, 1]).is_ok());
        for invalid in [&bf16, &wrong_shape] {
            assert!(validate_sdpa_3d_f32("test", &[invalid, &valid], &[1, 1, 1]).is_err());
            assert!(validate_sdpa_3d_f32("test", &[&valid, invalid], &[1, 1, 1]).is_err());
        }
    }

    #[test]
    fn sdpa_handles_scores_below_negative_1e30() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();
        let q =
            CubeTensor::from_f32_slice(&rt, &[3.0e16, 2.0e16, 1.0e16], vec![1, 1, 3, 1]).unwrap();
        let k = CubeTensor::from_f32_slice(&rt, &[-3.0e16, -2.0e16, -1.0e16], vec![1, 1, 3, 1])
            .unwrap();
        let v = CubeTensor::from_f32_slice(&rt, &[10.0, 20.0, 30.0], vec![1, 1, 3, 1]).unwrap();

        let out = reg
            .get("aten.sdpa_causal.default")
            .unwrap()
            .execute(&rt, &[&q, &k, &v], &OpAttrs::default())
            .unwrap();
        assert_eq!(out.to_f32_vec(&rt).unwrap(), vec![30.0; 3]);

        let lse = reg
            .get("aten.sdpa_lse.default")
            .unwrap()
            .execute(&rt, &[&q, &k], &OpAttrs::default())
            .unwrap()
            .to_f32_vec(&rt)
            .unwrap();
        assert!(lse[0].is_finite() && lse[0] < -1.0e30);
    }

    #[test]
    fn sdpa_causal_and_non_causal_match_expected() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();

        let q = CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 0.0, 1.0], vec![1, 1, 2, 2]).unwrap();
        let k = CubeTensor::from_f32_slice(&rt, &[1.0, 0.0, 0.0, 1.0], vec![1, 1, 2, 2]).unwrap();
        let v =
            CubeTensor::from_f32_slice(&rt, &[10.0, 20.0, 30.0, 40.0], vec![1, 1, 2, 2]).unwrap();

        let causal = reg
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
        let got = causal.to_f32_vec(&rt).unwrap();
        assert!((got[0] - 10.0).abs() < 1e-4 && (got[1] - 20.0).abs() < 1e-4);

        let full = reg
            .get("aten.sdpa_causal.default")
            .unwrap()
            .execute(
                &rt,
                &[&q, &k, &v],
                &OpAttrs {
                    flag: false,
                    ..OpAttrs::default()
                },
            )
            .unwrap();
        let got_full = full.to_f32_vec(&rt).unwrap();
        assert!(got_full[0] > 10.0 && got_full[0] < 30.0);
    }

    #[test]
    fn sdpa_bwd_dq_dk_dv_match_finite_differences() {
        let rt = CubeClientRuntime::new(BackendKind::Auto).unwrap();
        let reg = OpRegistry::with_default_ops();
        let shape = vec![1, 1, 3, 2];
        let q_data = [0.4f32, -0.2, 0.1, 0.7, -0.5, 0.3];
        let k_data = [-0.3f32, 0.5, 0.6, -0.1, 0.2, 0.4];
        let v_data = [1.0f32, -0.5, 0.25, 0.8, -0.4, 0.6];
        let dout_data = [0.3f32, -0.7, 0.5, 0.2, -0.1, 0.9];
        let attrs = OpAttrs {
            flag: true,
            ..OpAttrs::default()
        };

        let eval_loss = |qd: &[f32], kd: &[f32], vd: &[f32]| -> f32 {
            let qt = CubeTensor::from_f32_slice(&rt, qd, shape.clone()).unwrap();
            let kt = CubeTensor::from_f32_slice(&rt, kd, shape.clone()).unwrap();
            let vt = CubeTensor::from_f32_slice(&rt, vd, shape.clone()).unwrap();
            let out = reg
                .get("aten.sdpa_causal.default")
                .unwrap()
                .execute(&rt, &[&qt, &kt, &vt], &attrs)
                .unwrap()
                .to_f32_vec(&rt)
                .unwrap();
            out.iter().zip(dout_data.iter()).map(|(o, g)| o * g).sum()
        };

        let qt = CubeTensor::from_f32_slice(&rt, &q_data, shape.clone()).unwrap();
        let kt = CubeTensor::from_f32_slice(&rt, &k_data, shape.clone()).unwrap();
        let vt = CubeTensor::from_f32_slice(&rt, &v_data, shape.clone()).unwrap();
        let dout = CubeTensor::from_f32_slice(&rt, &dout_data, shape.clone()).unwrap();
        let out_vec = reg
            .get("aten.sdpa_causal.default")
            .unwrap()
            .execute(&rt, &[&qt, &kt, &vt], &attrs)
            .unwrap()
            .to_f32_vec(&rt)
            .unwrap();
        let d_vec_data: Vec<f32> = (0..3)
            .map(|r| out_vec[2 * r] * dout_data[2 * r] + out_vec[2 * r + 1] * dout_data[2 * r + 1])
            .collect();
        let d_vec = CubeTensor::from_f32_slice(&rt, &d_vec_data, vec![1, 1, 3]).unwrap();
        let lse = reg
            .get("aten.sdpa_lse.default")
            .unwrap()
            .execute(&rt, &[&qt, &kt], &attrs)
            .unwrap();

        let dq = reg
            .get("aten.sdpa_bwd_dq.default")
            .unwrap()
            .execute(&rt, &[&qt, &kt, &vt, &dout, &lse, &d_vec], &attrs)
            .unwrap()
            .to_f32_vec(&rt)
            .unwrap();
        let dk = reg
            .get("aten.sdpa_bwd_dk.default")
            .unwrap()
            .execute(&rt, &[&qt, &kt, &vt, &dout, &lse, &d_vec], &attrs)
            .unwrap()
            .to_f32_vec(&rt)
            .unwrap();
        let dv = reg
            .get("aten.sdpa_bwd_dv.default")
            .unwrap()
            .execute(&rt, &[&qt, &kt, &dout, &lse], &attrs)
            .unwrap()
            .to_f32_vec(&rt)
            .unwrap();

        let eps = 1e-3f32;
        for i in 0..q_data.len() {
            let mut qp = q_data;
            let mut qm = q_data;
            qp[i] += eps;
            qm[i] -= eps;
            let fd_q =
                (eval_loss(&qp, &k_data, &v_data) - eval_loss(&qm, &k_data, &v_data)) / (2.0 * eps);
            assert!(
                (dq[i] - fd_q).abs() < 2e-3,
                "dq[{i}]={} vs fd={fd_q}",
                dq[i]
            );

            let mut kp = k_data;
            let mut km = k_data;
            kp[i] += eps;
            km[i] -= eps;
            let fd_k =
                (eval_loss(&q_data, &kp, &v_data) - eval_loss(&q_data, &km, &v_data)) / (2.0 * eps);
            assert!(
                (dk[i] - fd_k).abs() < 2e-3,
                "dk[{i}]={} vs fd={fd_k}",
                dk[i]
            );

            let mut vp = v_data;
            let mut vm = v_data;
            vp[i] += eps;
            vm[i] -= eps;
            let fd_v =
                (eval_loss(&q_data, &k_data, &vp) - eval_loss(&q_data, &k_data, &vm)) / (2.0 * eps);
            assert!(
                (dv[i] - fd_v).abs() < 2e-3,
                "dv[{i}]={} vs fd={fd_v}",
                dv[i]
            );
        }
    }
}
