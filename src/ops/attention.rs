//! Fused scaled dot-product attention (`FlashAttention`) `CubeCL` kernel.
//!
//! Isolated from [`crate::ops::matmul`] per the Single Responsibility Principle so attention
//! kernels evolve independently of general matrix multiplication.

use cubecl::prelude::*;

use crate::{
    error::{CubeTorchError, Result},
    ops::{
        OpAttrs, OpKernel, OpRegistry, promoted_float_dtype, validate_arity,
        validate_f32_contiguous,
    },
    runtime::ComputeRuntime,
    tensor::{CubeTensor, TensorStorage},
};

/// Single-pass online `FlashAttention` kernel for `[B, H, T, D]` (`D <= 128`).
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

    let mut m_i = f32::new(-1.0e30);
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

        let score = (partial[0] + partial[1]) * scale;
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
        let q = inputs[0];
        let k = inputs[1];
        let v = inputs[2];
        if q.shape().len() != 4 || k.shape() != q.shape() || v.shape() != q.shape() {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!(
                    "expected matching 4-D [B, H, T, D] tensors, got q={:?}, k={:?}, v={:?}",
                    q.shape(),
                    k.shape(),
                    v.shape()
                ),
            });
        }
        let b = q.shape()[0];
        let h = q.shape()[1];
        let t = q.shape()[2];
        let d = q.shape()[3];
        if d > 128 {
            return Err(CubeTorchError::ShapeMismatch {
                op: self.name().to_string(),
                detail: format!("fused SDPA supports head_dim <= 128, got {d}"),
            });
        }
        let out = CubeTensor::empty(runtime, q.shape().to_vec(), promoted_float_dtype(inputs))?;
        if out.numel() == 0 {
            return Ok(out);
        }
        let scale = attrs
            .floats
            .first()
            .copied()
            .unwrap_or_else(|| 1.0 / (d as f64).sqrt()) as f32;
        let is_causal = u32::from(attrs.flag);
        let cube_count = CubeCount::Static(t as u32, h as u32, b as u32);
        let cube_dim = CubeDim::new_1d(128);
        unsafe {
            sdpa_flash_128_kernel::launch_unchecked(
                runtime.client(),
                cube_count,
                cube_dim,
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

/// Registers all attention `ATen` operators in `registry`.
pub(crate) fn register_attention_ops(registry: &mut OpRegistry) {
    registry.register(SdpaFlashKernel);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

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
}
