//! Portable `CubeCL` compute runtime abstraction and client lifecycle management.
//!
//! This module exists to isolate `CubeCL` device discovery and [`Client`] ownership behind
//! the [`ComputeRuntime`] trait so that graph execution and operators remain completely
//! agnostic to whether kernels run on `wgpu`/Vulkan, `cpu`, `cuda`, `hip`, or `metal`.

use cubecl::{
    Device,
    client::Client,
    device::{MetalDevice, WgpuDeviceKind},
    future::block_on,
    server::Handle,
};

use crate::error::{CubeTorchError, Result};

/// Selector for choosing a concrete `CubeCL` compute backend at initialization time.
///
/// All variants exist regardless of which Cargo features are enabled so callers can
/// request a backend by name and receive a structured [`CubeTorchError::DeviceUnavailable`]
/// error if that backend was not linked or has no matching hardware.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Automatically pick the best available backend (prefers Vulkan/SPIR-V via `wgpu`,
    /// then generic `wgpu`, then `cpu`).
    #[default]
    Auto,
    /// Explicit Vulkan backend via `cubecl-wgpu` (targeting SPIR-V on AMD/NVIDIA/Intel GPUs).
    Vulkan,
    /// Portable `wgpu` backend using whichever graphics API the host prefers.
    Wgpu,
    /// Native `CubeCL` CPU runtime.
    Cpu,
    /// Native CUDA runtime on the specified GPU index.
    Cuda(usize),
    /// Native ROCm/HIP runtime on the specified GPU index.
    Hip(usize),
    /// Native Apple Metal runtime.
    Metal,
}

impl BackendKind {
    /// Parses a user-facing backend string (such as `"auto"`, `"vulkan"`, `"wgpu"`,
    /// `"cpu"`, `"cuda"`, `"cuda:0"`, `"hip"`, `"hip:0"`, or `"metal"`) into a [`BackendKind`].
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::DeviceUnavailable`] when `name` does not match any
    /// recognized backend identifier or contains an invalid device index.
    pub fn parse(name: &str) -> Result<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        if let Some(index_str) = normalized.strip_prefix("cuda:") {
            let index =
                index_str
                    .parse::<usize>()
                    .map_err(|_| CubeTorchError::DeviceUnavailable {
                        backend: name.to_string(),
                        detail: "invalid CUDA device index".to_string(),
                    })?;
            return Ok(Self::Cuda(index));
        }
        if let Some(index_str) = normalized.strip_prefix("hip:") {
            let index =
                index_str
                    .parse::<usize>()
                    .map_err(|_| CubeTorchError::DeviceUnavailable {
                        backend: name.to_string(),
                        detail: "invalid HIP device index".to_string(),
                    })?;
            return Ok(Self::Hip(index));
        }

        match normalized.as_str() {
            "auto" => Ok(Self::Auto),
            "vulkan" | "wgpu-spirv" => Ok(Self::Vulkan),
            "wgpu" => Ok(Self::Wgpu),
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda(0)),
            "hip" | "rocm" => Ok(Self::Hip(0)),
            "metal" => Ok(Self::Metal),
            _ => Err(CubeTorchError::DeviceUnavailable {
                backend: name.to_string(),
                detail: "expected one of: auto, vulkan, wgpu, cpu, cuda[:idx], hip[:idx], metal"
                    .to_string(),
            }),
        }
    }

    /// Returns the list of backend names compiled into this binary via Cargo features.
    pub fn compiled_backends() -> Vec<&'static str> {
        let mut backends = Vec::with_capacity(6);
        #[cfg(feature = "wgpu-spirv")]
        backends.push("vulkan");
        #[cfg(feature = "wgpu")]
        backends.push("wgpu");
        #[cfg(feature = "cpu")]
        backends.push("cpu");
        #[cfg(feature = "cuda")]
        backends.push("cuda");
        #[cfg(feature = "hip")]
        backends.push("hip");
        #[cfg(feature = "metal")]
        backends.push("metal");
        backends
    }
}

/// Abstract compute runtime interface used by tensor storage, operators, and the executor.
///
/// Keeping this trait narrow and backend-agnostic enforces both Liskov Substitution (any
/// `CubeCL` runtime can stand in without conditional branching) and Dependency Inversion
/// (high-level execution depends on this trait rather than concrete `wgpu` or `cpu` types).
pub trait ComputeRuntime: Send + Sync {
    /// Returns the underlying `CubeCL` [`Client`] used to dispatch `#[cube]` kernels.
    fn client(&self) -> &Client;

    /// Returns a human-readable identifier for the active `CubeCL` runtime and device.
    fn backend_name(&self) -> &str;

    /// Allocates an uninitialized device buffer of `byte_len` bytes.
    ///
    /// Note: `CubeCL` requires non-zero allocations for zero-sized buffers on some backends,
    /// so implementations clamp `0` to a minimal valid allocation while callers track logical
    /// element counts separately.
    fn alloc_empty(&self, byte_len: usize) -> Handle;

    /// Uploads a contiguous host byte slice into a newly allocated device buffer.
    fn upload_bytes(&self, bytes: &[u8]) -> Handle;

    /// Reads the entire contents of a device buffer back to host memory, synchronizing first.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::RuntimeExecution`] if the `CubeCL` server fails to read back
    /// the device handle.
    fn download_bytes(&self, handle: Handle) -> Result<Vec<u8>>;

    /// Reads several device buffers with one batched runtime request.
    ///
    /// # Errors
    /// Returns [`CubeTorchError::RuntimeExecution`] if any readback fails.
    fn download_bytes_batch(&self, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>>;

    /// Blocks until all queued kernels on this runtime's stream have finished executing.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::RuntimeExecution`] if the device fails to synchronize.
    fn sync(&self) -> Result<()>;
}

/// Concrete [`ComputeRuntime`] backed by a `CubeCL` [`Client`].
///
/// Owns a cloneable `CubeCL` [`Client`] handle and caches its display name so repeated
/// inspections do not re-query the runtime.
#[derive(Clone)]
pub struct CubeClientRuntime {
    /// Active `CubeCL` client used for memory management and kernel launches.
    client: Client,
    /// Human-readable runtime and adapter name reported by `CubeCL`.
    name: String,
}

impl CubeClientRuntime {
    /// Resolves `kind` to a concrete [`Device`] and initializes its `CubeCL` [`Client`].
    ///
    /// For [`BackendKind::Auto`], prefers discrete/default Vulkan (`wgpu-spirv`), then
    /// portable `wgpu`, then `cpu`, returning an error only if no linked backend is usable.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::DeviceUnavailable`] when the requested backend is not linked
    /// or has no matching hardware on the current machine.
    pub fn new(kind: BackendKind) -> Result<Self> {
        let device = resolve_device(kind)?;
        let client = device.client();
        let name = client.name().to_string();
        Ok(Self { client, name })
    }
}

impl ComputeRuntime for CubeClientRuntime {
    fn client(&self) -> &Client {
        &self.client
    }

    fn backend_name(&self) -> &str {
        &self.name
    }

    fn alloc_empty(&self, byte_len: usize) -> Handle {
        // Guard against 0-byte device allocations, which are disallowed on Vulkan/wgpu.
        let alloc_bytes = byte_len.max(4);
        self.client.empty(alloc_bytes)
    }

    fn upload_bytes(&self, bytes: &[u8]) -> Handle {
        if bytes.is_empty() {
            return self.client.empty(4);
        }
        self.client.create_from_slice(bytes)
    }

    fn download_bytes(&self, handle: Handle) -> Result<Vec<u8>> {
        self.client
            .read_one(handle)
            .map(|bytes| bytes.to_vec())
            .map_err(|err| CubeTorchError::RuntimeExecution {
                detail: err.to_string(),
            })
    }

    fn download_bytes_batch(&self, handles: Vec<Handle>) -> Result<Vec<Vec<u8>>> {
        self.client
            .read(handles)
            .map(|chunks| chunks.into_iter().map(|bytes| bytes.to_vec()).collect())
            .map_err(|err| CubeTorchError::RuntimeExecution {
                detail: err.to_string(),
            })
    }

    fn sync(&self) -> Result<()> {
        block_on(self.client.sync()).map_err(|err| CubeTorchError::RuntimeExecution {
            detail: err.to_string(),
        })
    }
}

/// Resolves a [`BackendKind`] into a verified `CubeCL` [`Device`].
///
/// # Errors
///
/// Returns [`CubeTorchError::DeviceUnavailable`] if the requested runtime is not compiled
/// in or has no available device on this host.
fn resolve_device(kind: BackendKind) -> Result<Device> {
    match kind {
        BackendKind::Auto => Device::cuda(0)
            .or_else(|_| Device::rocm(0))
            .or_else(|_| Device::metal(MetalDevice::default()))
            .or_else(|_| Device::vulkan(WgpuDeviceKind::default()))
            .or_else(|_| Device::wgpu(WgpuDeviceKind::default()))
            .or_else(|_| Device::cpu())
            .map_err(|err| CubeTorchError::DeviceUnavailable {
                backend: "auto".to_string(),
                detail: err.to_string(),
            }),
        BackendKind::Vulkan => Device::vulkan(WgpuDeviceKind::default()).map_err(|err| {
            CubeTorchError::DeviceUnavailable {
                backend: "vulkan".to_string(),
                detail: err.to_string(),
            }
        }),
        BackendKind::Wgpu => Device::wgpu(WgpuDeviceKind::default()).map_err(|err| {
            CubeTorchError::DeviceUnavailable {
                backend: "wgpu".to_string(),
                detail: err.to_string(),
            }
        }),
        BackendKind::Cpu => Device::cpu().map_err(|err| CubeTorchError::DeviceUnavailable {
            backend: "cpu".to_string(),
            detail: err.to_string(),
        }),
        BackendKind::Cuda(index) => {
            Device::cuda(index).map_err(|err| CubeTorchError::DeviceUnavailable {
                backend: format!("cuda:{index}"),
                detail: err.to_string(),
            })
        }
        BackendKind::Hip(index) => {
            Device::rocm(index).map_err(|err| CubeTorchError::DeviceUnavailable {
                backend: format!("hip:{index}"),
                detail: err.to_string(),
            })
        }
        BackendKind::Metal => {
            Device::metal(MetalDevice::default()).map_err(|err| CubeTorchError::DeviceUnavailable {
                backend: "metal".to_string(),
                detail: err.to_string(),
            })
        }
    }
}
