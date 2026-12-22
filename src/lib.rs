//! Crate root and `PyO3` FFI boundary for `cubecl-torch`.
//!
//! This file exists to expose the internal Rust architecture ([`error`], [`runtime`],
//! [`tensor`], [`ops`], [`executor`]) and isolate all `PyO3` Python bindings at the
//! outermost boundary so core `CubeCL` execution logic never depends on Python types.

#![deny(missing_docs)]
#![deny(rustdoc::broken_intra_doc_links)]

pub mod error;
pub mod executor;
pub mod ops;
pub mod runtime;
pub mod tensor;

use std::sync::Arc;

use pyo3::{
    exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError},
    prelude::*,
    types::PyBytes,
};

use crate::{
    error::CubeTorchError,
    executor::{DefaultGraphExecutor, GraphExecutor, GraphNode, GraphPlan},
    ops::{OpAttrs, OpRegistry},
    runtime::{BackendKind, ComputeRuntime, CubeClientRuntime},
    tensor::{CubeTensor, DType, TensorStorage},
};

/// Input tensor payload tuple passed across the Python -> Rust FFI boundary:
/// `(raw_contiguous_bytes, shape, dtype_name)`.
type PyTensorInput<'py> = (Bound<'py, PyBytes>, Vec<usize>, String);

/// Output tensor payload tuple returned across the Rust -> Python FFI boundary:
/// `(raw_contiguous_bytes, shape, canonical_dtype_name)`.
type PyTensorOutput<'py> = (Bound<'py, PyBytes>, Vec<usize>, &'static str);

/// Lowered node attribute tuple passed across the Python -> Rust FFI boundary:
/// `(ints, floats, flag, optional_dtype_name)`.
type PyOpAttrs = (Vec<i64>, Vec<f64>, bool, Option<String>);

/// Lowered FX node tuple passed to `CubeEngine::compile_plan`:
/// `(op_name, input_slot_indices, output_slot_index, attrs)`.
type PyGraphNode = (String, Vec<usize>, usize, PyOpAttrs);

/// Converts an internal [`CubeTorchError`] into the most specific Python exception type.
fn to_py_err(err: CubeTorchError) -> PyErr {
    match err {
        CubeTorchError::UnsupportedOp { .. } | CubeTorchError::UnsupportedDType { .. } => {
            PyNotImplementedError::new_err(err.to_string())
        }
        CubeTorchError::InvalidArity { .. }
        | CubeTorchError::ShapeMismatch { .. }
        | CubeTorchError::InvalidPlan { .. }
        | CubeTorchError::InvalidBufferSize { .. } => PyValueError::new_err(err.to_string()),
        CubeTorchError::DeviceUnavailable { .. } | CubeTorchError::RuntimeExecution { .. } => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

/// Python-visible handle to a tensor resident on the `CubeCL` compute device.
///
/// Uploading static model weights and buffers once as [`PyDeviceTensor`] avoids re-uploading
/// them over `PCIe` on every compiled graph invocation.
#[pyclass(name = "DeviceTensor")]
pub struct PyDeviceTensor {
    /// Device-resident `CubeCL` tensor handle and metadata.
    tensor: CubeTensor,
    /// Runtime that owns the handle.
    runtime: Arc<dyn ComputeRuntime>,
}

#[pymethods]
impl PyDeviceTensor {
    /// Returns the logical shape of this device-resident tensor.
    fn shape(&self) -> Vec<usize> {
        self.tensor.shape().to_vec()
    }

    /// Returns the canonical `PyTorch` dtype name of this device-resident tensor.
    fn dtype(&self) -> &'static str {
        self.tensor.dtype().canonical_name()
    }
}

/// Python-visible `CubeCL` execution engine holding a shared [`ComputeRuntime`],
/// [`OpRegistry`], and [`DefaultGraphExecutor`].
#[pyclass(name = "CubeEngine")]
pub struct PyCubeEngine {
    /// Active `CubeCL` runtime backend (Vulkan/wgpu, CPU, CUDA, HIP, or Metal).
    runtime: Arc<dyn ComputeRuntime>,
    /// Central `ATen` operator registry shared with compiled plans.
    registry: Arc<OpRegistry>,
    /// Device-resident graph executor.
    executor: Arc<dyn GraphExecutor>,
}

#[pymethods]
impl PyCubeEngine {
    /// Initializes a new `CubeCL` engine on the requested backend (defaults to `"auto"`).
    ///
    /// Valid backend strings: `"auto"`, `"vulkan"`, `"wgpu"`, `"cpu"`, `"cuda"`,
    /// `"cuda:<idx>"`, `"hip"`, `"hip:<idx>"`, `"metal"`.
    #[new]
    #[pyo3(signature = (backend = "auto"))]
    fn new(backend: &str) -> PyResult<Self> {
        let kind = BackendKind::parse(backend).map_err(to_py_err)?;
        let runtime = Arc::new(CubeClientRuntime::new(kind).map_err(to_py_err)?);
        let registry = Arc::new(OpRegistry::with_default_ops());
        let executor = Arc::new(DefaultGraphExecutor::new(Arc::clone(&registry)));
        Ok(Self {
            runtime,
            registry,
            executor,
        })
    }

    /// Returns the human-readable name of the active `CubeCL` runtime and hardware adapter.
    fn backend_name(&self) -> &str {
        self.runtime.backend_name()
    }

    /// Uploads a contiguous host tensor payload once to the `CubeCL` compute device and
    /// returns a reusable [`PyDeviceTensor`] handle.
    fn upload_tensor<'py>(
        &self,
        py: Python<'py>,
        bytes: &Bound<'py, PyBytes>,
        shape: Vec<usize>,
        dtype_name: &str,
    ) -> PyResult<PyDeviceTensor> {
        let dtype = DType::parse(dtype_name).map_err(to_py_err)?;
        let owned = bytes.as_bytes().to_vec();
        let upload_runtime = Arc::clone(&self.runtime);
        let tensor = py
            .allow_threads(move || {
                CubeTensor::from_host_bytes(upload_runtime.as_ref(), &owned, shape, dtype)
            })
            .map_err(to_py_err)?;
        Ok(PyDeviceTensor {
            tensor,
            runtime: Arc::clone(&self.runtime),
        })
    }

    /// Validates and compiles a lowered FX graph description into a reusable [`PyCompiledPlan`].
    ///
    /// Each entry in `nodes` is `(op_name, input_slot_indices, output_slot_index, (ints, floats, flag, dtype))`.
    fn compile_plan(
        &self,
        num_inputs: usize,
        num_slots: usize,
        nodes: Vec<PyGraphNode>,
        outputs: Vec<usize>,
    ) -> PyResult<PyCompiledPlan> {
        let graph_nodes = nodes
            .into_iter()
            .map(
                |(op_name, inputs, output, (ints, floats, flag, dtype_str))| {
                    let dtype = match dtype_str {
                        Some(name) => Some(DType::parse(&name).map_err(to_py_err)?),
                        None => None,
                    };
                    Ok(GraphNode {
                        op_name,
                        inputs,
                        output,
                        attrs: OpAttrs {
                            ints,
                            floats,
                            flag,
                            dtype,
                        },
                    })
                },
            )
            .collect::<PyResult<Vec<_>>>()?;

        let plan = GraphPlan::new(num_inputs, num_slots, graph_nodes, outputs, &self.registry)
            .map_err(to_py_err)?;

        Ok(PyCompiledPlan {
            runtime: Arc::clone(&self.runtime),
            executor: Arc::clone(&self.executor),
            plan: Arc::new(plan),
        })
    }
}

/// Python-visible handle to a validated, executable [`GraphPlan`] bound to a `CubeCL` runtime.
#[pyclass(name = "CompiledPlan")]
pub struct PyCompiledPlan {
    /// Shared `CubeCL` compute runtime.
    runtime: Arc<dyn ComputeRuntime>,
    /// Shared graph executor.
    executor: Arc<dyn GraphExecutor>,
    /// Validated immutable graph plan.
    plan: Arc<GraphPlan>,
}

/// Prepared input crossing the Python -> Rust boundary: either an already device-resident
/// [`CubeTensor`] handle or an owned host byte payload awaiting upload.
enum PreparedInput {
    /// Already resident on the compute device (zero `PCIe` upload).
    Device(CubeTensor),
    /// Host bytes `(raw_bytes, shape, dtype)` to upload once on the worker thread.
    Host(Vec<u8>, Vec<usize>, DType),
}

impl PyCompiledPlan {
    /// Shared GIL-free execution pipeline used by both [`PyCompiledPlan::run`] and
    /// [`PyCompiledPlan::run_cached`].
    fn execute_prepared<'py>(
        &self,
        py: Python<'py>,
        prepared: Vec<PreparedInput>,
    ) -> PyResult<Vec<PyTensorOutput<'py>>> {
        let runtime = Arc::clone(&self.runtime);
        let executor = Arc::clone(&self.executor);
        let plan = Arc::clone(&self.plan);

        let raw_outputs = py
            .allow_threads(move || {
                let device_inputs = prepared
                    .into_iter()
                    .map(|item| match item {
                        PreparedInput::Device(t) => Ok(t),
                        PreparedInput::Host(bytes, shape, dtype) => {
                            CubeTensor::from_host_bytes(runtime.as_ref(), &bytes, shape, dtype)
                        }
                    })
                    .collect::<crate::error::Result<Vec<_>>>()?;

                let device_outputs = executor.execute(runtime.as_ref(), &plan, device_inputs)?;

                let handles = device_outputs
                    .iter()
                    .map(|tensor| tensor.handle().clone())
                    .collect();
                let host_chunks = runtime.download_bytes_batch(handles)?;
                Ok::<_, CubeTorchError>(
                    device_outputs
                        .into_iter()
                        .zip(host_chunks)
                        .map(|(tensor, dev_bytes)| {
                            let shape = tensor.shape().to_vec();
                            let dtype = tensor.dtype().canonical_name();
                            let bytes = tensor.host_bytes_from_device(dev_bytes);
                            (bytes, shape, dtype)
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .map_err(to_py_err)?;

        Ok(raw_outputs
            .into_iter()
            .map(|(bytes, shape, dtype)| (PyBytes::new(py, &bytes), shape, dtype))
            .collect())
    }
}

#[pymethods]
impl PyCompiledPlan {
    /// Executes the compiled plan on a list of `(bytes, shape, dtype)` host tensor payloads.
    ///
    /// Inputs are uploaded once to the compute device, all intermediate operators stay
    /// resident on the device, and only the graph outputs are downloaded back to Python.
    fn run<'py>(
        &self,
        py: Python<'py>,
        inputs: Vec<PyTensorInput<'py>>,
    ) -> PyResult<Vec<PyTensorOutput<'py>>> {
        let prepared = inputs
            .into_iter()
            .map(|(bytes, shape, dtype_name)| {
                let dtype = DType::parse(&dtype_name).map_err(to_py_err)?;
                Ok(PreparedInput::Host(bytes.as_bytes().to_vec(), shape, dtype))
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.execute_prepared(py, prepared)
    }

    /// Executes the compiled plan with a mix of already-uploaded [`PyDeviceTensor`]s (zero
    /// `PCIe` upload) and fresh `(bytes, shape, dtype)` host payloads for dynamic inputs.
    fn run_cached<'py>(
        &self,
        py: Python<'py>,
        inputs: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Vec<PyTensorOutput<'py>>> {
        let prepared = inputs
            .into_iter()
            .map(|item| {
                if let Ok(dev) = item.extract::<PyRef<'py, PyDeviceTensor>>() {
                    if !Arc::ptr_eq(&dev.runtime, &self.runtime) {
                        return Err(PyValueError::new_err(
                            "DeviceTensor belongs to a different CubeEngine runtime",
                        ));
                    }
                    return Ok(PreparedInput::Device(dev.tensor.clone()));
                }
                let (bytes, shape, dtype_name): PyTensorInput<'py> = item.extract()?;
                let dtype = DType::parse(&dtype_name).map_err(to_py_err)?;
                Ok(PreparedInput::Host(bytes.as_bytes().to_vec(), shape, dtype))
            })
            .collect::<PyResult<Vec<_>>>()?;
        self.execute_prepared(py, prepared)
    }
}

/// Returns the sorted list of canonical `ATen` operator names supported by this build.
#[pyfunction]
fn supported_ops() -> Vec<&'static str> {
    OpRegistry::with_default_ops().supported_ops()
}

/// Returns the list of `CubeCL` backend names compiled into this extension module.
#[pyfunction]
fn compiled_backends() -> Vec<&'static str> {
    BackendKind::compiled_backends()
}

/// Registers the `_cubecl_torch` native Python extension module.
#[pymodule]
fn _cubecl_torch(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCubeEngine>()?;
    module.add_class::<PyCompiledPlan>()?;
    module.add_class::<PyDeviceTensor>()?;
    module.add_function(wrap_pyfunction!(supported_ops, module)?)?;
    module.add_function(wrap_pyfunction!(compiled_backends, module)?)?;
    Ok(())
}
