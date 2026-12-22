//! Lowered FX graph plan representation and device-resident graph executor.
//!
//! This module exists to validate and execute topological [`GraphPlan`]s while keeping
//! all intermediate tensors resident on the compute device. It depends strictly on the
//! [`ComputeRuntime`] trait and [`OpRegistry`] (Dependency Inversion and Open/Closed).

use std::sync::Arc;

use crate::{
    error::{CubeTorchError, Result},
    ops::{OpAttrs, OpRegistry},
    runtime::ComputeRuntime,
    tensor::CubeTensor,
};

/// A single lowered `ATen` operator invocation within a [`GraphPlan`].
#[derive(Clone, Debug, PartialEq)]
pub struct GraphNode {
    /// Canonical `ATen` operator name resolved via [`OpRegistry`].
    pub op_name: String,
    /// Slot indices of input tensors consumed by this operator.
    pub inputs: Vec<usize>,
    /// Slot index where this operator's output tensor will be stored.
    pub output: usize,
    /// Static scalar, shape, dimension, flag, and dtype attributes for this operator.
    pub attrs: OpAttrs,
}

/// Validated, flat SSA-style execution plan lowered from a `PyTorch` FX graph.
///
/// Tensor values live in an indexed slot table of length `num_slots`:
/// - Slots `0..num_inputs` hold the graph inputs uploaded at the boundary.
/// - Each [`GraphNode`] reads from previously populated slots and writes a fresh slot.
/// - Slots listed in `outputs` are extracted and returned at the end of execution.
#[derive(Clone, Debug)]
pub struct GraphPlan {
    /// Number of input tensors expected at execution time.
    num_inputs: usize,
    /// Total number of value slots allocated in the execution frame.
    num_slots: usize,
    /// Topologically ordered operator nodes.
    nodes: Vec<GraphNode>,
    /// Slot indices returned as graph outputs (duplicates are allowed and cloned).
    outputs: Vec<usize>,
    /// For each slot, the index of the last node that reads it (`None` if never read or
    /// if the slot is a graph output that must remain alive until the end).
    last_use: Vec<Option<usize>>,
}

impl GraphPlan {
    /// Constructs and validates a [`GraphPlan`] against `registry`.
    ///
    /// Validation enforces:
    /// 1. `num_inputs <= num_slots`.
    /// 2. Every node's `op_name` exists in `registry`.
    /// 3. Every node's input slot is in bounds and already defined before use.
    /// 4. Every node's output slot is in bounds and written at most once (SSA invariant).
    /// 5. Every graph output slot is in bounds and defined by either an input or a node.
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::UnsupportedOp`] if any node references an unknown operator,
    /// or [`CubeTorchError::InvalidPlan`] if any slot index or SSA invariant is violated.
    pub fn new(
        num_inputs: usize,
        num_slots: usize,
        nodes: Vec<GraphNode>,
        outputs: Vec<usize>,
        registry: &OpRegistry,
    ) -> Result<Self> {
        if num_inputs > num_slots {
            return Err(CubeTorchError::InvalidPlan {
                detail: format!("num_inputs ({num_inputs}) exceeds num_slots ({num_slots})"),
            });
        }

        let mut defined = vec![false; num_slots];
        for slot in defined.iter_mut().take(num_inputs) {
            *slot = true;
        }

        let mut last_use: Vec<Option<usize>> = vec![None; num_slots];

        for (node_idx, node) in nodes.iter().enumerate() {
            if !registry.supports(&node.op_name) {
                return Err(CubeTorchError::UnsupportedOp {
                    op: node.op_name.clone(),
                });
            }

            for &in_slot in &node.inputs {
                if in_slot >= num_slots || !defined[in_slot] {
                    return Err(CubeTorchError::InvalidPlan {
                        detail: format!(
                            "node #{node_idx} ('{}') reads undefined slot {in_slot}",
                            node.op_name
                        ),
                    });
                }
                last_use[in_slot] = Some(node_idx);
            }

            if node.output >= num_slots {
                return Err(CubeTorchError::InvalidPlan {
                    detail: format!(
                        "node #{node_idx} ('{}') writes out-of-bounds slot {} (num_slots={num_slots})",
                        node.op_name, node.output
                    ),
                });
            }
            if defined[node.output] {
                return Err(CubeTorchError::InvalidPlan {
                    detail: format!(
                        "node #{node_idx} ('{}') overwrites already-defined slot {}",
                        node.op_name, node.output
                    ),
                });
            }
            defined[node.output] = true;
        }

        // Graph outputs must stay alive until the end of execution, so clear their early-free markers.
        for &out_slot in &outputs {
            if out_slot >= num_slots || !defined[out_slot] {
                return Err(CubeTorchError::InvalidPlan {
                    detail: format!("graph output references undefined slot {out_slot}"),
                });
            }
            last_use[out_slot] = None;
        }

        Ok(Self {
            num_inputs,
            num_slots,
            nodes,
            outputs,
            last_use,
        })
    }

    /// Returns the number of input tensors required by this plan.
    pub fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Returns the topological list of [`GraphNode`]s in this plan.
    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    /// Returns the slot indices produced as graph outputs.
    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }
}

/// Focused interface for executing a lowered [`GraphPlan`] over device-resident tensors.
///
/// Separated from [`crate::tensor::TensorStorage`] and [`crate::ops::OpKernel`] per the
/// Interface Segregation Principle.
pub trait GraphExecutor: Send + Sync {
    /// Executes `plan` on `runtime` using device-resident `inputs` and returns device-resident
    /// output tensors corresponding to [`GraphPlan::outputs`].
    ///
    /// # Errors
    ///
    /// Returns [`CubeTorchError::InvalidPlan`] if `inputs.len() != plan.num_inputs()`, or
    /// propagates operator validation and `CubeCL` runtime errors.
    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        plan: &GraphPlan,
        inputs: Vec<CubeTensor>,
    ) -> Result<Vec<CubeTensor>>;
}

/// Default [`GraphExecutor`] that dispatches each [`GraphNode`] via an [`OpRegistry`] while
/// keeping all intermediate tensors resident on the compute device and eagerly releasing
/// dead intermediate handles.
#[derive(Clone)]
pub struct DefaultGraphExecutor {
    /// Central `ATen` operator registry used for open/closed kernel dispatch.
    registry: Arc<OpRegistry>,
}

impl DefaultGraphExecutor {
    /// Creates a new [`DefaultGraphExecutor`] backed by `registry`.
    pub fn new(registry: Arc<OpRegistry>) -> Self {
        Self { registry }
    }
}

impl GraphExecutor for DefaultGraphExecutor {
    fn execute(
        &self,
        runtime: &dyn ComputeRuntime,
        plan: &GraphPlan,
        inputs: Vec<CubeTensor>,
    ) -> Result<Vec<CubeTensor>> {
        if inputs.len() != plan.num_inputs {
            return Err(CubeTorchError::InvalidPlan {
                detail: format!(
                    "plan expected {} inputs, got {}",
                    plan.num_inputs,
                    inputs.len()
                ),
            });
        }

        let mut slots: Vec<Option<CubeTensor>> = vec![None; plan.num_slots];
        for (idx, tensor) in inputs.into_iter().enumerate() {
            slots[idx] = Some(tensor);
        }

        let profile = std::env::var_os("CUBECL_TORCH_PROFILE").is_some();
        let mut op_times: std::collections::HashMap<String, (usize, std::time::Duration)> =
            std::collections::HashMap::new();

        for (node_idx, node) in plan.nodes.iter().enumerate() {
            let kernel = self.registry.get(&node.op_name)?;
            let input_refs: Vec<&CubeTensor> = node
                .inputs
                .iter()
                .map(|&slot| {
                    slots[slot]
                        .as_ref()
                        .ok_or_else(|| CubeTorchError::InvalidPlan {
                            detail: format!(
                                "slot {slot} was unexpectedly empty at node #{node_idx}"
                            ),
                        })
                })
                .collect::<Result<Vec<_>>>()?;

            let t0 = if profile {
                let _ = runtime.sync();
                Some(std::time::Instant::now())
            } else {
                None
            };
            let output_tensor = kernel.execute(runtime, &input_refs, &node.attrs)?;
            if let Some(start) = t0 {
                let _ = runtime.sync();
                let entry = op_times
                    .entry(node.op_name.clone())
                    .or_insert((0, std::time::Duration::ZERO));
                entry.0 += 1;
                entry.1 += start.elapsed();
            }
            slots[node.output] = Some(output_tensor);

            // Release any intermediate GPU buffers whose last consumer was this node.
            for &in_slot in &node.inputs {
                if plan.last_use[in_slot] == Some(node_idx) {
                    slots[in_slot] = None;
                }
            }
        }

        if profile {
            let mut entries: Vec<_> = op_times.into_iter().collect();
            entries.sort_by_key(|entry| std::cmp::Reverse(entry.1.1));
            eprintln!("=== CUBECL_TORCH_PROFILE ({} nodes) ===", plan.nodes.len());
            for (op, (cnt, dur)) in entries.into_iter().take(15) {
                eprintln!(
                    "  {:32} x{:3}  {:7.2} ms",
                    op,
                    cnt,
                    dur.as_secs_f64() * 1000.0
                );
            }
        }

        let mut results = Vec::with_capacity(plan.outputs.len());
        for &out_slot in &plan.outputs {
            let tensor = slots[out_slot]
                .as_ref()
                .ok_or_else(|| CubeTorchError::InvalidPlan {
                    detail: format!("output slot {out_slot} was empty after execution"),
                })?;
            results.push(tensor.clone());
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{BackendKind, CubeClientRuntime};

    #[test]
    fn executes_chained_elementwise_and_matmul_on_device() {
        let runtime = CubeClientRuntime::new(BackendKind::Auto)
            .expect("at least one CubeCL backend must be available for tests");
        let registry = Arc::new(OpRegistry::with_default_ops());
        let executor = DefaultGraphExecutor::new(Arc::clone(&registry));

        // Graph: out = relu(x @ w + b)
        // slots: 0=x [2, 3], 1=w [3, 2], 2=b [2], 3=mm(0,1), 4=add(3,2), 5=relu(4)
        let plan = GraphPlan::new(
            3,
            6,
            vec![
                GraphNode {
                    op_name: "aten.mm.default".to_string(),
                    inputs: vec![0, 1],
                    output: 3,
                    attrs: OpAttrs::default(),
                },
                GraphNode {
                    op_name: "aten.add.Tensor".to_string(),
                    inputs: vec![3, 2],
                    output: 4,
                    attrs: OpAttrs::default(),
                },
                GraphNode {
                    op_name: "aten.relu.default".to_string(),
                    inputs: vec![4],
                    output: 5,
                    attrs: OpAttrs::default(),
                },
            ],
            vec![5],
            &registry,
        )
        .expect("plan should be valid");

        let x =
            CubeTensor::from_f32_slice(&runtime, &[1.0, 2.0, 3.0, -1.0, -2.0, -3.0], vec![2, 3])
                .unwrap();
        let w = CubeTensor::from_f32_slice(&runtime, &[1.0, 0.0, 0.0, 1.0, 1.0, -1.0], vec![3, 2])
            .unwrap();
        let b = CubeTensor::from_f32_slice(&runtime, &[-5.0, 2.0], vec![2]).unwrap();

        let outputs = executor
            .execute(&runtime, &plan, vec![x, w, b])
            .expect("graph execution should succeed");
        assert_eq!(outputs.len(), 1);

        let actual = outputs[0].to_f32_vec(&runtime).unwrap();
        // x @ w = [[4, -1], [-4, 1]]
        // + b   = [[-1, 1], [-9, 3]]
        // relu  = [[0, 1], [0, 3]]
        let expected = [0.0_f32, 1.0, 0.0, 3.0];
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!(
                (a - e).abs() < 1e-5,
                "mismatch: actual={actual:?}, expected={expected:?}"
            );
        }
    }

    #[test]
    fn rejects_unsupported_operator_at_plan_construction() {
        let registry = OpRegistry::with_default_ops();
        let err = GraphPlan::new(
            1,
            2,
            vec![GraphNode {
                op_name: "aten.does_not_exist.default".to_string(),
                inputs: vec![0],
                output: 1,
                attrs: OpAttrs::default(),
            }],
            vec![1],
            &registry,
        )
        .unwrap_err();

        assert!(matches!(err, CubeTorchError::UnsupportedOp { .. }));
    }
}
