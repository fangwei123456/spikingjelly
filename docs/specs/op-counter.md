---
id: op-counter
type: submodule-design
status: draft
title: Operation counting and energy estimation
parent: activation-based
depends-on: [neuron]
---

## Responsibility

`op_counter` measures one real execution along two axes, and never changes the model.

- **GPU performance analysis and optimization.** `FlopCounter` and
  `MemoryAccessCounter` quantify compute and data movement. Their ratio, arithmetic
  intensity in FLOPs per byte, places a workload on a roofline chart, and the caller
  supplies hardware peak FLOPs and bandwidth. The counts use an idealized model.
- **SNN inference operation counts and energy estimation.** `ACCounter`, `MACCounter`,
  `SynOpCounter`, `NeuronStateCounter` and `NeuromorphicMemoryAccessCounter` count the
  operations of spiking inference, and the energy estimators turn those counts into
  cost estimates. Estimators are separate cost models and are not interchangeable.

## Boundary

- Attaches through Torch dispatch and function modes plus module hooks.
- Each cost has one owner. For a dispatch-based counter the executed operator
  owns the cost. Function and module context can identify operand roles,
  scopes, ignored subtrees and time dimensions. Reusing a parameter in a second
  call incurs a second access. Counter probes must stay out of the trace.
- Share event classification and ignore rules across dispatch counters. Keep
  formulas and coverage decisions local to each estimator. Lemaire uses layer
  boundaries for SRAM capacity and addressing. Standalone module counters
  retain their module-event interface.
- In evaluation, [OTTT and DPET pairs](online-learning.md) execute the original
  projection once. Lemaire and SpikeSim treat the remaining dynamics as one LIF.
  Reset the model before profiling an independent sequence. The inference models
  do not estimate the cost of training traces. Training pairs bypass the
  projection hook. Lemaire rejects them before the forward in strict mode
  and reports the missing projection energy otherwise. SpikeSim rejects
  a training-mode model in strict mode and warns in non-strict mode.
- The standalone logical memory counter charges an online pair for projection reads during
  training and the projection itself during evaluation. The neuron state counter
  tracks each layer's initial voltage even when other state tensors are live.
- Dispatch ignore rules also apply to a training pair's functional matrix or
  convolution operation, including batched matmul and convolution backward,
  when the projection type is ignored. Neuron operations
  remain counted. Scalar voltage detection follows BaseNode's `full_like`
  initialization and does not classify `zeros_like` scratch tensors as state.
- Module ignore attribution uses the executed module hooks and the current
  training mode. It does not track mode changes between forward and backward or
  infer module ownership for direct native functional transitions. Initial-state
  detection is heuristic, so custom `full_like` scratch allocations can be
  mistaken for state. Custom neurons can override counts with `extra_state_rules`.
- `strict` decides whether unsupported operations fail. Otherwise `get_unsupported`
  reports them.

## Simple runtime coverage

- Simple counts MAC, AC and logical memory from dispatch events. SynOp is a
  subset of AC and contributes no extra energy. A convolution identifies its
  own weight and optional bias. During `F.linear`, function mode labels matrix
  operands and any separate bias add. Only the executed operations charge bytes,
  including projections inside subclasses, user hooks and online pairs.
- The first included dispatch event in each BaseNode call identifies a logical
  state update. Hooks supply scopes, step count and the sizes of the final local
  tensor states, including states initialized during the call. Reading a report
  or leaving the context resolves completed events into one read and one write
  per state per step. Repeated reads never replay an event.
- Audit compute and logical memory separately. Explicitly excluded layout,
  allocation, padding and signal movement, zero work and zero unit costs do not
  imply missing coverage. Unsupported arithmetic, unsupported scaling, copies
  and precision conversions, unmodeled parameter reads, BatchNorm buffers and
  transposed convolutions produce diagnostics. Sigmoid and mean keep their
  existing AC approximations.
- With `strict=False`, return partial totals and group omissions by scope,
  operator and reason with a call count. With `strict=True`, `get_report()`
  rejects any gap, empty context or interrupted execution. Re-entry starts a
  fresh profile. Identity-only execution is valid and costs zero.
- Matrix products without established roles keep their compute counts and
  report missing memory attribution. This includes decomposed projections
  hidden inside functions such as `multi_head_attention_forward`. Direct native
  neuron transitions lack module state metadata. The audit covers visible
  operations only and does not track arbitrary parameter transformations.

## NeuroMC runtime counting

- Each executed ATen convolution or matrix product owns its compute and memory
  costs, including gradients. Module calls and functional calls share this path.
  Shape equality cannot identify a call or tell which gradient ran.
- Convolution backward uses the requested input and weight gradients. Both
  reductions and weight-gradient input reuse stay within the convolution group.
  Matrix gradients use the corresponding forward operands and input precision.
- Matrix and BatchNorm gradients match the exact forward autograd node.
  Sequence numbers are thread-local, and the backward thread can differ from
  the forward thread. An unrelated graph must never supply a matching forward.
- Matrix products belong to one backward attempt. An interrupted or ambiguous
  attempt invalidates the profile even if a retained graph later succeeds.
  Entering the profiler again starts a fresh report.
- Reports use ATen names and `source="trace"` for these operations. The mapping
  uses the executed batch of examples or matrix rows (`B`, with `T=1`). Use the
  stage and core type to distinguish forward, input gradients and weight gradients.
- ATen also owns BatchNorm costs. Multi-step module hooks supply the time and
  batch dimensions before flattening. A backward node reuses its own recorded
  forward, so different backward orders and retained graphs preserve precision.
  Neuron hooks identify state updates and optimizer stages use parameter groups.
- The convenience estimator excludes loss construction from forward cost while
  capturing matrix and BatchNorm metadata needed by backward. Explicitly
  suspended operations supply no such metadata.

## Energy-model fidelity

Each estimator reports its provenance through `EnergyModelInfo`, and new models must
do the same.

| Model | Fidelity | Basis |
| --- | --- | --- |
| Simple | SpikingJelly-defined | 45 nm, Horowitz and STEP sources |
| Lemaire | Paper | 45 nm, arXiv 2210.13107 |
| SpikeSim dense | Reference code | 65 nm, author code |
| SpikeSim event | SpikingJelly-defined | 65 nm, separate sparse model |
| NeuroMC | Source-aligned | 32 nm, author code; BN and optimizer costs lack external validation |

## Known limitations

- Lemaire and SpikeSim estimate forward inference only, and SpikeSim covers `Conv2d`.
- Lemaire treats `Flatten`, `Unflatten`, `Identity` and eval-mode dropout as zero cost;
  in strict mode any other leaf outside the paper scope raises.
- NeuroMC fails on unsupported runtime operations and returns no partial result.
