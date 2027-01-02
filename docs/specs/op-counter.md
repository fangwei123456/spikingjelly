---
id: op-counter
type: submodule-design
status: draft
title: Operation counting and energy estimation
parent: activation-based
depends-on: [neuron]
---

## What gets counted

`op_counter` observes a real execution. A forward pass can update neuron state
and training buffers. Reset the network before profiling an independent sequence.

- For roofline analysis, divide `FlopCounter` FLOPs by `MemoryAccessCounter`
  bytes. This gives arithmetic intensity. The caller supplies peak compute and
  bandwidth. The byte count assumes ideal tensor accesses.
- For energy estimates, each model applies its own formulas to the observed
  work. Simple counts logical parameter and state accesses. Lemaire prices
  accesses by local SRAM capacity. Neither measures DRAM traffic.

## From dispatch to report

**Count each operation once, after it succeeds.** A call to `nn.Linear` runs
`F.linear`. Both lead to the same ATen work. Reusing a weight in a second call
incurs a second set of reads.

1. `_aten.py` decodes the dispatched overload and operands, including native
   Linear and Conv1d/2d/3d, decomposed products and grouped convolutions.
   It also lists the state operands of registered neuron operators.
2. `base.py` invokes the rules and keeps their probes out of enclosing counts.
   Module hooks track calls on the thread that entered the dispatch context.
   Raw counters record the original overload in `Global` and each enclosing
   module scope. Read `Global` for the total.
3. Each counter applies its own formula. Reports aggregate those records.
   A rule can match and return zero. Standalone counters accumulate until
   reset. Entering an energy profiler starts a fresh report.

With `metric_names = ()`, `BaseCounter` and `ModuleCounter` accept integer and
floating-point increments. With one or more names, rules return dictionaries.
`record()` validates the entire increment before adding it. Omitted keys add
zero. `get_counts()[scope][op]` is a snapshot. `get_total(scope)` sums each
metric over that scope's operations. The default scope is `Global`. Empty
scopes return zeros without creating records.

### Additive metrics and model-specific data

Return all increments for an operation together from `count()`. Pass that
result to `record()` for each enclosing scope. A FLOP count is a scalar.
A neuron update returns a dictionary because bytes and arithmetic operations
have different units.

| Counter or model | Additive metrics | Data that must stay separate |
| --- | --- | --- |
| Logical memory and Simple | Weight, bias and state bytes, plus Simple arithmetic | State sizes pending until the neuron returns |
| Neuron state | Bytes, operations and logical steps | Peak potential buffer per scope |
| Lemaire | Arithmetic, addressing and bytes | Per-layer SRAM capacity for pricing accesses |
| SpikeSim | PE cycles, tile activity, rows and calls | Stage geometry and row counts for each input tile |
| NeuroMC | Fragment counts, primitives, memory bits and energy | Ordered mappings, gradient identity and optimizer groups |

`NeuronStateCounter` derives `state_acc_like` and `state_mac_like` from its
own records. A reset tag describes an existing update. Neither the tag nor
the projected counts contribute to network ACs or MACs. SpikeSim groups
convolutions by geometry, so one module can contribute to several stages.

### Scope and lifetime

- Hooks supply module names, time steps and state sizes. A scope includes
  local forward hooks. Recursive calls count each event once per module.
- Walk back from the outputs and registered memories to find the autograd
  nodes created by a call. Stop at earlier nodes and keep the innermost
  assignment. A shared input can receive gradients long after a branch
  finishes, so its gradient arrival cannot close the branch's scope.
- Backward operations and user hooks on a node inherit its forward scope.
  Once the hooks finish, match gradient contributions by graph task and
  edge. Each merge belongs to the scopes shared by that edge's contributors.
  Include the parent's contribution when it reuses a child's input, as in
  `gate(h) * h`. Two edges can carry the same tensor, so preserve their order.
  Exiting the context removes the hooks and scope records.
- `ModuleCounterMode` and `FunctionCounterMode` support explicit user rules
  for module and function calls. A backward hook belongs to the context that
  observed its forward, even if the graph outlives that context. Explicit
  module callbacks on a logical memory counter run separately from the
  built-in byte accounting.
- Ignoring a module excludes its active subtree. During training,
  [OTTT and DPET](online-learning.md) bypass the projection module. Ignoring
  its type still excludes the matrix or convolution, a separate bias add and
  convolution gradients. The neuron still updates its state. Keep the
  training mode fixed between forward and backward.

### Linear projections

A matrix product alone does not identify a weight. Use the declared linear
operands when PyTorch lowers a projection to a product. The split bias add
must consume the declared bias and the product or a view of it in the same call.
When `vmap` copies that bias with `aten.mul.Scalar(bias, 1)`, follow the copy
to the add. Charge the bias read once, at the add.

For a fused `addmm` or `linear`, AC sees no separate addition. For `bmm`
followed by `add`, AC counts the addition and GPU memory includes the
intermediate. Simple counts one read per output element when a bias is used.
With `beta=0`, a fused product discards its bias. Lemaire then excludes the
bias from additions, reads and SRAM capacity. Otherwise the bias shares the
weight's local SRAM. Lemaire requires `alpha=1` and `beta` of zero or one.
Other scales raise in strict mode. Otherwise Lemaire warns and skips the
scaled operation.

For native `linear_backward`, `_aten.py` flattens the sample dimensions
and yields the operands and result of each requested product (`dY @ W`
or `dY.T @ X`). Each counter applies its usual matrix rule. Only FLOPs
and ACs include the bias reduction when requested. Follow the gradient
mask even if the backend returns extra tensors. The memory counter reads
`dY` once for the whole operation. Simple only observes the forward pass.

### Neuron updates

The first eligible dispatch inside a neuron call (`node(x)` or
`node.functional_forward(...)`) establishes one logical update in the scopes
active on entry. Hooks and functional-forward observers supply the final output
or state sizes. Match nested calls in stack order.

`NeuronStateCounter` tracks forward tensor state during `node(x)` calls and
ignores backward operations; it does not track explicit-state
`node.functional_forward(...)` calls.
Several primitive operations can access the same voltage within a step.
The counter recognizes `full_like` as voltage initialization. Custom neurons
that also allocate scratch tensors this way can supply `extra_state_rules`.
For a registered operator, the state counter uses the declared state
operands and time dimension. It does not infer intermediate state traffic.
A non-`None` result from `extra_state_rules` overrides either default.

### Network operations and neuron state

The [NeuroBench synaptic operations metric][neurobench] excludes neuron
updates. SpikingJelly follows this convention for network counts. Its
`ACCounter` also counts residual additions, pooling and BatchNorm. These
extensions and the Simple Energy equation are specific to SpikingJelly.

- For two binary matrices, count pairs of ones along the contracted axis.
  At each index multiply the active row count by the active column count,
  then sum over indices and batches. Low-precision products can overflow
  or round even when the event count is exact.
- For binary residual addition or subtraction, count each one in both
  broadcast operands. For an in-place write, read the inputs first and call
  `count()` only after the operation succeeds. An override that delegates to
  `super().count()` gets the original input count. Other additions and
  subtractions cost one AC per output element. Residual ACs add no SynOps.
- Charge, leak, firing, reset and trace updates add no network MACs, ACs
  or SynOps, whether PyTorch dispatches individual operations or a single
  registered operator. Parameter reads such as a PLIF neuron's learned time
  constant still require memory accounting.
- A neuron's scope includes its local forward hooks. Network counters and
  Simple treat standalone elementwise arithmetic there as part of the update.
  Put a residual addition after the neuron returns to count it as network work.
- Linear and convolution calls inside a neuron or its hooks still count as
  projections. A bare matrix product can update state. Use the declared
  linear call to identify the projection and its split bias. When counting
  backward, match matrix products to the forward product's autograd node
  in the same profiling context. Simple counts forward only.
- OTTT and DPET training can bypass the projection module. Ignoring it
  preserves the state event.
- A standalone IF or LIF with `N` FP32 voltages over `T` steps contributes
  `4NT` bytes read and `4NT` bytes written to Simple. Placing it after a
  linear layer leaves the layer's MACs, ACs and parameter reads unchanged.

### FLOPs and ideal tensor traffic

`FlopCounter` counts arithmetic inside neurons. For a registered forward,
use the [IF](../../ops/if_/reference.py), [LIF](../../ops/lif/reference.py)
and [reset](../../ops/reset.py) equations. Charge takes 1 or 4 operations,
thresholding takes 2, and hard or soft reset takes 4 or 2. These are
reference FLOPs per element, independent of network MACs and ACs.
`MemoryAccessCounter` counts tensor inputs and outputs at each dispatch
boundary. Fusion can hide intermediates. Match lazy operators by name
without importing kernels. An explicit overload rule takes precedence.

These roofline conventions do not set energy prices. Let `N` be the number
of elements and `R` the number of rows along the reduction dimensions.

- For a single scaled dot-product attention event, count the two matrix
  products in [Vaswani et al., Eq. 1](https://arxiv.org/pdf/1706.03762#page=4).
  Charge one read each for Q, K, V and the optional mask, and one write
  for the result. A decomposed path also exposes intermediate tensors and
  operations such as scaling and softmax. Count each dispatch once.
- Stable softmax costs `5N - 2R` FLOPs for max, subtraction, exponential,
  sum and division. Its gradient costs `4N - R`.
- LayerNorm and GroupNorm use the same per-group/per-row statistics (see
  [Ba et al., Eq. 3](https://arxiv.org/pdf/1607.06450#page=2)).
  Reusing centered values costs `5N + 2R` FLOPs, plus `N` each for the
  optional scale and bias. Count the mean and reciprocal standard deviation
  when ATen returns them. Backward counts only the requested gradients.
- Average pooling in one to three dimensions charges a window of `K` elements
  for `K - 1` additions and one division. Only the additions count as ACs.
- `FlopCounter` and `MemoryAccessCounter` also cover in-place `relu_`,
  3D max pooling, `embedding`, `silu` (`5N` forward, `9N` backward), and `gelu`
  (`5N` / `11N` for exact `erf`; `8N` / `18N` for `approximate="tanh"`,
  matching ELECTRA's `8N` forward convention).

## Simple runtime coverage

`SimpleEnergyProfiler.counter` records MACs, ACs, SynOps and four byte
counts by ATen operator and enclosing scope. The profiler checks coverage,
sums the byte counts into `memory_access_bytes` and prices the global totals.
The standalone counters share the same formulas.

The defaults use [Horowitz, Fig. 1.1.9][horowitz] for arithmetic and
[STEP, Table 9][step-table] for the FP32 and memory prices. A multiply
and an add cost 3.7 + 0.9 = 4.6 pJ. STEP quotes 3.12 pJ per bit for a
16 MB cache, or 24.96 pJ per byte. SpikingJelly defines which bytes count.

`NeuromorphicMemoryAccessCounter` observes the bound model's forward pass.
`SimpleEnergyProfiler` also includes forward work done directly in its
context, such as loss construction. Both exclude autograd backward operations
and checkpoint replay during backward. Tensor allocation alone outside a model
call does not establish a forward pass. Autograd can allocate an implicit
gradient before it starts the backward graph.

- Simple prices MACs and ACs. A projection's AC count equals its SynOp
  count. Either operand can trigger SynOps if it contains only zeros and
  ones, regardless of dtype. Sigmoid and mean retain their AC approximations.
- A binary input reads weights along active connections. Compute that fanout
  once per call, including padding, stride and groups. If both operands are
  binary, only pairs of ones contribute to SynOps. A spike still reads a
  zero weight. Other inputs read all weights along the dense fanout.
- Each local tensor state of a `BaseNode`, `SimpleBaseNode` or
  `ActivationAwareIFNode` incurs one read and write per step at its runtime
  dtype. Snapshots include completed updates once. Reset discards pending
  updates.
- Check only MACs, ACs and logical parameter and state traffic. Standalone
  multiplication, division, comparisons, selection, sampling and casts
  have no unit price. They do not invalidate a report. Check parameter reads
  separately, including views that share storage with a strided parameter
  of the bound model at profile entry. Copies have separate storage.
- Keep known counts when a priced component is missing. Examples include
  unidentified matrix operands, unaccounted BatchNorm parameters and buffers,
  transposed convolution reads and opaque operations that hide accumulations.
- By default, group gaps by scope, operator and reason with a call count.
  With `strict=True`, `get_report()` rejects gaps, empty contexts and
  interrupted execution. An executed identity can cost zero.

## Lemaire and SpikeSim

Both estimate forward inference only.

- Lemaire uses 32-bit words, the paper's fanout at borders, grouped
  addressing, per-layer FIFO sizes and per-step potential capacity. Supported
  binary IF and LIF neurons (including `SimpleIFNode`, `SimpleLIFNode` and
  `node.functional_forward(...)`) add one reset AC per output spike and one
  leakage MAC per LIF element per step, following [Eq. (1)][lemaire-eqs].
  Lemaire rejects `LIAFNode`, `ILIFNode` and `spiking=False` surrogates. For a fully
  connected layer SJ counts `theta_in * N_out` synaptic additions and applies
  the same reset rule. The printed Eq. (2) in v1 has an extra `N_in` factor
  and omits the reset term. An unclassified matrix product,
  an unsupported projection or an unknown leaf raises in strict mode and
  warns otherwise. Built-in identity, flatten, unflatten and evaluation
  dropout are exempt. In strict mode, `get_report()` rejects empty or
  interrupted contexts. Strict mode rejects training online pairs before they
  run. Non-strict mode omits their projection. Unused branches cost nothing.
  Checkpoint replay does not add a second forward cost.
- The [Lemaire equations][lemaire-eqs] describe one sample or step. SJ sizes
  dense activation and potential buffers for one batch. Reads, writes and
  dense kernel addresses accumulate over all samples and steps.
- A multi-step container either calls its children once per step or processes
  all `T` steps together. Only the latter divides buffer sizes by `T`.
  Inside a custom `step_mode="m"` module, compare the projection input with
  the declared `[T, B, ...]` layout before Linear flattens its rows. Slicing
  the batch as `x[:, :1]` keeps all `T` steps. A frame
  `[B, positions, C]` can have as many rows as `[T, B, C]`. A plain tensor
  declares no time axis. Use a container for ambiguous layouts.
- With stride `S`, Eq. (1) uses `ceil(K/S)` per kernel axis for spike additions.
  Eqs. (7), (9), (14) and (16) use the full kernel for parameter and potential
  accesses and addressing. Dense projections use the FNN terms, suppressing
  `write_out_bytes` only for dense projections whose output feeds a neuron.
- SpikeSim counts each eligible module or functional Conv2d stage in evaluation
  mode with gradients disabled. The [authors' cycle cost][spikesim-code]
  includes neuron energy. For rectangular kernels and outputs, SpikingJelly
  replaces the script's squared dimensions with the corresponding areas.
  The [SpikingJelly event model](../../spikingjelly/activation_based/op_counter/spikesim/formulas.py)
  uses active patches, rows and output tile sites for binary inputs.
  Other inputs use dense counts.
  The last input tile spreads a full array's row cost over its populated
  channels. A fully active unpadded tile therefore matches dense pricing.
  Grouped, transposed and non-2D stages fall outside the model.
  Strict mode rejects training.
  Functional stages in one scope use kernel shape, stride, padding, dilation
  and spatial input size. Repeated calls with the same geometry accumulate.
  A shape change in a named Conv2d stage still triggers a diagnostic.
- With `require_if_lif_neurons`, SpikeSim checks `node(x)` and
  `node.functional_forward(...)` on the profiling thread, rejecting unsupported
  families (`LIAFNode`, `ILIFNode`) and non-spiking surrogates (`spiking=False`).
  Neither check adds energy.

## NeuroMC runtime counting

- Each executed ATen convolution or matrix product owns its compute and memory
  costs, including gradients. Module calls and functional calls share this path.
  Shape equality cannot identify a call or tell which gradient ran.
- Convolution backward uses the requested input and weight gradients. Both
  reductions and weight-gradient input reuse stay within the convolution group.
  For stride two, the [FPGA driver][mc-driver] enables [gradient interleaving][mc-stride]
  before sliding the kernel at stride one.
  In ResNet-18 layer 17, [FE][fe17] uses 28×28, [BE][be17] writes 56×56
  and [WE][we17] reduces over 56×56. SJ extrapolates this rule to larger
  strides and applies it independently to each axis.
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
  `SeqToANNContainer`, stateless `StepModeContainer`,
  `ThresholdDependentBatchNorm*` and `TemporalEffectiveBatchNorm*` supply the
  same dimensions. Unfused evaluation BN uses the training formula because the
  simulator has no separate inference formula. Both `native_batch_norm` and
  CUDA `cudnn_batch_norm` forward/backward dispatches are supported.
- The first eligible dispatch inside `node(x)` or `node.functional_forward(...)`
  opens one `soma.forward` event. Both paths use the returned spike layout.
  Binary IF, LIF and their Simple variants share the simulator's [fixed LIF
  formula][neuromc-code]. Reject non-spiking surrogates and unsupported
  neuron families on execution. This includes LIAF (analog output) and ILIF
  (integer counts) even though both inherit from LIF. Network MACs exclude
  the soma update.
- Charge `soma.backward` (`source="module"`) once per call and autograd task
  when a backward node for the spikes, final voltage or voltage trace runs.
  Requesting a gradient only up to the output skips that node. Checkpoint
  replay can supply new hooks without charging another forward. Only the
  matching reset and surrogate nodes exempt their helper ops. Hooks expire
  with the profiler.
- In the [optimizer formula][mc-opt], each `KT` channel represents two
  parameters, scale and bias. For Adam and AdamW, each scalar with a
  gradient costs four adds, eleven multiplies and one square root.
  The [transfer table][mc-traffic] charges six 32-bit reads and five writes
  per scalar in SRAM and the corresponding register transfers in both
  directions. AdamW shares the Adam estimate. SGD uses SJ's own formula.
- For each [SRAM bank][mc-sram] and register, divide the transferred bits
  by the read or write bandwidth and multiply by the corresponding
  [access cost][mc-price]. Keep fractional accesses. The default estimate
  excludes DRAM, NoC and transfers between SRAM and higher levels.
  Register fills and drains count separately from compute-side accesses.
  Follow [the simulator's bank assignments][mc-banks] for exceptions.
  It records three passes over `fp_bn_xi` with no additional energy and
  reports zero traffic for `bp_smask_l_pre` in the pinned BE trace.
- The convenience estimator excludes loss construction from forward cost and
  exempts loss-owned backward nodes from unsupported-op checks, while keeping
  matrix and BatchNorm metadata needed by backward. Explicitly suspended
  operations supply no such metadata.

## Energy-model fidelity

Every report identifies its model, scope and references in `model_info`.
For project-defined models, the external references supply unit costs.

| Model | `fidelity` | Basis |
| --- | --- | --- |
| Simple | `spikingjelly-defined` | Network operations and logical traffic at [Horowitz][horowitz] and [STEP][step] prices |
| Lemaire | `paper` | [Lemaire et al., ICONIP 2022][lemaire], 45 nm, with the FC interpretation above |
| SpikeSim dense | `reference-code` | [Moitra et al., IEEE TCAD 2023][spikesim] and [`compute_energy` at c2627bc][spikesim-code] |
| SpikeSim event | `spikingjelly-defined` | SJ tile activity and SpikeSim's 65 nm coefficients |
| NeuroMC | `source-aligned` | [Li et al., Nature Communications 2026][neuromc] and [ZigZag at 712c66f][neuromc-code] |

For NeuroMC, `technology_nm=32` describes the [simulator's memory configuration][neuromc-memory].
The paper evaluates RTL at 28 nm. SJ maps observed operators to the simulator's
costs. The archived 786 cases cover FE, BE and WE. Separate component
checks compare BN and optimizer costs against the same simulator.

[neurobench]: https://doi.org/10.1038/s41467-025-56739-4
[horowitz]: https://doi.org/10.1109/ISSCC.2014.6757323
[step]: https://doi.org/10.52202/085713-5334
[step-table]: https://proceedings.neurips.cc/paper_files/paper/2025/file/e9fece10c0f4ffdcf015ab676f370fbd-Paper-Datasets_and_Benchmarks_Track.pdf#page=9
[lemaire]: https://doi.org/10.1007/978-3-031-30105-6_48
[lemaire-eqs]: https://arxiv.org/pdf/2210.13107v1#page=3
[spikesim]: https://doi.org/10.1109/TCAD.2023.3274918
[spikesim-code]: https://github.com/Intelligent-Computing-Lab-Panda/SpikeSim/blob/c2627bc091a47bdcb630ca6207eaf44a00bd1da4/SNN_train_infer_quantization_ela/ela_spikesim.py#L38-L70
[neuromc]: https://doi.org/10.1038/s41467-026-70586-x
[neuromc-code]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L942-L956
[mc-opt]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L999-L1002
[mc-traffic]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_be.py#L990-L1112
[mc-banks]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_be.py#L845-L884
[mc-sram]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L305-L382
[mc-price]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L796-L813
[mc-driver]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/software_toolchain/src/fpga_driver/many_core/snn_eng_compute.c#L101-L111
[mc-stride]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/software_toolchain/src/fpga_driver/many_core/resource_def.h#L263-L266
[fe17]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/workload/S-ResNet18_imagenet_B16_T4_split/fe_l17.py
[be17]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/workload/S-ResNet18_imagenet_B16_T4_split/be_l17.py
[we17]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/workload/S-ResNet18_imagenet_B16_T4_split/we_l17.py
[neuromc-memory]: https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L10-L26

## Coverage limits

Compilation, fusion, mixed precision and weight transformations can hide
operations from the dispatcher. Raw dispatch checks each counter's rule table.
With `strict=False`, inspect `mode.get_unsupported(counter)`. Each estimator
checks its own scope. NeuroMC rejects unsupported runtime operations and
returns no partial result.

## Comparing estimates

Keep the pinned simulator comparisons and the 28 random configurations
as regression data. The [MNIST replay](../../benchmark/energy_model_mnist.py)
uses fixed FP32 weights, one sample per sequence and the same Conv2d + IF
inputs for all five estimators. Reset between images and preserve voltage
within each sequence. Exclude the classifier from every estimate.

Rank samples at fixed T. Report the absolute gap to Simple, the first
stage's share of total energy and the ranking after dropping that stage.
Use `NA` for undefined correlations when all images tie. Archive one row
per estimator and step count in µJ per image. The runner writes per-image
stage costs in pJ locally. Agreement between models does not establish
accuracy on hardware.
