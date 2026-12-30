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
   Raw dispatch counters record the original overload in `Global` and
   each enclosing module scope. Read `Global` for the total.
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

A rule returns all its increments together. The same result goes to every
enclosing scope. Never pass a second breakdown through mutable fields between
`count()` and `record()`. Keep single-unit counters such as FLOPs scalar.

| Counter or model | Additive metrics | Data that must stay separate |
| --- | --- | --- |
| Logical memory and Simple | Weight, bias and state bytes, plus Simple arithmetic | State sizes pending until the neuron returns |
| Neuron state | Bytes, operations and logical steps | Peak potential buffer per scope |
| Lemaire | Arithmetic, addressing and bytes | Each access's SRAM capacity determines its price |
| SpikeSim | PE cycles, tile activity, rows and calls | Stage geometry and row counts for each input tile |
| NeuroMC | Fragment counts, primitives, memory bits and energy | Ordered mappings, gradient identity and optimizer groups |

Derive projections and report totals from these counts. For example, a state
reset can also involve an addition. Its tag does not add another operation
to the projected AC count. A layer can contain several SpikeSim stages, so
stage totals and enclosing module totals answer different questions.

### Scope and lifetime

- Hooks supply module names, time steps and state sizes. A scope includes
  local forward hooks. Recursive calls track depth so a parent receives each
  event once. Each backward graph task has its own scopes. A nested or failed
  backward must leave subsequent operations in the right scope.
- `ModuleCounterMode` and `FunctionCounterMode` support explicit user rules
  for module and function calls. A backward hook belongs to the context that
  observed its forward, even if the graph outlives that context. Explicit
  module callbacks on a logical memory counter run separately from the
  built-in byte accounting.
- Ignoring a module excludes its active subtree. During training,
  [OTTT and DPET](online-learning.md) bypass the projection module. Ignoring
  its type still excludes the matrix or convolution, a separate bias add and
  convolution gradients. Neuron arithmetic remains visible. Keep the training
  mode fixed between forward and backward.

### Linear projections

A matrix product alone does not identify a weight. Use the declared linear
operands when PyTorch lowers a projection to a product. The split bias add
must consume the declared bias and the product or a view of it in the same call.

For a fused `addmm` or `linear`, AC sees no separate addition. For `bmm`
followed by `add`, AC counts the addition and GPU memory includes the
intermediate. Simple counts one read per output element when a bias is used.
With `beta=0`, a fused product discards its bias. Lemaire then excludes the
bias from additions, reads and SRAM capacity. Otherwise the bias shares the
weight's local SRAM. Lemaire requires `alpha=1` and `beta` of zero or one.
Other scales raise in strict mode. Otherwise Lemaire warns and skips the
scaled operation.

### Neuron updates

The first eligible dispatch inside a neuron call establishes one logical
update in the scopes active on entry. Hooks supply the final output or
state sizes. Match nested calls in stack order. Direct functional transitions
outside a module lack this metadata.

`NeuronStateCounter` follows live state tensors through primitive operations.
It recognizes scalar voltage initialization by `full_like`. Custom neurons
that also allocate scratch tensors this way can supply `extra_state_rules`.
For a registered opaque operator, the counter uses the declared state
operands and time dimension. Its internal arithmetic remains unknown.
A non-`None` result from `extra_state_rules` overrides either default.

## Simple runtime coverage

`SimpleEnergyProfiler.counter` records MACs, ACs, SynOps and four byte
counts by ATen operator and enclosing scope. The profiler checks coverage,
sums the byte counts into `memory_access_bytes` and prices the global totals.
The standalone counters share the same formulas.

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
- Each local tensor state incurs one read and write per step at its runtime
  dtype. Snapshots include completed updates once. Reset discards pending
  updates, including those waiting for lazy state sizes.
- Check compute and memory separately. A registered neuron can expose state
  sizes while hiding compute. A product inside attention can expose compute
  while hiding parameter roles. Keep the known cost and report the gap.
- Unmodeled arithmetic or parameter reads, BatchNorm buffers, explicit copies,
  precision conversions, transposed convolution reads and unsupported scaling
  produce diagnostics. Layout, allocation, padding, signal movement, inactive
  dropout and identity casts are excluded.
- By default, group gaps by scope, operator and reason with a call count.
  With `strict=True`, `get_report()` rejects gaps, empty contexts and
  interrupted execution. An executed identity can cost zero.

## Lemaire and SpikeSim

Both estimate forward inference only.

- Lemaire uses 32-bit words, the paper's fanout at borders, grouped
  addressing, per-layer FIFO sizes and per-step potential capacity. A supported
  IF/LIF call contributes its paper cost once. An unclassified matrix product,
  an unsupported projection or an unknown leaf raises in strict mode and
  warns otherwise. Built-in identity, flatten, unflatten and evaluation
  dropout are exempt. Strict mode rejects training online pairs before they
  run. Non-strict mode omits their projection. Unused branches cost nothing.
  A multi-step projection supplies its time dimension even when it owns
  submodules. Checkpoint replay does not add a second forward cost.
- SpikeSim counts each eligible module or functional Conv2d stage in evaluation
  mode with gradients disabled. Dense mode prices full PE cycles. Event mode
  uses activity-dependent tile counts. Grouped, transposed and non-2D stages
  fall outside the model. Strict mode rejects training.
  Functional stages in one scope use kernel shape, stride, padding, dilation
  and spatial input size. Repeated calls with the same geometry accumulate.
  A shape change in a named Conv2d stage still triggers a diagnostic.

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
  The first eligible dispatch opens one `soma.forward` trace event per neuron
  call. The output hook supplies the final layout. A recognized opaque neuron
  forward belongs to this event. Soma gradients keep `source="module"` and
  optimizer stages use parameter groups.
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
| NeuroMC | Source-aligned | 32 nm, author code. BN and optimizer costs lack external validation |

## Coverage limits

Compilation, fusion, mixed precision and weight transformations can hide
operations from the dispatcher. Raw dispatch checks each counter's rule table.
With `strict=False`, inspect `mode.get_unsupported(counter)`. Each estimator
checks its own scope. NeuroMC rejects unsupported runtime operations and
returns no partial result.
