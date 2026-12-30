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

## Counting rule

One execution event owns each cost. Use the dispatched ATen overload, its actual
operands and its result whenever they identify the work. The Python call, a
module's registration and the ATen operation it invokes must never each add a
charge. A repeated execution incurs a fresh charge even when it shares parameters
or tensor storage with another call.

1. Execute the original operation once. Observe it only after it succeeds.
   Isolate shape, sparsity and fanout probes from surrounding counters.
2. Keep the original overload as the record key. Decode equivalent projection
   forms once, including native Linear and Conv1d/2d/3d under inference mode,
   decomposed matrix products, a separate bias add and grouped convolutions.
   A function scope identifies the roles of linear operands when ATen only
   exposes a matrix product. Shape, storage identity and a surrounding Linear
   module alone cannot distinguish a weight from another activation.
3. Use executed scopes for attribution and subtree exclusion. Each event enters
   Global and its enclosing scopes once. Never sum the scope totals together.
   For [online pairs](online-learning.md) training bypasses the projection
   module. Ignoring its type still excludes the projection, including batched
   products, additions of its bias and convolution gradients. Neuron arithmetic
   remains visible. Attribution uses the current training mode, so keep it
   unchanged between a forward and its backward.
4. Apply the counter's formula to the event. An applicable rule yielding zero is
   covered. Preserve each estimator's units, assumptions and unsupported paths.
   Entry and exit own hook cleanup, including exceptions. A new profile starts
   fresh. Standalone counters accumulate until their caller resets them.

### Dependency direction

- `_aten.py` describes observable facts. It decodes arguments, defaults and
  equivalent overloads and identifies declared neuron-state operands. It has no
  hardware constants, prices or per-profile records.
- `base.py` owns dispatch, scope lifetimes and rule invocation. Close a scope
  after local forward hooks, including failed calls. Reentering a module adds
  depth, never a second copy of the same event in its parent totals.
  Each backward graph task has its own active scopes. An inner backward or
  a caught exception must not hide subsequent work or change its attribution.
- Counters interpret those facts locally. A projection is a single dispatch
  for native Linear, or a product and possibly a separate bias addition after
  decomposition. Use the actual bias operand once. A memory probe must not
  change a surrounding FLOP or energy report.
- A report aggregates the counter's records. No estimator derives a price from
  another estimator's total. For example, the GPU counter measures ideal
  tensor traffic, Simple charges logical parameter uses and Lemaire prices
  accesses against per-layer storage capacity.

A fused `addmm` or `linear` has no separately executed bias addition for AC
counting. When PyTorch emits `bmm` followed by `add`, AC counts that addition
and GPU memory includes the exposed intermediate. Simple charges the actual
bias read once in either case. Lemaire assigns bias activity to the layer's
local SRAM in both forms. A split bias add must consume the declared bias and
the preceding product or a view of it within the same linear call. Equal
mathematical outputs can have different operation counts and ideal tensor traffic.

### Ownership by counter

| Counter | Source of counts | Information supplied by the caller or hooks |
| --- | --- | --- |
| FLOP and GPU memory | Actual arithmetic and tensor accesses | Scopes and ignored subtrees |
| MAC, AC and SynOp | Matrix, convolution and other supported ATen operations | Input activity selects the formula. SynOp is diagnostic only |
| NeuronState | State-related operations or a registered neuron operator | Live registered states and explicit user state rules |
| Logical memory and Simple | Projection reads and executed neuron transitions | Linear operand roles, step count and materialized state sizes |
| Lemaire | Projection events and logical IF/LIF updates | Layer timing, output spikes and SRAM/FIFO configuration |
| SpikeSim | Each eligible Conv2d forward | Executed stage scope, inference mode and crossbar configuration |
| NeuroMC | ATen projections, BatchNorm and their gradients | Time layout, autograd identity, soma boundaries and optimizer groups |

### Exceptions

- A sequence of primitive operators does not define a neuron step. In a bound
  neuron call, an included dispatch event establishes execution. Hooks supply
  the step count and final tensor metadata. Pair nested calls in stack order,
  even when the same module reenters. Resolve the event once per call
  using the model's logical step formula. Native functional transitions outside
  module calls lack this metadata. Never infer additional state accesses from
  arbitrary temporaries.
- A registered opaque neuron operator exposes declared state operands, not an
  internal arithmetic trace. NeuronState uses these positions and the time
  dimension on any device that dispatches the registered overload. In eager execution it recognizes scalar voltage materialization
  by `full_like`. A custom scratch allocation can require `extra_state_rules`.
- NeuroMC soma gradients require the module's complete autograd boundary.
  Optimizer estimates can describe a step that is never run. These use
  backward metadata and explicit parameter groups respectively. Neither can
  be reconstructed by summing tensor operators.
- Explicit user rules in `ModuleCounterMode` and `FunctionCounterMode` count
  the events named by the user. Built-in counters must not use these rules
  to charge work already owned by ATen. The public module-bound logical
  memory interface uses the same projection and state accounting as Simple.
  Standalone logical memory observes the bound tree during forward only.
  Simple also counts forward operations executed directly in its context.
  Both exclude operations performed by the autograd engine during backward.
  Explicit forward work such as constructing a loss remains visible to Simple.

## Simple runtime coverage

- Count weight reads from dense uses or actual spike fanout and bias reads from
  output elements. Use the observed dtype width. Resolve one logical read and
  write per local tensor state per timestep, including lazily initialized
  states. Reading a report twice never replays an event.
- Check compute and memory independently. Explicitly excluded layout,
  allocation, padding, signal movement, identity dropout and no-op casts do not
  imply missing coverage. Unmodeled arithmetic, parameter traffic, BatchNorm
  buffers, copies, conversions, transposed convolution reads and unsupported
  scaling produce diagnostics. Sigmoid and mean use their AC approximations.
  A registered neuron can expose its state sizes while hiding the MAC and AC
  breakdown. Simple reports missing compute in that case. A separate logical
  soma formula can still cover the same call in Lemaire or NeuroMC.
- Non-strict reports group omissions by scope, operator and reason. Strict
  reports reject gaps, empty contexts and interrupted executions. Identity
  execution is a valid zero. Opaque or composite functions can hide operand
  roles, as in attention. Report the ambiguity and retain known compute costs.

## Lemaire and SpikeSim

- Lemaire uses each executed projection's weight and bias footprint to price
  local SRAM. Preserve the paper's fixed 32-bit words, fanout at borders,
  grouped addressing, FIFO sizes and per-step potential capacity. Bias adds
  separated by lowering belong to the same projection. A supported neuron
  contributes its paper cost once, regardless of its internal arithmetic.
- Bare matrix products have no implied synaptic role. Unknown leaves and
  unsupported projections fail in strict mode and warn otherwise. Built-in
  identity, flatten/unflatten and evaluation dropout are exempt. Training
  online pairs remain outside the inference model. Strict mode rejects them
  before the pair runs and non-strict mode omits its projection. Unused branches
  cannot contribute energy or trigger a missing-operation error.
- SpikeSim accepts eligible module and functional Conv2d calls during evaluation
  without gradients. It prices their executed stages only. Dense PE cycles and
  activity-dependent tile counts keep separate formulas. Grouped, transposed
  and non-2D stages remain unsupported. Training mode fails strict validation.
- Reset the network before measuring an independent sequence. Profiling never
  rolls back state changes made by the real forward.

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
| NeuroMC | Source-aligned | 32 nm, author code; BN and optimizer costs lack external validation |

## Known limitations

- Lemaire and SpikeSim estimate forward inference only, and SpikeSim covers `Conv2d`.
- Only operations visible to the active dispatcher can be audited. Compilation,
  fusion, mixed precision and transformed weights may change coverage.
  Neither a clean report nor logical bytes establish measured DRAM traffic.
- Raw dispatch strictness applies per rule table. Energy strictness applies to
  the coverage promised by each model. An unsupported Simple component can
  invalidate a report even if another component on the same event was priced.
  For individual counters, inspect `mode.get_unsupported(counter)` when
  `strict=False`. Raw rule tables can have complementary coverage.
- NeuroMC fails on unsupported runtime operations and returns no partial result.
