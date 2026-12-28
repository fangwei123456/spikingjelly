---
id: activation-based
type: module-design
status: draft
title: Activation-based SNN stack
parent: architecture
depends-on: [ops]
---

## Responsibility

`activation_based` is the discrete-time SNN stack: spikes are tensors at each time
step, and networks train through surrogate gradients. It owns the state model,
neurons, layers, and every capability built on them.

## Boundary

- The core is `base`, `surrogate`, `functional`, `neuron` and `layer`. Capabilities
  depend on the core. The core does not depend on capabilities, with one exception:
  `functional/neuron.py` lazily imports `lava_exchange`.
- Only `examples/` may import `datasets`.
- `examples/` holds runnable demonstrations and recipes.
  The `rl` extra supplies Gymnasium. Both termination and truncation end an
  episode, but only termination disables value bootstrapping. The subprocess
  environment returns the reset observation and keeps the final observation
  in `info["terminal_observation"]`. Only truncation without termination may
  set `info["TimeLimit.truncated"]` to true. The worker group checks batch length
  before dispatching any action. DSQN stores tuples of shared frames in replay
  and assembles width-first arrays when the agent or trainer consumes them.
  ILC-SAN and Noisy-SAN publish weights and observation statistics in a single
  atomic checkpoint. The final checkpoint precedes any final best update.
  Evaluation also accepts the previous weight and statistics file pair.

## Dependency edges

| Module | Depends on |
| --- | --- |
| `neuron` | `base`, `functional`, `surrogate`, `ops` |
| `layer` | `base`, `functional`, `neuron` |
| `model` | `functional`, `layer`, `neuron`, `surrogate`, `memopt`; `distributed` is debt, see `architecture` |
| `ann2snn` | `base`, `functional`, `layer`, `neuron`, `quantize`, `surrogate` |
| `learning` | `base`, `functional`, `monitor` |
| `memopt` | `base` |
| `precision` | `functional`, `layer`, `neuron`, `ops` |
| `distributed` | `base`, `functional`, `neuron`, `surrogate`, `precision`, `_cuda_graph` |
| `op_counter` | `neuron` |
| exchange modules | `base`, `functional`, `layer`, `neuron`, `quantize`, `surrogate`, `ann2snn.modules` (NIR voltage scalers) |

`memopt` and `precision` do not import `distributed`. `distributed` gets memory
optimization through model builders.

## State model

- **Step modes.** `'s'` processes one step, `[N, *]`; `'m'` processes a time-major
  sequence, `[T, N, *]`.
- **State ownership.** `MemoryModule` instances can nest across ordinary modules.
  Each instance registers, resets and detaches its local slots. A composite can
  have zero local slots. A monitor reference does not transfer ownership.
- **Fixed layout.** A subtree's state is a flat tuple. Visit local memories first
  in registration order, then children in registration order, depth first.
  A queue is one slot regardless of length. Keep paths, slot names, meanings,
  order and queue kinds fixed across steps, modes, training and evaluation.
  Values can be initialized lazily. When structural edits change the layout,
  rebuild affected containers and replay functions and extract fresh states.
  Length alone cannot detect a permutation.
- **Native transitions.** Every concrete memory module implements
  `functional_forward(inputs, states) -> (outputs, updated_states)` for each
  supported mode. `materialize_states` prepares local states using the actual
  inputs and passes child states through unchanged. The transition takes and returns the
  states of the full subtree without reading or writing live memories, recording trajectories
  or mutating input states. Composite authors implement child calls and state
  packing explicitly. They cannot substitute live states or call the network
  replay adapter. Determine dynamic slice boundaries at assembly, outside the
  time loop. Reject unsupported stateful children, including custom blocks
  without a matching explicit transition. Plain callbacks must be stateless
  and leave inputs untouched. Protect tensors passed to built-in in-place activations
  during native execution, as a delay can return a caller-owned queue element.
- **Managed calls.** The default single and multi-step methods read and commit
  local states only. The default `multi_step_functional_forward` slices each
  input along time and calls `single_step_functional_forward` for each step.
  Composites define how to run their children. Recurrent containers invoke
  children through ordinary calls to preserve hooks. TD MHA and SpikeZIP
  attention commit all child states together after a successful forward.
- **Memory.** `MemoryModule` registers tensors and `base.TensorQueue` histories.
  `None` supports lazy tensor initialization. Python integers and floats support
  scalar initial values and counters. Registration fixes whether a memory is a
  queue. Register `base.TensorQueue()` for a history that starts empty.
  Registration, assignment, reset values and managed state commits reject
  arbitrary containers. `reset` restores the registered reset values.
  `functional.reset_net` and `functional.detach_net` apply across a network.
- **Tensor queues.** `Delay`, `MaskedPSN` and `SlidingPSN` own flat tensor
  queues ordered from oldest to newest. `extract_memories` snapshots each queue
  as a list of tensor references. Module transitions return updated histories
  as lists. The lower-level functional steps take and return tuples and decide
  which inputs to retain. Multi-step calls of `Delay` and `SlidingPSN` resume
  from the queue and update it. `SlidingPSN` requires `k > 0` and retains at
  most the last `k` inputs. Multi-step calls of `MaskedPSN` cover all `T` steps and
  leave it unchanged. Managed queues detach tensors out of place and follow
  device and dtype conversions, including reset values.
  Loading state and replicating a module copy the queue container without
  severing gradients. Deep copies use independent leaf tensors, preserving
  `requires_grad` and repeated references.
- **Temporary memories.** With fixed registrations, `base._temporary_memories`
  binds explicit states by reference (no in-place tensor writes allowed)
  or clones current tensors without autograd history. Repeated references share
  one copy. Distinct views need not share storage. On exit, even after a
  failure, nested scopes restore the original bindings, queue identities and
  built-in traces, including `CubaLIFNode.i_seq`. Other attributes and external
  aliases are not isolated. Evaluation fusion and NIR shape inference use
  detached copies and remove their FX tensor constants. NIRTorch retraces
  the resulting graph module to keep constants off the original model.
- **Reset ownership.** `reset_net` recollects callable `reset` modules from the current
  `net.modules()` on every call, including the root and deduplicating shared modules.
  It keeps no implicit cache. `collect_reset_modules` returns a caller-owned tuple
  of strong references without resetting state; `reset_collected_modules` resets
  that snapshot without traversal. Callers must recollect after topology or reset
  eligibility changes. Both reset paths warn for non-`MemoryModule` objects and
  propagate reset exceptions unchanged, stopping before subsequent modules.
- **State shape.** `BaseNode` and its built-in subclasses, as well as other
  built-in stateful modules such as `SynapseFilter`, `ActivationAwareIFNode`,
  `STBIFNode` and the STA spike encoder, reject materialized
  states with mismatched per-step shapes instead of discarding them. Reset managed
  networks before changing batch or feature shape; explicit-state calls must supply
  matching states. Scalar initialization and dtype/device conversion still apply.
- **Managed and explicit forms.** `base.to_functional_forward` turns a managed network
  into an explicit-state call, which `memopt` relies on. It collects owners once,
  as do checkpoint wrappers. State enumeration, extraction, loading and
  explicit preparation reject multiple paths to one owner with registered
  slots. Shared parameters and repeated calls across time are valid.
  Reconvert after changing topology or registrations. The default call uses
  the ordinary PyTorch module, including hooks, overrides and tuple handling.
  Temporary bindings require exclusive use. RNG, buffers and hook side effects
  are separate from registered memories.
  `FlexSN` binds the current registered static tensors when omitted, including
  in its low-level single and multi-step methods.
  Checkpoint buffer snapshots preserve gradients and commit updates once.
  Non-leaf buffer commits rebind shared module aliases without modifying autograd
  sources; leaf buffers retain their objects and are updated in-place.
  FlexSN tracing isolates compiler probes from the caller's saved-tensor hooks,
  and its one-time CUDA implementation selection runs eagerly while `torch.compile`
  traces (Torch 2.11 and later) or outside the compiled graph (earlier versions).
- **Step modes and nesting.** Both `StepModule` and `MemoryModule` allow nesting.
  A module without an explicit mode inherits `"s"` from `StepModule` or
  `"m"` from `MultiStepModule`. Multi-step-only modules reject `"s"` and cannot
  occupy single-step slots, even inside ordinary blocks.
  The default `step_mode` setter changes only its module. Lava's
  `BlockContainer` also switches its step-aware synapse and neuron.
  `functional.set_step_mode` and single-step validation visit the current
  module, then descend unless its class declares
  `_set_step_mode_visits_children = False`. Instance attributes have no effect.
  `reset_net`, `detach_net` and `extract_memories` ignore this setting.
  Use separate instances when two paths require different modes.
  Evaluation Conv–BatchNorm fusion traces through built-in
  `StepModeContainer` children in single-step mode, where they act as ordinary
  sequences. Multi-step containers and atomic step layers remain leaves.

- **Recurrent scheduling.** Both containers own `y`. State order is `y`,
  body, then any state of the element-wise function. Recurrent containers
  and DropConnect take a single input tensor and no extra keyword arguments.
  Each stateful child must return one output. Run the element-wise function with
  `(previous, current)` before the body. The linear form preserves
  `rc(cat(current, previous))` and parameter order. Reject inconsistent
  feedback shapes before broadcasting. A managed failure can leave completed
  steps committed. Reset the tree before reuse.
- **DropConnect state.** `DropConnectLinear` owns the weight and optional
  bias mask slots, followed by the activation subtree. It runs the activation
  once per step, before sample averaging in evaluation. With `invariant=True`,
  it caches boolean masks until reset and applies them to current parameters, including for FPTT replay.
  Reinitialize old explicit invariant states. Subclasses customize mask
  sampling with `_sample_masks(batch_size)`. Non-invariant training calls
  `drop(batch_size)` each step and keeps the mask slots empty.

## Other modules

- **`learning`** holds local plasticity learners and gradient-based online training
  (FPTT, OTTT, SLTT). Plasticity transitions take activity, optional reward
  and explicit traces. They preserve any synapse states following the local
  traces because the recorded activities already include the synapse output.
  The three learners share monitor setup, reset and cleanup. Only `step`
  consumes records and optionally subtracts the update from the weight
  gradient. OTTT layers stay in `layer`.
- **`monitor`** records values through hooks, and `profiler` measures memory and CUDA
  time.
- **`rnn`, `encoding`, `quantize`** hold spiking RNNs, input encoders and quantization
  functions.

## Exchange

- **`nir_exchange`** imports and exports. A single mapped layer returns a node in
  memory. Files always store a graph. Import accepts both and returns a graph module
  with explicit state, including delay history, so `reset_net` does not affect
  state a caller already holds. Pass `None` to restart. Neuron time constants
  and `dt` use seconds. NIR delays use milliseconds and must represent a uniform
  non-negative whole number of steps. Pooling windows and elementwise scale
  factors use the example feature shape. Export validates derived timing values
  and restores neuron voltage traces across FX tracing and shape inference.
  Temporary memory bindings require exclusive use of the model during export.
  The source, NIR graph and imported module own independent weights.
  Repeated calls to one stateful layer cannot be split into independent nodes.
  Each graph has one input and one output with a single incoming edge.
  NIRTorch already delays feedback, so explicit delays can appear only outside cycles.
  For recurrent models in single-step evaluation, FX traces the body with the
  current input because both combines preserve its shape. Shape propagation
  resets temporary memories and skips leaf hooks. Export closes each loop in
  the flat NIR graph after mapping the body. Each block takes one current
  input edge and runs optional linear layers followed by a hard-reset IF or LIF.
  Require built-in deterministic binary spikes and reset values `y=None` and
  scalar `v=v_reset`.
  The imported model starts with zero feedback on the input device and dtype
  and carries history in its explicit state.
  Element-wise addition feeds the last spike back directly. A frozen, finite,
  bias-free linear projection can instead store the projected spike, since
  its weights stay fixed and zero maps to zero. For the linear container,
  two disjoint zero-padding projections reconstruct `cat(current, previous)`
  at the input to the original `rc`, preserving one reduction and one bias.
  Reject more than 1 MiB of padding weights per block before allocating them.
  Concatenation requires finite current inputs at every step and finite `rc`
  weights and bias. Zero times infinity in a padding projection produces NaN.
  Check parameters and the observed example drive during export. Finite external
  inputs do not rule out upstream overflow during replay.
  Resolve symbolic links and stage files in the writable target directory.
  Atomically replace the target after serialization. On POSIX this can replace
  a read-only file. Other hard links and open handles retain the original file.
- **`lava_exchange`** exports to Lava-DL slayer blocks.
- **`lynxi_exchange`** builds through Lyngor and runs through lynpy.

NIR, Lava and Lynxi SDK-dependent functions sit behind `try`/`except`, so the rest of
each module imports without the optional dependencies. NIR import/export raises a
clear `ImportError` with the `spikingjelly[nir]` installation command when needed.

## Known limitations

- Lynxi export and slayer-dependent Lava conversion have no tests in `test/`.
