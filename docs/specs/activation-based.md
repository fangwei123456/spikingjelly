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
- **State ownership.** Each built-in `MemoryModule` is a leaf with respect to
  memory. It may have ordinary child operators, but no `MemoryModule` descendant.
  A storage-only leaf needs no forward method. Compose leaves with `nn.Module`
  and use `StepModule` when a container must schedule its own time steps.
  A leaf's optional `functional_forward` consumes and returns exactly its own
  registered slots, in order, without reading or advancing live memories.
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
  one copy; distinct views need not share storage. Nested scopes restore original
  bindings, queue identities and built-in neuron traces even on setup or
  execution failure. External aliases and other attributes are not isolated. Evaluation fusion and NIR shape
  inference use detached copies and remove their FX tensor constants. NIRTorch
  retraces the resulting FX graph module, so its constants stay off the original model.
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
  warns about user-defined nesting, and rejects multiple paths to the same
  stateful instance. Sharing parameters and calling a leaf across time are valid.
  Reconvert after changing topology or registrations. The default call uses
  the ordinary PyTorch module, including hooks, overrides and tuple handling.
  Temporary bindings require exclusive use. RNG, buffers and hook side effects
  are separate from registered memories.
  `FlexSN.functional_forward` binds its current registered static tensors when
  omitted; its lower-level step methods require them explicitly.
  Checkpoint buffer snapshots preserve gradients and commit updates once.
  Non-leaf buffer commits rebind shared module aliases without modifying autograd
  sources; leaf buffers retain their objects and are updated in-place.
  FlexSN tracing isolates compiler probes from the caller's saved-tensor hooks,
  and its one-time CUDA implementation selection runs eagerly while `torch.compile`
  traces (Torch 2.11 and later) or outside the compiled graph (earlier versions).
- **Step modes and nesting.** A `StepModule` selects how it processes an input.
  Ordinary compositions use `nn.Module`. Nesting is valid when a module owns
  the schedule for its children. Mode assignment and single-step validation
  walk through ordinary blocks and stop at these schedulers, including
  `TDMultiheadAttention`. User modules keep recursive mode configuration by
  default. Reset, detach and memory traversal still visit all state owners.
  Use separate instances when two paths require different modes.
  Evaluation Conv–BatchNorm fusion traces through built-in
  `StepModeContainer` children in single-step mode, where they act as ordinary
  sequences. Multi-step containers and atomic step layers remain leaves.

- **Recurrent scheduling.** `RecurrentContainer` calls
  `sub_module(combine(previous, current))` and commits `history.y` after each
  successful step. Its children stay in single-step mode. The shape must
  match the input except for a declared output width. The linear form
  preserves `rc(cat(current, previous))`, including parameter order. Reset
  the network after a failed managed call. Use `history.reset()` only when
  clearing feedback independently.
- **DropConnect state.** `DropConnectLinear` runs its activation once per step,
  including before sample averaging at evaluation. Its `masks` leaf and the
  activation are siblings. With `invariant=True`, it caches boolean masks until
  reset and applies them to current parameters, including for FPTT replay.
  Reinitialize old explicit invariant states. Subclasses customize mask
  sampling with `_sample_masks(batch_size)`. Non-invariant training calls
  `drop(batch_size)` each step and keeps the mask slots empty.

## Other modules

- **`learning`** holds local plasticity learners and gradient-based online training
  (FPTT, OTTT, SLTT). Learners consume `monitor` records, and OTTT layers stay in
  `layer`.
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
- **`lava_exchange`** exports to Lava-DL slayer blocks.
- **`lynxi_exchange`** builds through Lyngor and runs through lynpy.

NIR, Lava and Lynxi SDK-dependent functions sit behind `try`/`except`, so the rest of
each module imports without the optional dependencies. NIR import/export raises a
clear `ImportError` with the `spikingjelly[nir]` installation command when needed.

## Known limitations

- Lynxi export and slayer-dependent Lava conversion have no tests in `test/`.
