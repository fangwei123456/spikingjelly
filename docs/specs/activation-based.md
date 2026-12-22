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
| exchange modules | `base`, `functional`, `layer`, `neuron`, `quantize`, `surrogate` |

`memopt` and `precision` do not import `distributed`. `distributed` gets memory
optimization through model builders.

## State model

- **Step modes.** `'s'` processes one step, `[N, *]`; `'m'` processes a time-major
  sequence, `[T, N, *]`.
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
  which inputs to retain. Managed queues detach tensors out of place and follow
  device and dtype conversions, including reset values.
  Loading state and replicating a module copy the queue container without
  severing gradients. Deep copies use independent leaf tensors, preserving
  `requires_grad` and repeated references.
- **Temporary memories.** For a fixed set of registrations, `base._temporary_memories`
  uses `load_memories` to bind explicit states without cloning their tensors. Callers
  must not modify those tensors in place. Without explicit states, it clones tensors
  from `extract_memories` independently of their autograd history. Repeated references
  to one tensor share a copy, but distinct views need not share storage. Fusion and
  NIR tracing use detached copies. Each scope restores the original memory dictionaries
  on exit, including setup or execution failures, so nested calls preserve queue
  identity. Evaluation fusion and NIR shape inference remove tensor constants
  attached by their own FX tracers. The separate NIRTorch conversion trace can
  still leave constants on the original model when `fuse_bn=False`. Temporary
  memories do not isolate writes through external aliases or other attributes.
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
  into an explicit-state call, which `memopt` relies on.
  `FlexSN.functional_forward` binds its current registered static tensors when
  omitted; its lower-level step methods require them explicitly.
  Checkpoint buffer snapshots preserve gradients and commit updates once.
  Non-leaf buffer commits rebind shared module aliases without modifying autograd
  sources; leaf buffers retain their objects and are updated in-place.
  FlexSN tracing isolates compiler probes from the caller's saved-tensor hooks,
  and its one-time CUDA implementation selection runs eagerly while `torch.compile`
  traces (Torch 2.11 and later) or outside the compiled graph (earlier versions).
- **Step-mode leaves.** Built-in `StepModule` implementations are atomic leaves whose
  children are normally not `StepModule`s. Networks, blocks and attention stay plain
  `nn.Module`s. Explicit scheduling containers and modules that own independent
  temporal state may be exceptions, and must document why. The rule does not restrict
  user modules. Evaluation Conv–BatchNorm fusion traces through built-in
  `StepModeContainer` children in single-step mode, where they act as ordinary
  sequences. Multi-step containers and atomic step layers remain leaves.

- **DropConnect state.** With `invariant=True`, `DropConnectLinear` caches boolean
  connection masks until reset and applies them to the current parameters each
  step. Reinitialize old explicit invariant states. Subclasses customize mask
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

- **`nir_exchange`** imports and exports. Imported graphs carry explicit state, so
  `reset_net` does not affect state a caller already holds.
- **`lava_exchange`** exports to Lava-DL slayer blocks.
- **`lynxi_exchange`** builds through Lyngor and runs through lynpy.

NIR, Lava and Lynxi SDK-dependent functions sit behind `try`/`except`, so the rest of
each module imports without the optional dependencies. NIR import/export raises a
clear `ImportError` with the `spikingjelly[nir]` installation command when needed.

## Known limitations

- Lynxi export and slayer-dependent Lava conversion have no tests in `test/`.
