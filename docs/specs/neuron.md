---
id: neuron
type: submodule-design
status: draft
title: Spiking neurons
parent: activation-based
depends-on: [ops]
---

## Responsibility

`neuron` holds the public neuron modules. A module owns hyperparameters, state
materialization and trajectories. Dynamics are explicit-state transitions in
`functional/neuron.py`, and kernels and their selection are in `ops`.

`neuron/__init__.py` separates core neurons, which are general building blocks, from
research neurons, which reproduce specific papers.

## Boundary

- Depends on `base`, `functional` and `surrogate`.
- Reaches `ops` only for FlexSN, few-spike execution and surrogate eligibility checks.
  Ordinary dynamics go through `functional`.
- When a constructor has a default surrogate, omitting it or passing `None` creates
  a fresh instance with the neuron-specific defaults. The constructor keeps an
  explicitly supplied surrogate by reference.

## Transition contract

Every explicit-state transition has the form
`(Y_t, V_t) = Phi(X_t, V_{t-1}; theta)`.

- A transition never reads or writes `MemoryModule` memory. The owning module reads
  state, calls the transition, and writes state back.
- `V_t` may hold several tensors, and charge, fire and reset need not be separate
  steps.
- Multi-step transitions take `[T, ...]` and return the output sequence and final
  state, plus optional `v_seq`. `v_seq` is derived monitoring data, and the next call
  does not take it as state.

## Neuron families

- **`BaseNode`** has independent single-step and sequence implementations.
  Overriding the single-step method affects single-step execution only. A subclass
  of a concrete neuron inherits its sequence dynamics until it supplies its own.
  Managed and explicit sequence calls use the same equations. Managed calls commit
  all final states and can record trajectories; explicit calls return final states.
  Recording must not change the output, gradient rule or final states. A sequence
  may call a kernel or loop over a fixed functional transition. A direct subclass
  without a sequence implementation raises on multi-step execution.
- **`SimpleBaseNode`** exposes overridable `neuronal_charge`, `neuronal_fire` and
  `neuronal_reset` methods. Managed sequences call the single-step method at
  each time step. Simple IF and LIF also expose matching explicit transitions.
  A subclass that overrides one of these methods or `single_step_forward`
  must implement the same dynamics in `single_step_functional_forward`.
- **`FlexSN`** is for custom dynamics. A user writes a core, and FlexSN picks Torch,
  Triton or a higher-order-operator path itself. It does not use `ops` selection or its
  environment overrides. Its Triton kernels take the number of time steps and the
  number of elements per step at runtime. They unroll the time loop up to
  `SJ_TRITON_NEURON_KERNEL_STATIC_RANGE_MAX_T`.
  Multi-step CUDA selection is cached per device and dtype. Input dtypes missing
  from the Triton runtime's type table use Torch/HOP before any kernel is built.

Sequence-native models retain their sequence semantics (for example, MaskedPSN
does not advance its streaming queue in sequence mode). The standalone SLTT neuron and the
[OTTT and DPET projection pairs](online-learning.md) support single steps only.

In neuron `MemoryModule` classes, surrogate functions and the LIAF activation
are tensor-only callbacks.
They cannot advance registered temporal states. Use a composite with explicit
state arguments for a stateful activation. DSR and GatedLIF reject single-step
assignment as well as unsupported construction modes.

A new built-in neuron needs reference equations in `ops`, a transition in `functional`,
and a module here. Custom neurons use explicit-state transitions or FlexSN.

## Known limitations

- `flexsn_hop.py` patches PyTorch Dynamo internals, so Torch upgrades can break it.
