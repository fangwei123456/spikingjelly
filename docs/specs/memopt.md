---
id: memopt
type: submodule-design
status: draft
title: Memory-efficient training
parent: activation-based
---

## Responsibility

`memopt` reduces training memory. `checkpoint` and `checkpoint_module` recompute,
`SpikeCompressor` shrinks stored spikes, and `optimize_memory` applies these to a model.

## Boundary

- Depends only on `base`.
- Does not own neuron execution, and does not wrap models for DDP or FSDP.

## Contracts

- `checkpoint_module` keeps `state_dict` keys unchanged, so checkpoints and weights
  need no conversion. Capture the entire subtree in the order defined by
  `activation-based`. Use ordinary module replay, including forward overrides,
  even when the root provides a native transition. Commit all final states once. Recomputing with explicit
  states leaves the committed queue objects in place. Modules with and
  without buffers both run the normal forward hooks. Hooks may run again
  during backward and must be safe to replay.
- `optimize_memory` changes the model in place and must run before DDP or FSDP
  wrapping. During forward and backward probes, `base._temporary_memories`
  preserves differentiability in grad mode but disconnects the caller's graph.
  Runtime snapshots handle RNG, buffers and parameter gradients separately.
  Shared buffers use one copy. Even on failure, probes restore original bindings,
  including lazy tensor slots, without writing to buffers saved for backward.
- Levels are cumulative: 1 selective checkpointing, 2 spatial split, 3 temporal split,
  4 greedy unwrapping.
- Automatic bit compression requires `compress=True`, a binary first positional
  tensor on every observed call, and no veto from `can_compress(module)` on any
  rank. Only the first part returned by `split_fn` can inherit compression from
  its parent, and the part must qualify independently. Temporal splits preserve
  the checkpoint's compressor.
- Spatial splitting needs `split_fn`, and temporal splitting needs `can_chunk`. Without
  them, levels 2 and 3 stop after level 1 with no error.
- A search measures CUDA peak memory, and raises without CUDA.
- With `process_group`, all ranks must call in the same order, and the group covers
  DP×TP of the current pipeline stage.
- Spatial splitting runs before temporal, because temporal splitting conflicts with
  temporal parallelism and breaks fusion across `T`.

Only Vision and Megatron training integrate `memopt`. Inference and export build with
`memopt_level=0`.

## Known limitations

- `checkpointing.py` and `pipeline.py` use PyTorch's private `checkpoint_wrapper`, so
  Torch upgrades can break them.
- A single probe cannot prove future inputs are binary. Use `can_compress` to
  exclude modules that can receive other values.
