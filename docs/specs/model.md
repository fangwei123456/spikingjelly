---
id: model
type: submodule-design
status: draft
title: Predefined SNN models
parent: activation-based
depends-on: [neuron, memopt, distributed]
---

## Responsibility

`model` holds predefined SNN families and their builders, covering CNNs and spiking
Transformers.

## Boundary

- Models and blocks are plain `nn.Module`s composed of neurons and layers, under the
  step-mode rule in `activation-based`.
- Families accept `spiking_neuron` and neuron keyword arguments, and keep their defaults
  when these are omitted.
- `Spikformer.forward` averages classifier logits over time to return
  `[N, num_classes]` for images and sequences. Its separate pipeline head keeps
  `[T, N, num_classes]` so pipeline training can merge microbatches along dimension 1.
- [Online VGG](online-learning-migration.md) pairs each hidden projection with
  its LIF by default and leaves the readout untraced. Plain neuron factories keep
  the original separate projection and neuron layers.
- `spikformer` and `sew_resnet` also provide `ModelBuilder`s, which own tensor
  parallelism and `memopt` for `distributed`. That import direction is debt; see
  `architecture`.
- Import implementation blocks from their submodules. The package does not re-export
  them.
