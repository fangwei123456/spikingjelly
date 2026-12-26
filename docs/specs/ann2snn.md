---
id: ann2snn
type: submodule-design
status: draft
title: ANN-to-SNN conversion
parent: activation-based
depends-on: [neuron]
---

## Responsibility

`ann2snn` turns trained ANNs into SNNs. A converter runs a fixed process and holds no
conversion rules; a recipe supplies them.

## Boundary

- Recipes are strategy objects with no `convert` or `run` entry point.
- Conversion-specific modules (`operators`, `qcfs`, `modules`) belong here, and may use
  the core modules and `quantize`.

## Conversion paths

| Path | For | Process |
| --- | --- | --- |
| `FXConverter` + `FXConversionRecipe` | Networks that FX can trace and rewrite | validate, trace, insert observers, calibrate, replace, finalize |
| `ModuleConverter` + `ModuleConversionRecipe` | Conversions that swap submodules without rewriting a graph, such as SpikeZIP and Qwen2 | validate, convert module |

The FX process runs under `no_grad` and restores training flags. A recipe for one path
raises `TypeError` on the other. `Converter` and `ConversionRecipe` are compatibility
names for the FX path and never dispatch to the module-tree path.

## Temporal-difference state

`TDModule` registers one memory per name in the `input_memory_names` class
attribute, followed by `y_cum`. The default is `("x_cum",)`. Custom multi-input
subclasses declare their names in positional input order before construction.
The local explicit state follows the same order as registration. Unary operators
use `(x_cum, y_cum)`, products use `(a_cum, b_cum, y_cum)`, and attention uses
`(q_cum, k_cum, v_cum, y_cum)`. Multi-head attention accumulates projected
heads. Its projection modules own their separate unary states.

On built-in multi-input operators, `x_cum` reads the inputs as a tuple and is
`None` after reset. A change to any input's shape, dtype or device restarts
the operator's local input and output accumulators together. In
`TDMultiheadAttention`, projections whose input shapes stay the same can
retain state. Call `reset()` before changing either the query length (Q) or
the source length (K/V) to clear all projections and the attention state.

## Known limitations

- Rate coding has no max-pooling rule.
- SpikeZIP attention modules reject a multi-step call from a non-reset state. Other
  SpikeZIP modules resume from their stored state.
- Qwen2 conversion is experimental and establishes no latency or energy gain.
- FX tracing has Torch 2.6 and 2.7 workarounds that patch `torch.reshape`.
