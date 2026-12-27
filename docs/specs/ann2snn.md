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
`(q_cum, k_cum, v_cum, y_cum)`. `TDMultiheadAttention` owns the step mode for
the entire operation. This composite has zero local slots. It passes the
12 explicit states to five children and returns `((out, None), next_states)`.
Validate the full state pack before projecting. An invalid slot type must not
silently restart a child accumulator. Accumulators accept tensors or `None`.
SpikeZIP counters are Python integers. Each ST-BIF pair initializes together. Managed calls commit the results together. Individual child modes only apply
to standalone calls. Attach hooks
and checkpoint wrappers to the whole MHA. Its `attention` leaf accumulates
projected heads. The four `TDLinear` projections own separate unary states.
The whole-network order is attention, query, key, value, output. A causal
request overrides the explicit MHA mask for that call only.

On built-in multi-input operators, `x_cum` reads the inputs as a tuple and is
`None` after reset. A change to any input's shape, dtype or device restarts
the operator's local input and output accumulators together. In
`TDMultiheadAttention`, projections whose input shapes stay the same can
retain state. Call `functional.reset_net(op)` before changing the query length (Q) or
the source length (K/V) to clear all projections and the attention state.

## SpikeZIP attention

ViT and RoBERTa attention implement explicit subtree transitions. They select
the mode of each child call without changing child modes. ViT has no local
state. RoBERTa's local `t` precedes the projection and neuron slots so
the static mask is added once between resets. For a resumed sequence, use
the incoming ST-BIF accumulators after conversion to the corresponding input
device and dtype for both operands. Subtract the previous
product from the first cumulative product. Embeddings and the ViT class and
position tokens are emitted only on the first step after reset. Embedding
`t` records whether the initial emission has happened. Use `reset_net`
between sequences. A local reset clears only the RoBERTa counter and
leaves all ViT attention state intact. Converted
ViT models register the token step in `_spikezip_tokens.t` rather than
keeping a counter outside the explicit state.

## Known limitations

- Rate coding has no max-pooling rule.
- Qwen2 conversion is experimental and establishes no latency or energy gain.
- FX tracing has Torch 2.6 and 2.7 workarounds that patch `torch.reshape`.
