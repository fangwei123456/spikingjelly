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

## Decision conversion

`GatedMLPRecipe` converts bias-free SiLU gated MLPs using fixed input and product
thresholds. `calibrate_gated_mlp` fits those thresholds from label-free currents.
The resulting `GatedMLPSNN` owns its pulse state and passes cumulative currents
at its boundaries; internal events are signed values in {-1, 0, 1}. Pulse state
is excluded from `state_dict`; weights, thresholds and encoding metadata persist.

`Decision1SNNRecipe` converts the Qwen3.5 Decision graph in place using supplied
calibration and compensated weights. Its native `Decision1SNNModel` owns request
reset and scheduling. Single steps advance the global macro-pulse clock, and
multi-step calls preserve state across pulse segments. Tokens and candidate
positions remain fixed until reset; token continuation and KV caches are unsupported.
Complete requests run causal pulse trajectories layer by layer, release finished
layer state, and return final logits. FA and head each execute two local 32-phase
stages per macro-pulse invocation; these phases do not represent hardware cycles.

The experiment adapter owns trusted release loading, tokenizer/config provenance
and portable artifact packaging. The framework owns converted graph execution
and has no process-global attention registration or experiment-path dependency.

## Known limitations

- Rate coding has no max-pooling rule.
- Qwen2 conversion is experimental and establishes no latency or energy gain.
- FX tracing has Torch 2.6 and 2.7 workarounds that patch `torch.reshape`.
