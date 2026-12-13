spikingjelly.activation\_based.ann2snn package
==============================================

Overview
++++++++

``spikingjelly.activation_based.ann2snn`` is organized around two conversion
paths:

* FX graph conversion for recipes that trace and rewrite a
  ``torch.fx.GraphModule``.
* Direct ``nn.Module`` tree conversion for recipes that replace modules without
  FX tracing.

Most users start by choosing a converter, then a conversion recipe. Lower-level
operators, factories, and helper functions are documented after the public
conversion APIs.

Quick Start
+++++++++++

For a standard ReLU CNN, use the rate-coding recipe with a calibration loader:

.. code-block:: python

   from spikingjelly.activation_based import ann2snn

   recipe = ann2snn.RateCodingRecipe(
       dataloader=calibration_loader,
       mode="max",
   )
   snn = ann2snn.FXConverter(recipe).convert(ann)

Choose the algorithm first, then its executor:

* ``RateCodingRecipe`` or ``LocalThresholdBalancingRecipe`` for ReLU CNNs;
  use ``FXConverter`` and a calibration dataloader.
* ``TransformerTDEquivalentRecipe`` or ``STATransformerRecipe`` for FX-traced
  Transformer graphs; use ``FXConverter``.
* ``SpikeZIPTFQANNRecipe`` or ``Qwen2SNNRecipe`` for supported module trees;
  use ``ModuleConverter``.

To implement a custom algorithm, subclass ``FXConversionRecipe`` and override
only the lifecycle steps it needs (usually ``replace`` and optionally
``calibrate``). Use ``ModuleConversionRecipe`` instead when the algorithm
replaces modules directly without an FX graph. The converter owns execution,
state restoration, and device placement; the recipe owns algorithm behavior.

Converters
++++++++++

ANN2SNN exposes two explicit conversion executors:

* ``FXConverter`` converts through a ``torch.fx.GraphModule``. The historical
  public names ``Converter`` and ``ConversionRecipe`` are compatibility aliases
  for ``FXConverter`` and ``FXConversionRecipe``.
* ``ModuleConverter`` converts a plain ``nn.Module`` tree without FX tracing.
  It accepts only ``ModuleConversionRecipe`` instances. This is the path used
  by module-tree conversions such as SpikeZIP QANN-to-SNN.

There is no automatic cross-path dispatch. Passing a module-tree recipe to
``Converter`` / ``FXConverter`` or an FX recipe to ``ModuleConverter`` raises a
``TypeError``.

.. automodule:: spikingjelly.activation_based.ann2snn.converter
   :members:
   :undoc-members:
   :show-inheritance:

Conversion Recipes
++++++++++++++++++

Recipes describe the conversion algorithm. The built-in recipes fall into three
groups:

* **CNN and rate-coding conversion**: ``RateCodingRecipe`` and
  ``LocalThresholdBalancingRecipe``.
* **Transformer FX conversion**: ``TransformerTDEquivalentRecipe`` and
  ``STATransformerRecipe``.
* **Module-tree QANN/LLM-to-SNN conversion**: ``SpikeZIPTFQANNRecipe`` and
  ``Qwen2SNNRecipe``.

FX recipes subclass ``FXConversionRecipe`` and are executed by
``FXConverter`` / ``Converter``. Module-tree recipes subclass
``ModuleConversionRecipe`` and are executed by ``ModuleConverter``. The
historical name ``ConversionRecipe`` is a compatibility alias for
``FXConversionRecipe``.

.. automodule:: spikingjelly.activation_based.ann2snn.recipes
   :members:
   :undoc-members:
   :show-inheritance:

Rate-Coding Neurons
+++++++++++++++++++

``RateCodingRecipe.neuron_factory`` accepts a callable from the calibrated
layer scale to a spiking-neuron module. Leaving it as ``None`` creates the
standard ``IFNode`` directly.

Stateful Operators and Runtime Modules
++++++++++++++++++++++++++++++++++++++

Temporal-difference (TD) operators in
``spikingjelly.activation_based.ann2snn.operators`` follow stateful
SpikingJelly step-mode semantics:

* ``ann_forward(...)`` runs the ordinary stateless ANN/PyTorch operation and
  does not read or write module memory.
* ``step_mode="s"`` / ``single_step_forward(...)`` consumes one differential
  timestep, updates cumulative memory, and returns one differential output.
* ``step_mode="m"`` / ``multi_step_forward(...)`` consumes a complete sequence
  whose first dimension is time, uses vectorized cumulative-sum /
  temporal-difference execution where implemented, and leaves the final memory.
* Call ``reset()`` before starting an independent sequence.

This means ``single_step_forward`` is not the ordinary ANN forward path for TD
operators. Use ``ann_forward`` when comparing a TD module with the source
PyTorch module at one non-temporal input.

The experimental ``matmul_delta`` and ``mul_delta`` functions are stateless
incremental-product primitives. Their caller owns cumulative input values and
output current. They interpret no time axis and require no reset; event-input
semantics require bounded spike increments supplied by the caller.

.. automodule:: spikingjelly.activation_based.ann2snn.operators
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: spikingjelly.activation_based.ann2snn.qcfs
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: spikingjelly.activation_based.ann2snn.modules
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr

Utilities
+++++++++

.. automodule:: spikingjelly.activation_based.ann2snn.utils
   :members:
   :undoc-members:
   :show-inheritance:

Examples
++++++++

.. toctree::
   :maxdepth: 2

   examples <spikingjelly.activation_based.ann2snn.examples>

Calibrated gated MLP
++++++++++++++++++++

``GatedMLPRecipe`` converts a bias-free SiLU gate/up/down block through
``ModuleConverter``. Its boundaries are cumulative currents, whereas the TD
operators above consume increments. Both input and product projections receive
signed events. The source projection parameters are shared and should be frozen
for inference. ``reset()`` clears all pulse state, and ``step_mode='m'`` repeats
the same single-step computation. Saving a state_dict stores weights and calibrated
thresholds, excluding the transient pulse state. Reconstruct the same architecture
before loading with ``weights_only=True``.

.. code-block:: python

   import io
   import torch
   from torch import nn
   from spikingjelly.activation_based import ann2snn

   class Block(nn.Module):
       def __init__(self):
           super().__init__()
           self.gate_proj = nn.Linear(4, 8, bias=False)
           self.up_proj = nn.Linear(4, 8, bias=False)
           self.down_proj = nn.Linear(8, 4, bias=False)
           self.act_fn = nn.SiLU()

   torch.manual_seed(41)
   block = Block().eval()
   data = [torch.randn(1, 3, 4)]
   scales = ann2snn.calibrate_gated_mlp(block, data)
   recipe = ann2snn.GatedMLPRecipe(*scales)
   snn = ann2snn.ModuleConverter(recipe).convert(block)
   snn.step_mode = 'm'
   trajectory = data[0].unsqueeze(0).expand(32, -1, -1, -1)
   output = snn(trajectory)
   checkpoint = io.BytesIO()
   torch.save(snn.state_dict(), checkpoint)
   checkpoint.seek(0)
   restored = ann2snn.ModuleConverter(recipe).convert(Block().eval())
   restored.load_state_dict(torch.load(checkpoint, weights_only=True))
   restored.step_mode = 'm'
   torch.testing.assert_close(restored(trajectory), output, atol=0, rtol=0)

Native Decision models
++++++++++++++++++++++

``Decision1SNNRecipe`` uses the existing ``ModuleConverter`` for a locally
verified Qwen3.5 Decision backbone and Choice head. The application supplies a
format-1 calibration mapping and retains the original typed request interface.
The source child tree is consumed in-place. The resulting model owns pulse and
request state, with no per-instance forward patches or global attention registry.
Single steps and T segments retain cumulative-current state. Complete requests
process causal trajectories layerwise, release completed-layer state, and return
the final head scores. FA and head local phases remain explicit and exceed the
macro-pulse count. They are not physical hardware cycles.

The standalone example consumes trusted local model code and a label-free or
previously frozen calibration packet, without downloading or training implicitly.
Provide a System One JSON request containing ``state`` and ``questions``.

.. code-block:: bash

   python -m spikingjelly.activation_based.ann2snn.examples.decision1_native \
       --model MODEL_DIRECTORY --calibration calibration.pt \
       --request request.json --device cuda:0

Reset before changing token/candidate tensors during a pulse sequence. Deployment
applications must save the architecture, immutable calibration buffers, conversion
mapping, source identity and execution contract alongside safe weight state.
Transient pulse state is not a deployment checkpoint or a token-generation cache.
