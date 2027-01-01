Operation Counters and Energy Estimation
=========================================

Author: `Yifan Huang (AllenYolk) <https://github.com/AllenYolk>`_

中文版： :doc:`../cn/op_counter`

Use ``spikingjelly.activation_based.op_counter`` to count FLOPs, memory accesses,
SynOps, MACs, and ACs during one execution and estimate energy from those counts.
Results depend on input shape, spike sparsity,
and ``train``/``eval`` mode, so profile a configuration that represents the
target workload.

Overview
++++++++++++++++++++++++

Runtime Counting Modes
----------------------

Built-in counters observe the ATen operations that PyTorch executes.
A call to ``nn.Linear`` counts once, even though it calls ``F.linear``.
Calling the same layer twice counts both projections.

* ``DispatchCounterMode`` intercepts ATen operators.
* ``FunctionCounterMode`` runs custom rules for ``torch.*`` functions.
* ``ModuleCounterMode`` binds counters to a model and supports custom module rules.

Several counters can share a run. An operation contributes to ``Global``
and each enclosing module. Read ``Global`` for the total. The forward pass
can update neuron state and training buffers.

Call ``functional.reset_net(model)`` before each independent sequence.
Keep the state between chunks of one continuous stream. Clear accumulated
counts separately with ``counter.reset()``. If a count is zero, look up the
layer and operator in ``counter.get_counts()``. Use ``mode.get_unsupported(counter)``
to see what this counter skipped in the most recent context.

Basic Counting Workflow
++++++++++++++++++++++++

Using ``DispatchCounterMode``
------------------------------

Pass the counters to ``DispatchCounterMode`` and run the forward pass inside
the context. Call ``backward()`` there to include the backward pass.
Read ``get_total()`` for global totals or ``get_total("Sequential.1")`` for
one layer. ``get_counts()[scope][op]`` gives the contribution of one operator.

Custom rules can return integers or floats. To sum several metrics separately,
declare ``metric_names`` on the subclass and return a dictionary.
See the :ref:`example <op-counter-named-metrics>`.

Both ``train()`` and ``eval()`` can be counted. For modules such as dropout or
batch normalization, use the mode that matches the target workload.

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, neuron, op_counter

    model = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        neuron.IFNode(),
        nn.Linear(16, 4, bias=False),
    )
    x = (torch.rand(2, 8) > 0.5).float()

    flop_counter = op_counter.FlopCounter()
    mem_counter = op_counter.MemoryAccessCounter()
    state = op_counter.NeuronStateCounter()

    functional.reset_net(model)
    with op_counter.DispatchCounterMode(
        [flop_counter, mem_counter, state], strict=False
    ) as mode:
        _ = model(x)

    print("FLOPs:", flop_counter.get_total())
    print("Memory access (bytes):", mem_counter.get_total())
    print("First layer FLOPs:", flop_counter.get_total("Sequential.0"))
    print("Skipped by FlopCounter:", mode.get_unsupported(flop_counter))
    print(state.get_total("Sequential.1")["state_reads"])
    print(state.get_projection_counts()["Global"]["potential_buffer_bytes"])

``NeuronStateCounter`` tracks state tensors, including the voltage in
``SimpleIFNode`` and ``SimpleLIFNode``. Forward passes add to ``state_reads``.
``potential_buffer_bytes`` tracks the largest state buffer in the scope.

With the default hard reset, IF costs 7 FLOPs per element per step and LIF
costs 10. With soft reset, the counts are 5 and 8. When PyTorch dispatches
a single registered IF or LIF forward operator, ``FlopCounter`` uses the
reference equations. ``MemoryAccessCounter`` counts the operator's tensor
inputs and outputs. Fusion can change the visible byte count even when
the FLOPs stay the same.

The package logger emits per-operation ``DEBUG`` records. They can be expensive
on large models, so enable them only while diagnosing counts:

.. code-block:: python

    from spikingjelly.logger import logger

    logger.enable("spikingjelly")

By default, each counter skips operators for which it has no rule.
With ``strict=True``, a missing rule in any counter raises ``NotImplementedError``.

Using ``ModuleCounterMode``
---------------------------

``NeuromorphicMemoryAccessCounter`` counts logical reads and writes during
the bound model's forward pass, including functional projections. Hooks
identify the active modules, time steps and state sizes. If a matrix product
leaves the weight unidentified, the counter records an unsupported operation
or raises with ``strict=True``.

Custom rules use ``("forward" | "backward", module_type)`` as keys.
Run both passes in the same ``ModuleCounterMode`` context to count gradients.
Exiting the context removes hooks and preserves counts. Module scopes use
the root class name and qualified child paths.

.. code-block:: python

    memory_counter = op_counter.NeuromorphicMemoryAccessCounter()
    functional.reset_net(model)
    with op_counter.ModuleCounterMode(
        [memory_counter], model=model, strict=True
    ) as mode:
        _ = model(x)

    totals = memory_counter.get_total()
    print(totals["weight_read_bytes"], totals["bias_read_bytes"])
    print(sum(totals.values()))
    print(mode.get_unsupported(memory_counter))

The four built-in metrics all count bytes, so their sum gives total logical
traffic. To read one layer, replace ``memory_counter.get_counts()[scope]``
with ``memory_counter.get_total(scope)``. Custom module rules on this counter
must return a dictionary of declared metrics.

After any mode exits, call ``mode.get_unsupported(counter)`` to inspect subjects
skipped by a non-strict run.

Available Counters
-------------------

* :class:`FlopCounter <spikingjelly.activation_based.op_counter.flop.FlopCounter>`:
  counts floating-point operations.
* :class:`MemoryAccessCounter <spikingjelly.activation_based.op_counter.memory_access.MemoryAccessCounter>`:
  estimates bytes read and written from tensor sizes.
* :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`:
  counts synaptic additions in projections such as matrix products and convolutions.
* :class:`MACCounter <spikingjelly.activation_based.op_counter.mac.MACCounter>`:
  counts multiply-accumulates (MACs).
* :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`:
  counts accumulations (ACs), including SynOps and residual additions.

A tensor is binary if all its values are zero or one, even when its dtype is
floating point. In a linear layer, each multiply-accumulate counts as a MAC
when neither tensor is binary. If one tensor is binary, its ones trigger
synaptic additions. If both are binary, only pairs of ones count as SynOps.
Matrix products count these pairs directly, so rounding or overflow in the
output cannot change the count.

For a single output with weights ``[0., 1.]``, the input ``[0.5, 0.2]`` gives
one SynOp. The input ``[1., 0.]`` gives zero SynOps, although the layer still
reads the first weight.

For binary residual addition or subtraction, count the ones in both inputs
after broadcasting. Adding ``[1., 0., 1.]`` to a zero tensor of shape ``[8, 3]``
costs two ACs per row, or 16 ACs in total. In-place ``add_`` gives the same
count. These ACs contribute no SynOps.

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Linear(8, 4, bias=False)
    spike_x = (torch.rand(2, 8) > 0.5).float()

    synop_counter = op_counter.SynOpCounter()
    with op_counter.DispatchCounterMode([synop_counter], strict=False):
        _ = model(spike_x)

    print("SynOps:", synop_counter.get_total())

Roofline Analysis Example
--------------------------

The following example counts FLOPs, memory access, and arithmetic intensity for
one training step. Remove ``backward()`` for inference.

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Sequential(
        nn.Conv2d(2, 4, kernel_size=3, padding=1, bias=False),
        nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False),
    )
    x = torch.rand(1, 2, 16, 16)

    flop_counter = op_counter.FlopCounter()
    mem_counter = op_counter.MemoryAccessCounter()

    with op_counter.DispatchCounterMode([flop_counter, mem_counter], strict=False):
        y = model(x)
        y.sum().backward()

    flops = flop_counter.get_total()
    mem_bytes = mem_counter.get_total()
    intensity = flops / mem_bytes if mem_bytes > 0 else float("inf")

    print("total FLOPs:", flops)
    print("total memory access (bytes):", mem_bytes)
    print("arithmetic intensity (FLOPs/byte):", intensity)

To plot a roofline chart, supply the hardware's peak compute and bandwidth.
Each MAC counts as two FLOPs. Ideal traffic assumes each operator reads its
inputs once and writes its outputs once. Caching and tiling affect actual
DRAM traffic.

For per-layer backward costs, run both passes in the same context as above.
Each branch accounts for its own gradient computations. Merging shared
gradients counts in the scopes the branches have in common.

When comparing attention models, check which operators PyTorch dispatched.
For a single scaled dot-product attention operator, FLOPs cover the two
matrix products. Traffic covers Q, K, V, the optional mask and the output.
If PyTorch decomposes the operation, the counters also see separate scaling
and softmax operations and traffic for intermediate tensors.

Energy Estimation Example
+++++++++++++++++++++++++++++++++++

Simple Energy Example
---------------------

Run inference estimators after ``model.eval()``. The first example uses Simple
Energy:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Linear(8, 4, bias=False).eval()
    x = torch.rand(2, 8)

    report = op_counter.estimate_simple_energy(model, x)

    print("total energy (pJ):", report.energy_total_pj)
    print("compute energy (pJ):", report.energy_compute_pj)
    print("MAC energy (pJ):", report.energy_mac_pj)
    print("AC energy (pJ):", report.energy_ac_pj)
    print("memory energy (pJ):", report.energy_memory_pj)
    print("counts:", report.counts)

Use ``profiler.counter`` to see how many MACs each ATen operator in the linear
layer performed and how many bytes of weights it read.

.. code-block:: python

    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        model(x)

    print(profiler.counter.get_total()["mac"])
    for op, counts in profiler.counter.get_counts()["Linear"].items():
        print(op, counts["mac"], counts["weight_read_bytes"])

For a coverage check and the sum of the four byte counts
(``memory_access_bytes``), call ``profiler.get_counts()``. Use standalone counters
to customize individual rules.

Select another cost regime explicitly:

.. code-block:: python

    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig.fp16()
    )
    report_fp16 = op_counter.estimate_simple_energy(model, x, config=cfg)
    print("FP16-regime energy (pJ):", report_fp16.energy_total_pj)

The Lemaire estimator also includes addressing and neuron state:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import neuron, op_counter

    model_snn = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        neuron.IFNode(),
        nn.Linear(16, 4, bias=False),
    ).eval()
    spike_x = (torch.rand(2, 8) > 0.5).float()

    lemaire_report = op_counter.estimate_lemaire_energy(model_snn, spike_x)
    print("Lemaire total (pJ):", lemaire_report.total_pj)
    print("Lemaire breakdown:", lemaire_report.breakdown_pj)

High-Level Energy Models
++++++++++++++++++++++++

Model Overview
--------------

.. list-table::
   :header-rows: 1
   :widths: 26 27 47

   * - Model
     - Entry point
     - What it prices
   * - Simple Energy
     - ``estimate_simple_energy``
     - Forward MACs and ACs, parameter reads and neuron state traffic
   * - Lemaire
     - ``estimate_lemaire_energy``
     - Inference arithmetic, addressing, FIFO and SRAM accesses per layer
   * - NeuroMC
     - ``estimate_neuromc_runtime_energy``
     - Forward, backward and optimizer operations under a fixed hardware mapping
   * - SpikeSim dense
     - ``estimate_spikesim_energy``
     - Conv2d inference using the authors' processing element cycle formula
   * - SpikeSim event
     - Same function with ``config=SpikeSimEnergyConfig(activity_mode="event")``
     - Conv2d inference using SpikingJelly's tile activity model

When comparing two networks, hold the step count, batch size, precision and
execution mode fixed. For estimators that distinguish spikes from dense inputs,
a single non-binary value in a batch can make the whole projection count as dense.

Each report's ``model_info`` gives the model ID, sources, process node,
precision and scope. The primary sources section explains ``fidelity``.
Compare energy estimates under the same model, execution stages and cost
settings. Report input type and sparsity. The cost settings are in
``config`` or, for NeuroMC, ``memory_config``.

Simple Runtime Energy
---------------------

``estimate_simple_energy`` runs one forward pass. Its energy estimate is
``MAC * E_MAC + AC * E_AC + bytes * E_memory``.

* Binary inputs read weights along active connections. Other inputs use the
  full fanout. Each persistent neuron tensor incurs one read and write per step.
* The estimate treats input currents and output spikes as on-chip signals.
  It excludes FIFOs, addressing, routing, cache reuse and hardware mapping.
* ``SynOps`` is a subset of AC and contributes no extra energy.
* The FP32 defaults are 4.6 pJ per MAC and 0.9 pJ per AC. STEP Table 9
  gives 3.12 pJ/bit for a 16 MB cache, equivalent to 24.96 pJ/byte.
  FP16 and INT8 presets change only the arithmetic prices. Runtime dtype
  determines the byte count.

Simple coverage and strict mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For the same operands, a module and a direct ``F.linear`` or ``F.conv2d`` call
incur the same logical reads. Take an FP32 ``nn.Linear(2, 3)`` with bias
and all weights set to 0.5. The input ``[[1., 0.]]`` triggers three synaptic
additions and reads 12 bytes of weights and 12 bytes of bias.

Append an IF or LIF layer. Simple counts 12 bytes read and 12 bytes written
per step for the three voltages. Charge, leak, firing and reset contribute
no network MACs, ACs or SynOps. The total is 3 ACs, 0 MACs and 48 bytes.
At the default prices this costs ``3 × 0.9 + 48 × 24.96 = 1200.78 pJ``.

If PyTorch adds the bias in a separate operation, Simple counts one extra
AC per output element. Both fused and separate additions read the bias
once per output element.

A neuron's forward hooks run in its scope, so ``out + 0.25`` in a hook
adds no network ACs. To count a residual addition, perform it after the
neuron returns. Linear and convolution calls in the neuron or its hooks
still count as projections. A bare matrix product may update state, so
the counter does not infer a linear layer from it.

Standalone multiplication, division, comparisons, ReLU, casts and sampling
by ``PoissonEncoder`` can cost zero without a warning. If the multiplier
is a model parameter or a view sharing its storage, such as
``self.scale.view(1, -1)``, a missing parameter read still triggers a warning.
Simple also flags unknown operators that may hide accumulations. By default
the estimate keeps known costs and ``report.warnings`` lists gaps by scope,
operator and frequency.

An unfused BatchNorm can leave parameter and running-statistic reads
unaccounted for. If deployment folds BatchNorm into convolution, import
``fuse_conv_bn_eval_modules`` from ``spikingjelly.activation_based.functional.conv_bn_fusion``.
For an FX-traceable model, profile the network returned by
``fuse_conv_bn_eval_modules(model.eval())``.

With ``strict=True``, reading an incomplete report raises ``RuntimeError``.
Empty or interrupted profiles also fail. A context with only backward work
or tensor allocations outside the model counts as empty. An identity or
a supported layout change can cost zero. A failed report leaves state changes
from the forward pass in place.

A manual ``SimpleEnergyProfiler`` context includes forward work such as loss
construction and excludes backward operations and checkpoint replay. Direct functional
neuron transitions bypass state hooks. Coverage depends on the operations
PyTorch exposes under ``inference_mode()``, compilation, fusion, autocast
and weight transformations.

Lemaire Analytical Inference Energy
------------------------------------

``estimate_lemaire_energy`` applies the Lemaire equations to one forward
inference pass. It estimates arithmetic, addressing and memory costs without
simulating hardware cycles.

* Each layer's weights and bias determine its local parameter SRAM capacity
  for both module and functional projections. A separate bias add belongs to
  that layer. The model prices each layer's parameter, FIFO and potential
  accesses before summing energy.
* Operations and accesses use the paper's 32-bit precision regardless of the
  tensor dtype. Each SNN FIFO holds 1000 messages by default. Set
  ``snn_fifo_capacity_elements`` to change it.
* SpikingJelly assumes each step reuses the same buffer. With two samples
  and 128 potentials per sample, the buffer holds ``2 × 128 × 4 = 1024`` bytes.
  Eight steps still need 1024 bytes. Reads and writes add up over all eight.
* Set ``step_mode="m"`` for ``[T, B, ...]`` inputs. Plain tensors have no
  declared time axis. If a custom reshape mixes time, batch and position
  axes, use ``MultiStepContainer`` to run each step separately or
  ``SeqToANNContainer`` to fold time into the batch for stateless layers.
* Equation (1) charges one reset AC per output spike and one leakage MAC
  per LIF neuron per step. SpikingJelly applies this rule to convolutional
  and fully connected layers in the Lemaire model.
* Binary inputs use the SNN event formulas. Non-binary inputs use dense FNN
  formulas even when sparse. Spike fanout for grouped and depthwise
  convolutions uses output channels per group.
* The default ``strict=True`` rejects matrix products with unknown weight roles,
  transposed convolutions and ``BaseNode`` types outside the paper's IF/LIF
  model. Setting it to ``False`` warns and omits unsupported costs.

NeuroMC Runtime Energy
-----------------------

``estimate_neuromc_runtime_energy`` records executed operations and estimates
forward (FE), input-gradient (BE) and weight-gradient (WE) costs separately.
Unused branches contribute nothing.

For Conv1d, Conv2d, Linear and BatchNorm, module and functional calls use the same ATen
trace. Each call contributes once, even if several calls share weights and
shapes. Convolution backward uses the requested gradients. For matrix products,
the profiler matches the observed products to the input and weight gradients
returned by the corresponding autograd node. Checkpoint replay supplies
gradient metadata without adding a second forward charge.

When reading per-operation results, use ``aten.convolution.default`` and
``aten.convolution_backward.default`` for convolutions. Linear operations appear
as ``aten.mm.default``, ``aten.addmm.default`` or ``aten.bmm.default``.
Under ``torch.inference_mode()`` PyTorch can dispatch ``aten.conv1d``,
``aten.conv2d`` or ``aten.linear`` directly. The report uses the dispatched name.
In ``mapping_summary``, use ``phase`` and ``core_type`` to distinguish forward,
input gradients and weight gradients. These entries have ``source="trace"``
and ``T=1``. For a convolution over four steps of two samples, ``B=8``.
For a matrix product, ``B`` counts all rows across the batch. BatchNorm keeps
the names ``bn.forward`` and ``bn.backward`` with ``source="trace"``.
Multi-step BatchNorm keeps its time dimension for per-step statistics.

For neurons registered in the model, ``node(x)`` and ``node.functional_forward(...)``
each produce one ``soma.forward`` entry (``source="trace"``). A loss can use the spikes,
the final voltage or the recorded voltage sequence. Each backward pass
charges ``soma.backward`` (``source="module"``) once per call, even when
the loss uses several of these tensors. If ``torch.autograd.grad(loss, spike)``
stops at the output spike, the soma backward node never runs and adds no cost.

For reports with model ID ``neuromc_712c66_runtime_v3``, use these assumptions.

* IF, LIF and their Simple variants use the simulator's LIF soma and gradient
  formulas for binary spikes. Surrogate gradient instructions carry no extra
  charge. Calling ``LIAFNode``, ``ILIFNode``, ``ParametricLIFNode`` or a neuron
  configured with ``spiking=False`` raises an error.
* For stride two, the authors'
  `FPGA driver <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/software_toolchain/src/fpga_driver/many_core/snn_eng_compute.c#L101-L111>`_
  interleaves gradient rows and columns. When a convolution maps 56×56 inputs
  to 28×28 outputs, both gradient stages use a 56×56 grid. SpikingJelly
  extrapolates to larger strides using the input size on each strided axis.
* Multi-step BatchNorm and BatchNorm inside ``SeqToANNContainer`` keep the
  step count. Unfused BatchNorm uses the simulator's full formula in
  training and evaluation.
* Adam and AdamW share the
  `update formula <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L999-L1002>`_.
  Each scalar with a gradient costs four additions, eleven multiplications
  and one square root regardless of tensor shape. SGD uses SpikingJelly's
  estimate. Recompute older reports before comparing versions.

SpikingJelly estimates memory traffic from tensor shapes and the data flow
of a 16×16 array. Forward and input-gradient computations reuse resident
weights. Weight gradients accumulate in the array. Each SRAM bank and
register uses the read and write prices in the
`simulator's hardware configuration <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L305-L382>`_.
For example, reading sixteen 16-bit membrane potentials costs 92.68 pJ,
the price of one 256-bit read. Smaller transfers cost proportionally less.
The default estimate excludes DRAM and network-on-chip energy.
``technology_nm=32`` describes the simulator's memory configuration.
The paper evaluates RTL at 28 nm.

The convenience function always runs forward. Adding
``target`` and ``loss_fn`` runs backward; adding ``optimizer`` also estimates
the optimizer stage. Constructing the loss adds no forward cost. The profiler
retains matrix product and BatchNorm metadata from the loss for backward. Use
:class:`NeuroMCEnergyProfiler <spikingjelly.activation_based.op_counter.neuromc.core.NeuroMCEnergyProfiler>`
for manual stages.

Its main limits are:

* unsupported energy-bearing operators reject totals;
* manual profiling passes mapping semantics explicitly with
  ``stage(name, phase=..., reuse_weights=..., batch_norm_backward=...)``; a stage
  name reused in one context must keep the same options;
* the convenience function clears existing gradients but does not call
  ``optimizer.step()`` or update parameters;
* transposed and 3D convolutions are unsupported. The profiler rejects matrix
  gradients it cannot associate with a profiled forward call;
* repeated Conv, Linear and BatchNorm calls support selective backward.
  BatchNorm gradients use the input precision and dimensions of their own
  forward, even on a retained graph. Matrix and BatchNorm gradients whose
  forward ran outside the profile or under ``suspend()`` invalidate the report;
* ``create_graph=True`` still counts first-order gradients. If checkpoint
  replay and gradients cannot be distinguished, or a profiled backward is
  interrupted, ``get_report()`` raises ``ValueError``. If you catch an error
  before any ATen operation runs, let it propagate out of the backward stage
  so the profiler can detect it. Rebind the
  model and enter a fresh profiling context to measure a retry;
* results come from a hardware model, not measurements from a real chip.

SpikeSim Runtime Energy
-----------------------

``estimate_spikesim_energy`` counts ``nn.Conv2d`` and ``F.conv2d`` inference
stages with gradients disabled. Put the model in ``eval`` mode. Functional
calls in the same scope accumulate by kernel shape, stride, padding, dilation
and spatial input size. Repeated calls to the same ``nn.Conv2d`` layer still
require consistent input and output shapes.

With ``SpikeSimEnergyProfiler``, read
``profiler.counter.get_total()["dense_pe_cycle_count"]`` for PE cycles and
``profiler.counter.get_stage_stats()`` for per-tile row counts.

* With the default ``activity_mode="dense"``, each processing element cycle
  already includes neuron energy. Input zeros do not reduce the cycle count.
  The authors' script assumes square kernels and outputs. SpikingJelly uses
  the actual areas for rectangular shapes.
* ``activity_mode="event"`` uses the same hardware coefficients. For binary
  inputs, SpikingJelly counts active input patches per tile, crossbar rows
  and output tile sites. Other inputs use dense counts.
* The model excludes grouped and transposed convolutions. With the default
  ``strict=True``, an unsupported stage or an empty report raises an error.
* With ``require_if_lif_neurons=True`` (the default), SpikeSim checks
  ``node(x)`` and ``node.functional_forward(...)`` on the profiling thread.
  Raw tensor operations alone do not identify a neuron type.

Select event mode through the configuration object. This example prices
only the convolution stage. A partial input tile shares the array cost
across its populated channels.

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import op_counter

    model = nn.Conv2d(3, 8, 3, bias=False).eval()
    x = torch.zeros(1, 3, 5, 5)
    x[0, 0, 2, 2] = 1
    config = op_counter.SpikeSimEnergyConfig(activity_mode="event")
    report = op_counter.estimate_spikesim_energy(model, x, config=config)
    print(report.breakdown_pj)

Validation and Sources
++++++++++++++++++++++

Primary Sources
---------------

* Simple Energy (``spikingjelly-defined``) assumes one state read and write per step.
  `Horowitz, ISSCC 2014 <https://doi.org/10.1109/ISSCC.2014.6757323>`_ gives FP32 multiply and add costs
  in Fig. 1.1.9. `Shen et al., NeurIPS 2025 <https://doi.org/10.52202/085713-5334>`_ give the
  default prices in `STEP Table 9 <https://proceedings.neurips.cc/paper_files/paper/2025/file/e9fece10c0f4ffdcf015ab676f370fbd-Paper-Datasets_and_Benchmarks_Track.pdf#page=9>`_.
* Lemaire (``paper``) follows
  `Lemaire et al., ICONIP 2022, published 2023 <https://doi.org/10.1007/978-3-031-30105-6_48>`_.
  The fully connected equation (2) in `preprint v1 <https://arxiv.org/pdf/2210.13107v1#page=3>`_
  has an extra ``N_in`` factor and omits the reset term. SpikingJelly
  multiplies the observed input spike count by ``N_out`` and uses the
  reset rule from equation (1).
* NeuroMC (``source-aligned``) uses
  `Li et al., Nature Communications 2026 <https://doi.org/10.1038/s41467-026-70586-x>`_ and the authors'
  `soma costs <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L942-L956>`_ and
  `memory configuration <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L10-L26>`_ at ``712c66f``.
  SpikingJelly maps the operations at runtime.
* SpikeSim dense (``reference-code``) uses the
  `compute_energy function at c2627bc <https://github.com/Intelligent-Computing-Lab-Panda/SpikeSim/blob/c2627bc091a47bdcb630ca6207eaf44a00bd1da4/SNN_train_infer_quantization_ela/ela_spikesim.py#L38-L70>`_
  from `Moitra et al., IEEE TCAD 2023 <https://doi.org/10.1109/TCAD.2023.3274918>`_.
* SpikeSim event (``spikingjelly-defined``) uses the same coefficients.
  SpikingJelly defines the `tile activity formula <https://github.com/fangwei123456/spikingjelly/blob/5314fc91e33876a8513cb53acfd1c8a832b66b62/spikingjelly/activation_based/op_counter/spikesim/formulas.py#L75-L123>`_.

`NeuroBench (Yik et al., Nature Communications 2025) <https://doi.org/10.1038/s41467-025-56739-4>`_
separates synaptic operations from neuron updates. SpikingJelly's network
ACs also include residual additions and average pooling.

Source-Model Conformance
------------------------

The benchmark reconstructs Lemaire reference values from the equations
and uses the pinned author code for SpikeSim dense and NeuroMC.
These comparisons test agreement with the source models. They do not
measure hardware energy.

Relative error is ``abs(E_SJ / E_origin - 1)``. The raw P90 factor is the
90th percentile of ``max(E_SJ / E_origin, E_origin / E_SJ)``. A factor
of 1 means the estimates agree at that percentile.

.. list-table:: Archived comparisons (1,290 cases)
   :header-rows: 1

   * - Model
     - Cases
     - Unequal pairs in the CSV
     - Max relative error
     - Raw P90 factor
   * - Lemaire
     - 288
     - 24
     - 0.297%
     - 1.000000x
   * - SpikeSim dense
     - 216
     - 0
     - 0%
     - 1.000000x
   * - NeuroMC
     - 786
     - 524
     - 0.149%
     - 1.000408x

* Both Lemaire calculations use observed input spikes for fully connected
  layers. Only the runtime estimate charges for resets in those layers.
  This accounts for the 24 cases with output spikes.
* The archived NeuroMC results are from ``96af9648``. That revision
  underestimated forward energy and overestimated input-gradient energy.
  After correcting register and soma traffic, v3 matched the authors'
  simulator at ``712c66f`` within ``1e-12`` relative error in all 786 cases.

Kendall's tau-b compares pairwise order and Spearman's rho compares ranks.
Both, along with the 95% bootstrap bounds for tau-b and log-Pearson r,
round to 1.00 for each model. The
:download:`case-level CSV <../../_static/tutorials/op_counter/energy_model_validation.csv>`
lists the full values, versions and scale-adjusted P90 factors. The latter
remove the median log ratio before computing the percentile.

These cases do not independently validate NeuroMC BatchNorm or optimizer
costs, Simple Energy or SpikeSim event.

Single-step regression with random weights
------------------------------------------

Each configuration runs for one step on a random input. After the first
stage, 535 of 596 convolutions received only zeros. The first stage accounted
for 73.4% to 96.7% of Simple energy. This experiment compares network
configurations. The next one compares images on a single trained network.

The benchmark runs VGG-11/13/16/19 and SEW-ResNet-18/34/50 at image sizes
32, 40, 48 and 56. VGG omits BatchNorm and SEW-ResNet uses identity
normalization. For each of the 28 configurations, all five models use the
same captured Conv2d inputs. The totals cover only Conv2d + IF stages.
Spikformer is excluded because its attention and MLP mainly use Conv1d,
which SpikeSim does not support.

.. figure:: ../../_static/tutorials/op_counter/energy_model_cross_validation.png
   :alt: Correlation matrices for five energy models on VGG and SEW ResNet
   :align: center

   Simple Energy and Lemaire have the closest ranking (Kendall tau-b ``0.94``).
   NeuroMC has tau-b ``0.74`` with SpikeSim dense and ``0.63`` with SpikeSim
   event. These rankings depend on how each model treats memory, hardware
   mapping and activity. They give no measure of accuracy on hardware.

The figure also shows Spearman rho and log-Pearson ``r``. See the archived
:download:`cross-validation CSV <../../_static/tutorials/op_counter/energy_model_cross_validation.csv>`
for the estimates per configuration. Replaying with NeuroMC v3 changed the
28 totals by less than 0.021% each and preserved their order.

Running this command from the repository root overwrites both CSV files
above and the correlation figure.

.. code-block:: bash

    uv run python benchmark/energy_model_validation.py \
        --spikesim-root /path/to/SpikeSim \
        --neuromc-root /path/to/NeuroMC

The benchmark requires the SpikeSim and NeuroMC commits listed above.
It runs outside CI.

Multi-step inference after training on MNIST
---------------------------------------------

The network has three Conv2d + IF stages and a linear classifier. We trained
it on all 60,000
`MNIST training images <https://raw.githubusercontent.com/pytorch/vision/v0.27.0/torchvision/datasets/mnist.py>`_
for three epochs with four steps per image and seed 2026. Accuracy on all
10,000 test images was 97.29%, 97.44% and 97.36% at two, four and eight steps.

For energy estimates we used the same
:download:`trained weights <../../_static/tutorials/op_counter/mnist_if.npz>`
and the first ten test images of each digit in dataset order. Each sequence
repeats one image scaled by 1/255. Voltage persists between steps and resets
between images. All five estimators replay the same three Conv2d + IF stages.
The classifier is excluded. At four steps the mean firing rates were
17.33%, 19.17% and 30.53% in layer order.

.. csv-table:: Mean energy per four-step sequence (µJ)
   :header: Model, All, Without first, Gap, First share, τ, τ without first

   Simple, 21.419, 13.645, 0, 36.3%, 1.0000, 1.0000
   Lemaire, 4.348, 3.824, 17.071, 12.1%, 0.9496, 0.9500
   NeuroMC, 2.539, 1.365, 18.880, 46.2%, —, —
   SpikeSim dense, 0.974, 0.325, 20.445, 66.7%, —, —
   SpikeSim event, 0.885, 0.235, 20.534, 73.4%, 0.7681, 0.7681

“Without first” subtracts the first stage's cost and keeps its output spikes.
The first-stage share is the ratio of stage 1 energy to three-stage energy,
both summed over all 100 images. The gap is the mean absolute difference
from Simple in three-stage energy per image.
Kendall's tau-b (τ) compares image rankings against Simple at a fixed step
count. A dash (``NA`` in the CSV) means all images tied.

Simple and Lemaire rank images similarly, yet Simple's mean estimate is
4.9 times Lemaire's. The gap between the estimates does not measure error
against hardware.

The :download:`summary CSV <../../_static/tutorials/op_counter/energy_mnist_summary.csv>`
has 15 rows, one per estimator at 2, 4 and 8 steps. All 600 input sequences
to the last two stages contained spikes. We used commit ``cdc4f654``,
NeuroMC v3, PyTorch 2.12.0, CPU FP32 and batch size one.

.. code-block:: bash

    uv run python benchmark/energy_model_mnist.py --data-root ./data

The script downloads missing data and writes two files to
``benchmark/output/energy_mnist/``. The 15-row summary is in
``energy_mnist_summary.csv``. The 900 rows in ``energy_mnist.csv`` give input
nonzeros, output spike counts and energy in pJ for each image and stage.
Add ``--train`` to retrain. Use the archived weights for cross-version comparisons.
