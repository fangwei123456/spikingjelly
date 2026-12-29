Upgrade to SpikingJelly 2
=======================================

Author: `fangwei123456 <https://github.com/fangwei123456>`_

中文版： :doc:`../cn/migrate_from_legacy`

Check the section for your installed version before upgrading. Minor versions may
require migration; pin ``spikingjelly>=2.0,<2.1`` to retain the 2.0 interfaces.

Migrating 2.1.0 online learning models
-------------------------------------------

* Replace ``layer.OTTTSequential`` with ``nn.Sequential`` and combine
  ``projection, neuron.OTTTLIFNode(...)`` into ``layer.OTTTProjLIF(projection, ...)``.
  For a standalone neuron, use ``neuron.SLTTLIFNode(decay_input=False, v_reset=None)``
  to retain the old default dynamics. Remove ``GradwithTrace``, ``ReplaceforGrad``,
  ``SpikeTraceOp`` and list unpacking.
* Each projection owns its input trace. The first layer can trace real inputs.
  An ordinary readout no longer receives traces. BN and random layers run once per
  step, so training results can change. Place training BN after a pair or use SLTT
  where you need to retain Conv → BN → LIF.
* Replace ``fptt_online_training_init_w_ra`` and ``fptt_online_training`` with
  :ref:`FPTTRegularizer <fptt-loop>`. Run the main update and auxiliary replay
  in your training loop.
* Replace ``ottt_online_training`` with a :ref:`training loop <online-learning-loop>`.
  Call ``backward()`` and ``functional.detach_net(model)`` each step. Update every step
  for the former ``online=True`` or once per sequence for ``online=False``.
  Reset the model between independent sequences.
* Omit ``spiking_neuron=neuron.OTTTLIFNode`` for legacy OTTT VGGs. Access weights via
  ``model.features[0].projection.weight``. See :ref:`online-learning-vgg-weights`.

2.0.0 to 2.1.0: neuron interfaces
-------------------------------------------

``BaseNode`` subclasses implement single-step and multi-step dynamics
independently. Overriding a single step does not change sequence execution,
even with ``store_v_seq=True``. To share a sequence implementation between
ordinary and explicit calls, implement ``_multi_step(inputs, states,
store_v_seq, **kwargs)``. Move sequence logic from ``multi_step_functional_forward``
there, or override both sequence entry points. Return final states in
registration order and leave the input states and live memories unchanged.
The base class commits the result for ordinary calls. A direct subclass with
no sequence implementation raises on multi-step calls.

Use the Simple family to run ``single_step_forward`` at every step of an
ordinary sequence. If you change that method or the charge, fire or reset
equations, implement the same dynamics in ``single_step_functional_forward``.
Explicit sequences use this method at every step. See :doc:`neuron`.

The functional API adds ``liaf_multi_step``, ``raf_multi_step``, ``klif_multi_step``,
``cuba_lif_multi_step``, ``clif_multi_step``, ``ternary_if_multi_step`` and
``ternary_lif_multi_step``. Check each function's state and trajectory returns.

Other required migrations from 2.0.0:

* ST-BIF functions return ``(out, q, acc_q)`` instead of four values; explicit
  module state is ``(q, acc_q)``. Replace ``cur_output`` access with returned
  outputs, which are scaled by ``q_threshold``. Rebuild native extensions and
  regenerate compiled/exported graphs.
* Delete ``invalidate_reset_cache`` imports and calls. ``reset_net`` traverses the
  current model; recollect any caller-owned reset snapshot after structural changes.
* For nested modules, replace local state tuples with
  ``tuple(base.extract_memories(module))`` after ``functional.reset_net(module)``.
  Use ``functional.detach_net(module)`` to truncate the whole subtree.
  See :doc:`../../APIs/spikingjelly.activation_based.base` for the state order.
* DropConnect starts with one empty weight mask and, with bias, one empty bias
  mask. Activation states follow the masks. For example, ``activation=neuron.IFNode()``
  with bias starts at ``(None, None, 0.0)``. Customize invariant boolean masks
  through ``_sample_masks``. The parameter keys in ``state_dict`` are unchanged.
* ``DropConnectLinear.reset()`` clears only the masks and preserves the
  activation state. Local resets on TD MHA and SpikeZIP attention also
  preserve child states. Use ``functional.reset_net(op)`` between independent
  sequences.
* Reset neurons before changing input shape, or supply matching explicit states.
  Materialized state shape mismatches now raise instead of silently resetting.
* Replace non-spiking decoder spellings ``last_mem`` and ``last-me`` with
  ``last-mem``; unsupported values now raise at construction.

For older interfaces, use the table below and check arguments, returns and
checkpoint keys against the linked APIs.

2.0: automatic execution and interface migration
------------------------------------------------

.. list-table:: Previous usage and current usage
    :header-rows: 1
    :widths: 40 60

    * - Previous usage
      - Current usage
    * - Neuron ``backend=`` or assignment to ``.backend``
      - Remove configuration; move modules and inputs to the same device
    * - ``functional.set_backend`` or ``supported_backends``
      - Remove calls; use ``functional.neuron_implementation`` for diagnostics
    * - Backend-specific functional functions
      - Use public ``if_step``, ``lif_step`` or ``*_multi_step``; check arguments/results
    * - Private imports from ``cuda_kernel/`` or ``triton_kernel/``
      - Use public neuron, functional or precision APIs, not ``spikingjelly._ops``
    * - Experimental IF/LIF/PLIF classes
      - Use ``IFNode``, ``LIFNode`` and ``ParametricLIFNode``
    * - Auto CUDA and retired code/inference-graph generators
      - Use ``FlexSN`` for custom dynamics; stop maintaining generated legacy kernels
    * - ``FlexSNKernel`` or ``FlexSN.kernel``
      - Pass explicit states to ``FlexSN.functional_forward``. Omit ``static_inputs`` to use the registered tensors.
    * - ``SpikeLinear``, ``SpikeConv*``, ``spike_linear`` or ``spike_conv*``
      - Ordinary Linear/Conv plus memopt; retained fused/packed/sparse projections for specific algorithms
    * - CuPy dependencies and ``cupy11``/``cupy12`` extras
      - Remove them; install Triton or build optional native CUDA extensions
    * - ``STBIFNeuron``
      - ``STBIFNode``
    * - Positional ``tau`` and ``detach_reset`` of Spikformer
      - Pass them as keyword arguments
    * - ``cuda_threads``, ``cuda_compiler_options``, ``cuda_compiler_backend``,
        ``save_spike_as_bool_in_neuron_kernel``, ``save_bool_spike_level`` and
        the matching ``SJ_*`` variables
      - Delete them
    * - ``MSTDPLearner(..., batch_size=...)``
      - Delete ``batch_size``; call ``reset()`` before the batch size changes
    * - Old STDP example paths
      - Use
        ``spikingjelly.activation_based.examples.plasticity.{stdp_trace,mstdp,mstdpet,stdp_mnist}``
    * - Tempotron ``T``/``ret_type``, dense-spike forward, ``mse_loss`` and the
        checkpoint key ``model.summation_layer.weight``
      - Use ``duration``. ``forward(spike_times, input_indices, batch_offsets)``
        returns ``(v_max, t_peak, t_spike)``. Write the loss yourself. The
        checkpoint key is ``weight``
    * - ``GaussianTuning.encode``
      - ``forward``; the checkpoint buffers are ``mu`` and ``sigma2``
    * - Inference artifacts of schema v1
      - Re-export them; loaders accept schema v2 only

Old code (cannot run with the current version):

.. code-block:: text

    neuron.LIFNode(step_mode="m", backend="cupy")
    functional.set_backend(net, "triton")

Current standalone example:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import neuron, functional

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    node = neuron.LIFNode(step_mode="m").to(device)
    x = torch.rand(4, 2, 8, device=device, requires_grad=True)
    node(x).sum().backward()
    functional.reset_net(node)

IF/LIF/PLIF sequence functional interfaces take explicit initial state and return spikes,
final state and an optional trace. For example:

.. code-block:: python

    spikes, v_final, v_seq = functional.lif_multi_step(
        x, torch.zeros_like(x[0]), tau=2.0, store_v_seq=True
    )

Single-step ``lif_step`` returns ``(spike, v_next)``; ``lif_multi_step`` returns
three values. Check arguments and return values in :doc:`./neuron` and the
public API when migrating a function name.

Normal usage does not require selecting an implementation. See :doc:`./triton_backend` for installation and diagnostics, :doc:`./precision` for precision policies, :doc:`./flexsn` for custom dynamics, and :doc:`./memopt` for memory optimization and projections.

Migration is manual. Whole-module pickles or checkpoints saved by an older version may not load directly. Prefer trusted ``state_dict`` files, then check their keys and shapes against the current model definition.

Package rename
-------------------------------------------
The old ``clock_driven`` package maps to ``activation_based``, and ``event_driven`` maps to ``timing_based``. This rename shipped in 0.0.0.0.14; see the `0.0.0.0.14 documentation <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/#index-en>`_ for migration examples.
