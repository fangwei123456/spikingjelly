spikingjelly.activation_based.op_counter package
=====================================================

Quick Start
+++++++++++

Count one real execution with one or more counters:

.. code-block:: python

   from spikingjelly.activation_based import op_counter

   counter = op_counter.FlopCounter()
   with op_counter.DispatchCounterMode([counter]):
       model(x)
   print(counter.get_total())

Use the basic counters for runtime counts. Use an energy estimator when you
need a specific cost model; the estimators are not interchangeable.

Use ``DispatchCounterMode`` for ATen rules, ``FunctionCounterMode`` for custom
``torch.*`` rules, and ``ModuleCounterMode`` for module forward/backward rules.

.. _op-counter-named-metrics:

Named counts
++++++++++++

To count both the elements and the size of a ReLU output, declare
``metric_names`` on a ``BaseCounter`` or ``ModuleCounter`` subclass.
Return a dictionary even if you declare just one metric. Omitted keys add zero.
Read ``get_total()`` for global totals, ``get_total(scope)`` for one module or
``get_counts()[scope][op]`` for one operator in that module.

The same interface applies to ``NeuronStateCounter``,
``NeuromorphicMemoryAccessCounter`` and ``SpikeSimCounter``. For state metrics
and projections, replace ``metric_records`` and ``projection_records`` with
``get_metric_counts()`` and ``get_projection_counts()``. For SpikeSim stages,
use ``get_stage_stats()`` and ``get_stage_metadata()``.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import op_counter


   class OutputStats(op_counter.BaseCounter):
       metric_names = ("elements", "output_kib")


   counter = OutputStats()
   counter.rules[torch.relu] = lambda args, kwargs, out: {
       "elements": out.numel(),
       "output_kib": out.nbytes / 1024,
   }
   x = torch.ones(128, dtype=torch.float32)
   with op_counter.FunctionCounterMode([counter]):
       torch.relu(x)
   assert counter.get_total() == {"elements": 128, "output_kib": 0.5}

Base Classes and Context Managers
++++++++++++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.base
   :members:
   :undoc-members:
   :show-inheritance:

FLOP Counter
++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.flop
   :members:
   :undoc-members:
   :show-inheritance:

Memory Access Counter
++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.memory_access
   :members:
   :undoc-members:
   :show-inheritance:

MAC / AC / SynOp Counters
++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.mac
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: spikingjelly.activation_based.op_counter.ac
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: spikingjelly.activation_based.op_counter.synop
   :members:
   :undoc-members:
   :show-inheritance:

Neuromorphic Memory Counter
++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.neuromorphic_memory_access
   :members:
   :undoc-members:
   :show-inheritance:

Simple Runtime Energy Estimator
+++++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.simple_energy
   :members:
   :undoc-members:
   :show-inheritance:

Analytical and Runtime Energy Modules
++++++++++++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.neuron_state
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: spikingjelly.activation_based.op_counter.analytical_energy
   :members:
   :undoc-members:
   :show-inheritance:

NeuroMC Energy Profiler
+++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.neuromc.core
   :members:
   :undoc-members:
   :show-inheritance:

SpikeSim Runtime Energy Profiler
++++++++++++++++++++++++++++++++++++++

.. automodule:: spikingjelly.activation_based.op_counter.spikesim
   :members:
   :undoc-members:
   :show-inheritance:
