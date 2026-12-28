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
* ``step_mode="s"`` consumes one differential
  timestep, updates cumulative memory, and returns one differential output.
* ``step_mode="m"`` consumes a time sequence
  whose first dimension is time, uses vectorized cumulative-sum /
  temporal-difference execution where implemented, and leaves the final memory.
* Call ``functional.reset_net(op)`` before starting an independent sequence.

Use ``functional.set_step_mode(op, mode)`` followed by ``op(...)`` for TD layers
and composite attention. Use ``ann_forward`` to compare a TD module with its
source PyTorch module at a single non-temporal input.

``TDMultiheadAttention`` 只按整层的 ``step_mode`` 执行。模式切换停在该层，
内部投影和注意力的模块钩子不会触发。请对整层使用监控和梯度检查点。
``functional.reset_net``、``functional.detach_net`` 和 ``base.extract_memories``
仍会访问所有子层。

``TDMultiheadAttention`` selects the step mode for the whole operation. Mode
changes stop at the MHA. Internal steps bypass child module hooks, so apply
monitors and gradient checkpointing to the whole MHA. ``functional.reset_net``,
``functional.detach_net`` and ``base.extract_memories`` still visit all children.

``TDMultiheadAttention`` 直接继承 ``MemoryModule``。旧代码若按 ``TDModule``
筛选算子，需单独包含 ``TDMultiheadAttention``。用 ``op.attention.x_cum``
读取投影后各个头的累计输入。``op.functional_forward((q, k, v), states)``
接收 12 个状态，返回
``((out, None), next_states)``。``op.reset()`` 不清空子层，请用
``functional.reset_net(op)`` 重置整个算子。

``TDMultiheadAttention`` inherits directly from ``MemoryModule``. If you
filter operators by ``TDModule``, include ``TDMultiheadAttention`` explicitly.
Read the accumulated inputs of the projected heads from ``op.attention.x_cum``.
``op.functional_forward((q, k, v), states)`` takes 12 states and returns
``((out, None), next_states)``. Use ``functional.reset_net(op)`` to reset
the entire operator. A local ``op.reset()`` leaves the children unchanged.

TD 累计量只能使用张量或 ``None``。SpikeZIP 计数器使用 Python 整数。
每个 ST-BIF 神经元的 ``q`` 和 ``acc_q`` 必须同时为张量或同时为 ``None``。

TD accumulators accept tensors or ``None``. SpikeZIP counters are Python
integers. Each ST-BIF neuron requires ``q`` and ``acc_q`` to be either both
tensors or both ``None``.

SpikeZIP 注意力的 ``reset()`` 仅清除本地状态。RoBERTa 只清零步数，
ViT 注意力没有本地状态。独立序列之间用 ``functional.reset_net(op)`` 重置子层。

On SpikeZIP attention blocks, ``reset()`` clears only the RoBERTa step
counter. ViT attention has no local state. Use ``functional.reset_net(op)``
between independent sequences to reset all children.

多输入 TD 算子按实参顺序分别保存累计输入，最后保存 ``y_cum``。乘法算子的
本地状态为 ``(a_cum, b_cum, y_cum)``，注意力算子为
``(q_cum, k_cum, v_cum, y_cum)``。多头注意力的本地状态为空，
``op.attention`` 保存投影并分头后的 Q/K/V，``op.attention.x_cum`` 可读取它们。
``base.extract_memories`` 还会在其后依次提取 Q、K、V 和输出投影各自的
``(x_cum, y_cum)``。恢复旧的显式状态时，展开原来的输入元组。若尚未初始化，
请从重置后的模块重新提取状态。

Multi-input TD operators store one cumulative tensor per input in argument
order, followed by ``y_cum``. Products use ``(a_cum, b_cum, y_cum)``. Attention
uses ``(q_cum, k_cum, v_cum, y_cum)``. In multi-head attention, ``op.attention`` stores
projected Q/K/V split into heads. Read them via ``op.attention.x_cum``.
For this operator, ``base.extract_memories`` also appends
the ``(x_cum, y_cum)`` pair for each projection in Q, K, V and output order.
To restore an old explicit state, unpack the input tuple.
For uninitialized states, extract fresh values from the reset module.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import base
   from spikingjelly.activation_based.ann2snn.operators import SNNElementWiseProduct

   op = SNNElementWiseProduct(step_mode="s")
   a, b = torch.tensor([2.0]), torch.tensor([3.0])
   old_state = [(a, b), a * b]
   base.load_memories(op, [*old_state[0], *old_state[1:]])
   assert op.x_cum[0] is a and op.x_cum[1] is b
   delta = op(torch.ones_like(a), torch.ones_like(b))
   torch.testing.assert_close(delta, (a + 1) * (b + 1) - a * b)

自定义多输入 ``TDModule`` 子类现在必须声明 ``input_memory_names``。
仅实现 ``ann_forward`` 会沿用单输入默认值 ``("x_cum",)``。
按位置输入顺序指定名称，直接读取对应的累计状态。构造时最后注册 ``y_cum``。

Custom multi-input ``TDModule`` subclasses must now declare ``input_memory_names``.
Implementing only ``ann_forward`` retains the single-input default ``("x_cum",)``.
Name the accumulators in positional input order and read them by name.
Construction registers ``y_cum`` last.

.. code-block:: python

   import torch
   from spikingjelly.activation_based.ann2snn.operators import TDModule

   class Product(TDModule):
       input_memory_names = ("a_cum", "b_cum")

       def ann_forward(self, a, b):
           return a * b

   op = Product()
   assert tuple(dict(op.named_memories())) == ("a_cum", "b_cum", "y_cum")
   y = op(torch.tensor([2.0, 3.0]), torch.tensor([5.0, 7.0]))
   torch.testing.assert_close(y, torch.tensor([10.0, 50.0]))

.. py:property:: SNNMatrixOperator.x_cum
                 SNNElementWiseProduct.x_cum
                 TDScaledDotProductAttention.x_cum
   :module: spikingjelly.activation_based.ann2snn.operators

   只读属性。初始化前或重置后为 ``None``，初始化后按输入顺序返回累计张量的元组。

   This read-only property is ``None`` before initialization or after reset.
   Once initialized, it returns a tuple of cumulative tensors in input order.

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
