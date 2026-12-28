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

多输入 TD 算子按参数顺序保存累计输入，最后保存 ``y_cum``。乘法算子使用
``(a_cum, b_cum, y_cum)``，注意力使用 ``(q_cum, k_cum, v_cum, y_cum)``。
恢复旧状态时需展开原来的输入元组。若尚未初始化，请重置后重新提取。

Multi-input TD operators store one accumulator per argument, then ``y_cum``.
Products use ``(a_cum, b_cum, y_cum)`` and attention uses
``(q_cum, k_cum, v_cum, y_cum)``. Unpack the input tuple in old snapshots.
For uninitialized states, reset the module and extract fresh states.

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

**TDMultiheadAttention**

* 多头注意力直接继承 ``MemoryModule``。按 ``TDModule`` 筛选算子时需单独包含它。
  ``functional.set_step_mode`` 只切换外层。外层按自己的模式调用各子层，
  不触发子层前向钩子。请对整个算子使用监控和梯度检查点。
* ``op`` 没有本地状态。``base.extract_memories(op)`` 先取 ``attention`` 的四项，
  再按 Q、K、V、输出的顺序取各投影层的 ``(x_cum, y_cum)``，共 12 项。
  用 ``op.attention.x_cum`` 读取分头后的累计输入。用 ``functional.reset_net(op)``
  重置所有子层，``op.reset()`` 不重置子层。
* ``op.functional_forward((q, k, v), states, attn_mask=mask)`` 返回
  ``((out, None), next_states)``。掩码按关键字传入。若 ``is_causal=True``，
  多头注意力忽略显式掩码。直接调用 ``TDScaledDotProductAttention`` 时，
  同时指定这两种掩码会抛出 ``ValueError``。

* MHA inherits directly from ``MemoryModule``. Include it explicitly in
  ``TDModule`` type checks. ``functional.set_step_mode`` switches only the parent.
  MHA runs its children in its own mode and bypasses their forward hooks.
  Attach monitors and checkpoints to the whole operator.
* MHA has no local state. ``base.extract_memories(op)`` returns the four
  ``attention`` states followed by ``(x_cum, y_cum)`` for each projection in
  Q, K, V and output order, 12 entries in total. Read the accumulated head
  inputs via ``op.attention.x_cum``. Use ``functional.reset_net(op)`` to reset
  all children. ``op.reset()`` leaves them unchanged.
* ``op.functional_forward((q, k, v), states, attn_mask=mask)`` returns
  ``((out, None), next_states)``. Pass masks by keyword. With ``is_causal=True``,
  MHA ignores an explicit mask. Passing both directly to
  ``TDScaledDotProductAttention`` raises ``ValueError``.

SpikeZIP 注意力 | SpikeZIP attention
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

重置后用 ``tuple(base.extract_memories(op))`` 获取初态，用 ``base.named_memories(op)``
查看每个位置对应的状态名。RoBERTa 注意力有 22 项状态，第一项是步数 ``t``。
只有 ``t == 0`` 时才加上 ``attention_mask``，后续分段会忽略新传入的掩码。
ViT 注意力在使用 softmax 时有 20 项状态，否则为 18 项。

TD 累计量使用张量或 ``None``。SpikeZIP 计数器使用 Python 整数。
每个 ST-BIF 神经元的 ``q`` 和 ``acc_q`` 必须同时为张量或同时为 ``None``。

``op.reset()`` 对 RoBERTa 只清零步数，对没有本地状态的 ViT 不起作用。
在独立序列之间，用 ``functional.reset_net(op)`` 重置整个注意力模块及其子层。

After reset, use ``tuple(base.extract_memories(op))`` for the initial state and
``base.named_memories(op)`` to inspect the names in order. RoBERTa attention
has 22 entries, starting with the step counter ``t``. Only the first step
(``t == 0``) adds ``attention_mask``. Subsequent chunks ignore any new mask.
ViT attention has 20 entries with softmax and 18 without it.

TD accumulators accept tensors or ``None``. SpikeZIP counters are Python
integers. Each ST-BIF neuron requires ``q`` and ``acc_q`` to be either both
tensors or both ``None``.

``op.reset()`` clears only the step counter in RoBERTa and has no effect
on ViT attention, which has no local state. Between independent sequences,
call ``functional.reset_net(op)`` to reset the attention module and its children.

算子参考 | Operator reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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
