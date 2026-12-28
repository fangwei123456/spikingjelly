Containers
++++++++++

SpikingJelly 的 **容器** 封装了常见的网络结构，并支持单步（s）和多步（m）步进模式。
容器在构造时检查内部单步模块的模式。检查会穿过普通组合模块，
在自行调度时间步的模块处停止。请先用 ``functional.set_step_mode(block, "s")``
配置被包装的模块。循环容器的自定义回调不得原地修改输入。有状态的子模块需提供
显式转移。普通单输入、单输出的 ``nn.Sequential`` 按注册顺序执行。
仅支持多步的模块不能用于单步位置，即使中间隔着普通模块。
需要切换模式时可使用 ``StepModeContainer``。循环容器和 ``DropConnectLinear``
的显式前向只接受一个输入张量，不向子层转发额外关键字参数。
要求不同步进模式的路径应使用不同的模块实例。

欲获取更多详细信息，请参阅 :doc:`../tutorials/cn/container` 。

----

SpikingJelly's **containers** wrap common network architectures and support both single-step (s) and multi-step (m) step modes.
Containers check the mode of their single-step children at construction.
The check descends through ordinary blocks and stops at modules that schedule
their own children. Configure the wrapped block first with
``functional.set_step_mode(block, "s")``. Use separate instances where paths
require different modes. Custom recurrent callbacks must leave inputs unchanged.
Stateful children need explicit transitions. Ordinary single-input, single-output
``nn.Sequential`` blocks execute in registration order.
A single-step slot rejects a multi-step-only module even inside an ordinary
block. Use ``StepModeContainer`` when the wrapper must switch modes.
Native recurrent and ``DropConnectLinear`` calls take one input tensor and
reject extra keyword arguments.

For more information, refer to :doc:`../tutorials/en/container` .

.. automodule:: spikingjelly.activation_based.layer.container
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr

循环反馈 | Recurrent feedback
-----------------------------

``ElementWiseRecurrentContainer`` 和 ``LinearRecurrentContainer`` 共用以下方法。

``ElementWiseRecurrentContainer`` and ``LinearRecurrentContainer`` share this method.

.. automethod:: spikingjelly.activation_based.layer.container.LinearRecurrentContainer.materialize_states
