Containers
++++++++++

SpikingJelly 的 **容器** 封装了常见的网络结构，并支持单步（s）和多步（m）步进模式。
容器在构造时检查内部单步模块的模式。检查会穿过普通组合模块，
在自行调度时间步的模块处停止。请先用 ``functional.set_step_mode(block, "s")``
配置被包装的模块。要求不同步进模式的路径应使用不同的模块实例。

欲获取更多详细信息，请参阅 :doc:`../tutorials/cn/container` 。

----

SpikingJelly's **containers** wrap common network architectures and support both single-step (s) and multi-step (m) step modes.
Containers check the mode of their single-step children at construction.
The check descends through ordinary blocks and stops at modules that schedule
their own children. Configure the wrapped block first with
``functional.set_step_mode(block, "s")``. Use separate instances where paths
require different modes.

For more information, refer to :doc:`../tutorials/en/container` .

.. automodule:: spikingjelly.activation_based.layer.container
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr
