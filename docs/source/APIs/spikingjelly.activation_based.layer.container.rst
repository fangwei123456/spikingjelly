Containers
++++++++++

要让单步模块处理一段序列，可以用 ``MultiStepContainer`` 逐步调用它。
若要在单步和多步之间切换，请改用 ``StepModeContainer`` 包装原来的单步模块。
调用 ``functional.set_step_mode(container, "m")`` 时，容器切换到多步模式，
内部模块仍按单步处理输入。

构造容器前，用 ``functional.set_step_mode(block, "s")`` 将要包装的模块
设为单步模式。容器也会检查普通 ``nn.Sequential`` 中的模块。
如果某一层设置了 ``set_step_mode_visits_children = False``，容器只检查这一层的模式，
不再检查它的子模块。需要以不同模式运行的分支应使用各自的模块实例。

循环容器和 ``DropConnectLinear`` 的显式前向只接受一个输入张量，
不接受额外关键字参数。有状态的子模块必须实现显式状态转移并返回一个输出。
如果子模块是由单输入、单输出层组成的普通 ``nn.Sequential``，容器会逐层调用它们，
无需为 ``nn.Sequential`` 另写 ``functional_forward``。
自定义反馈函数不得原地修改输入。

欲获取更多详细信息，请参阅 :doc:`../tutorials/cn/container` 。

----

Use ``MultiStepContainer`` to run a single-step module once per time step.
If you need both modes, wrap the original single-step layers in
``StepModeContainer`` instead of ``MultiStepContainer``.
Calling ``functional.set_step_mode(container, "m")`` switches the container
to multi-step mode while its children continue to process one step at a time.

Before wrapping a block, call ``functional.set_step_mode(block, "s")``.
The container also checks modules inside a plain ``nn.Sequential``. When a
layer sets ``set_step_mode_visits_children = False``, the check includes that layer
and skips its children. Use separate instances for branches that need
different modes.

Native calls to recurrent containers and ``DropConnectLinear`` take one input
tensor and reject extra keyword arguments. Stateful children must implement
an explicit transition with one output. For a plain ``nn.Sequential`` of
single-input, single-output layers, the container calls each layer in turn.
The sequence needs no custom ``functional_forward``. Custom feedback functions
must leave their inputs unchanged.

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
