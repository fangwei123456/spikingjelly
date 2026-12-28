Containers
++++++++++

用 ``MultiStepContainer`` 逐步处理序列。需要切换单步和多步时，用
``StepModeContainer``。两者都要求内部模块处于单步模式。

包装前调用 ``functional.set_step_mode(block, "s")``。构造时会检查普通
``nn.Sequential`` 中的各层，遇到自行调度子模块的容器时只检查容器本身。
需要不同模式的分支应使用不同实例。

循环容器和 ``DropConnectLinear`` 只接受一个输入张量，不接受额外关键字参数。
有状态的子模块须支持单输出的显式状态转移。普通 ``nn.Sequential``
会逐层执行。普通反馈函数不得读写时间状态或原地修改输入。

欲获取更多详细信息，请参阅 :doc:`../tutorials/cn/container` 。

----

Use ``MultiStepContainer`` for sequences or ``StepModeContainer`` to support
both modes. Both wrap single-step layers.

Call ``functional.set_step_mode(block, "s")`` before wrapping a block.
Construction checks layers inside plain ``nn.Sequential`` blocks but skips
children scheduled by their parent. Use separate instances for different modes.

Recurrent containers and ``DropConnectLinear`` accept one input tensor
and no extra keywords. Stateful children need a single-output explicit
transition. Plain ``nn.Sequential`` blocks run layer by layer.
Plain feedback functions must be stateless and leave inputs unchanged.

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
