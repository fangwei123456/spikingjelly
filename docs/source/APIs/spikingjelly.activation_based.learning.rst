spikingjelly.activation_based.learning package
==========================================================================================

Learning method organization / 学习方法组织
--------------------------------------------------------------------------------

Import STDP, MSTDP and MSTDPET learners from ``learning``. Tensor rules live in
``functional.learning``, gradient-based training in ``learning.online_learning``.

从 ``learning`` 导入 STDP、MSTDP 和 MSTDPET 学习器。
纯张量规则见 ``functional.learning``，梯度训练流程见 ``learning.online_learning``。

**Explicit updates / 显式更新**

``learner.functional_forward(inputs, states)`` returns ``((delta_w,), next_states)``
without consuming records or writing gradients. Pass ``(pre, post)`` for STDP
or ``(pre, post, reward)`` for the reward rules. Use the order from
``base.extract_memories(learner)``. Synapse states follow the learning traces
and pass through unchanged.

``learner.functional_forward(inputs, states)`` 返回 ``((delta_w,), next_states)``，
不消耗监控记录，也不写入梯度。STDP 接收 ``(pre, post)``，奖励学习规则接收
``(pre, post, reward)``。按 ``base.extract_memories(learner)`` 的顺序传入状态。
突触状态排在学习器的迹之后，原样返回。

**Migration / 迁移**

Import ``online_learning`` with ``from spikingjelly.activation_based.learning import online_learning``.
Call ``online_learning.ottt_online_training(...)`` and
``online_learning.fptt_online_training(...)`` in place of the former ``functional`` calls.
Move direct imports from ``functional.online_learning`` to
``learning.online_learning``. The old module and functional exports are removed;
there are no forwarding modules. ``fptt_online_training_init_w_ra`` moves likewise.

将原来的 ``functional.ottt_online_training(...)``、``functional.fptt_online_training(...)``
改为 ``from spikingjelly.activation_based.learning import online_learning`` 后调用该模块；
直接导入路径从 ``functional.online_learning`` 改为 ``learning.online_learning``。
旧模块和 functional 导出已移除，不保留转发；``fptt_online_training_init_w_ra`` 同样迁移。

Removed layer-object helpers / 移除层对象 helper
--------------------------------------------------------------------------------

Use the tensor rules in ``functional.learning`` or the three learners. The six
layer-object helpers are removed without aliases. Tensor rules return
``(delta_or_eligibility, (trace_pre_next, trace_post_next))``. Initialize traces
explicitly; convolution input and pre traces must include padding. Loop over
single-step rules for fixed-weight sequence accumulation, or let ``STDPLearner``
handle recording, padding and temporal state.

使用 ``functional.learning`` 的张量规则或三个学习器。六个层对象 helper 已删除，
不保留别名。张量规则返回 ``(delta_or_eligibility, (trace_pre_next, trace_post_next))``。
手动调用时显式初始化 trace，并为卷积输入和 pre trace 添加 padding；固定权重的多步
累计使用逐步循环。``STDPLearner`` 会处理活动记录、padding 和时间状态。

.. list-table:: Helper migration / helper 迁移
   :header-rows: 1

   * - Removed / 已移除
     - Replacement / 替代
   * - ``stdp_linear_single_step``
     - ``functional.stdp_linear_step``
   * - ``mstdp_linear_single_step``
     - ``functional.mstdp_linear_step``
   * - ``mstdpet_linear_single_step``
     - ``functional.mstdpet_linear_step``
   * - ``stdp_conv1d_single_step``
     - ``functional.stdp_conv1d_step``
   * - ``stdp_conv2d_single_step``
     - ``functional.stdp_conv2d_step``
   * - ``stdp_multi_step``
     - ``STDPLearner(step_mode="m")`` or loop / 或逐步循环

Example / 示例：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional

    pre = torch.ones(2, 4)
    post = torch.ones(2, 3)
    weight = torch.full((3, 4), 0.1)
    traces = (torch.zeros_like(pre), torch.zeros_like(post))
    delta, traces = functional.stdp_linear_step(
        pre, post, traces, weight, tau_pre=20., tau_post=20.
    )

Local synaptic plasticity / 局部突触可塑性
--------------------------------------------------------------------------------

The learners compute synaptic weight updates from pre/post activity. The caller
chooses the encoding, competition, homeostasis and readout. Biases are unchanged.

学习器根据 pre/post 活动计算突触权重更新。编码、竞争、稳态控制和读出由调用者提供，
bias 保持不变。

.. list-table:: Supported scope / 支持范围
   :header-rows: 1

   * - Rule / 规则
     - Synapse and mode / 突触及模式
     - Activity shape / 活动形状
   * - STDP
     - Linear, Conv1d, Conv2d; ``s`` / ``m``
     - Batch dimension; ``m`` adds leading time dimension
   * - MSTDP
     - Linear; ``s``
     - ``[N, I]`` / ``[N, O]``
   * - MSTDPET
     - Linear; ``s``
     - ``[I]`` / ``[O]``

Convolutions require ``groups=1`` and ``dilation=1``. STDP uses Euler trace
decay ``1-1/tau`` with finite ``tau>=1``. Reward rules use exponential decay
``exp(-1/tau)`` with finite ``tau>0``. All time constants are in simulated steps.
Current spikes enter traces before computing pair updates; simultaneous spikes
only cancel for suitable modulation functions. STDP sums over batch, spatial
positions and time; it does not average these dimensions.

卷积要求 ``groups=1``、``dilation=1``。STDP 使用 Euler 衰减 ``1-1/tau``，
要求有限 ``tau>=1``；奖励规则使用指数衰减 ``exp(-1/tau)``，要求有限 ``tau>0``。
时间常数单位均为模拟时间步。计算更新前先加入当前脉冲；同时发放是否抵消取决于
调制函数。STDP 对 batch、空间位置和时间求和，不取平均。

For Conv1d and Conv2d, each modulation function receives one
``[C_out, C_in]`` weight slice per kernel position. Correlations use matrix
multiplication outside autocast, with at least FP32 precision. To preserve weak
trace updates, STDP uses FP64 on CPU and on CUDA when matrix multiplication
allows TF32.
Only the final difference of the modulated correlations is cast to the weight
dtype. Reduction order can affect rounding.

对于 Conv1d 和 Conv2d，每个调制函数按卷积核位置接收形状为
``[C_out, C_in]`` 的权重切片。相关性通过矩阵乘法计算，计算时关闭 autocast，
使用至少 FP32 精度。CPU 上以及允许矩阵乘法使用 TF32 的 CUDA 上使用
FP64，以保留微弱的 trace 更新。两个相关项经调制后相减，仅将最终差值转换为
权重的 dtype。归约顺序可能影响舍入。

Reward timing / 奖励时间对齐
--------------------------------------------------------------------------------

When records are available, each reward learner uses one pair per call.
The update at step ``t`` is given below.

有记录时，每个奖励学习器一次只处理一对突触前、突触后活动。第 ``t`` 步的更新如下。

.. math::

   \Delta W_t^{MSTDP} &= \sum_n r_{t,n}\,\xi_{t-1,n} \\
   e_t^{MSTDPET} &= \exp(-1/\tau_e)e_{t-1}+\xi_{t-1}/\tau_e \\
   \Delta W_t^{MSTDPET} &= r_t e_t

Current activity determines :math:`\xi_t` for the next step. Initial eligibility
is zero, so the first update is zero. A reward for the last recorded step
requires one more forward pass, for example with a zero input. With no
recorded activity, ``learner.step(reward)`` returns ``None`` and leaves the
traces unchanged.

学习器根据当前活动计算下一步要用的 ``eligibility``（公式中的 :math:`\xi_t`）。
初始值为零，因此第一步的更新量为零。
要把奖励用于最后一步的活动，还需要再执行一次前向计算，例如输入全零张量。
如果监控器没有记录，``learner.step(reward)`` 会返回 ``None``，学习器的迹保持不变。

State and migration / 状态与迁移
--------------------------------------------------------------------------------

Call ``learner.step()`` for STDP or ``learner.step(reward)`` after each forward
for MSTDP and MSTDPET. The learner consumes the records without rerunning
the synapse. It subtracts the scaled update from ``weight.grad`` and returns
``None`` by default. With ``on_grad=False`` it returns the update instead.
Neither call changes the weights directly.

STDP 调用 ``learner.step()``，MSTDP 和 MSTDPET 每次前向后调用
``learner.step(reward)``。学习器消耗记录，不重复执行突触计算。
默认从 ``weight.grad`` 中减去缩放后的更新量并返回 ``None``。
设置 ``on_grad=False`` 可直接返回更新量。两种方式都不直接修改权重。

Omit ``batch_size`` when constructing ``MSTDPLearner``. It infers the batch size
from activity. Reset before changing it.

创建 ``MSTDPLearner`` 时省略 ``batch_size``。学习器从输入推断批次大小，
更改批次大小前请调用 ``reset()``。

.. py:method:: STDPLearner.reset()
               MSTDPLearner.reset()
               MSTDPETLearner.reset()
   :module: spikingjelly.activation_based.learning

   Clear learning states and records. Keep weights, gradients and monitor status.
   清空学习状态和记录，保留权重、梯度和监控器状态。

.. py:method:: STDPLearner.disable()
               MSTDPLearner.disable()
               MSTDPETLearner.disable()
   :module: spikingjelly.activation_based.learning

   Pause recording without discarding records. ``net.eval()`` does not pause recording.
   暂停记录并保留已有记录。单独调用 ``net.eval()`` 不会暂停记录。

.. py:method:: STDPLearner.enable()
               MSTDPLearner.enable()
               MSTDPETLearner.enable()
   :module: spikingjelly.activation_based.learning

   Resume recording. 恢复记录。

.. py:method:: STDPLearner.close()
               MSTDPLearner.close()
               MSTDPETLearner.close()
   :module: spikingjelly.activation_based.learning

   Remove hooks permanently and clear learning states and records.
   Subsequent calls to ``enable`` or ``step`` raise ``RuntimeError``.
   永久移除钩子，清空学习状态和记录。此后调用 ``enable`` 或 ``step`` 会抛出
   ``RuntimeError``。

For runnable examples and the MNIST protocol, see :doc:`../tutorials/en/stdp`
and :doc:`../tutorials/cn/stdp`.

.. automodule:: spikingjelly.activation_based.learning
   :members:
   :imported-members:
   :exclude-members: online_learning, plasticity
   :undoc-members:

Online learning pipelines
+++++++++++++++++++++++++++++++

基于梯度的在线训练函数，执行前向、反传和优化器更新。

----

Gradient-based online training functions that run forward, backward and optimizer updates.

.. list-table::

   * - :func:`fptt_online_training_init_w_ra <spikingjelly.activation_based.learning.online_learning.fptt_online_training_init_w_ra>`
     - Initialize weight for FPTT.
   * - :func:`fptt_online_training <spikingjelly.activation_based.learning.online_learning.fptt_online_training>`
     - Online training with FPTT.
   * - :func:`ottt_online_training <spikingjelly.activation_based.learning.online_learning.ottt_online_training>`
     - Stepwise backpropagation with SLTT, OTTT or DPET.

.. toctree::
   :hidden:

   online_learning <spikingjelly.activation_based.learning.online_learning>
