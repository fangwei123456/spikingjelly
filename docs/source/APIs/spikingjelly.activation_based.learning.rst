spikingjelly.activation_based.learning package
==========================================================================================

Learning method organization / 学习方法组织
--------------------------------------------------------------------------------

``learning.plasticity`` owns local update records, traces and learner lifecycles.
The three learner classes remain available directly through ``learning``. Tensor-only rules stay in
``functional.learning``. Gradient-based FPTT and OTTT/SLTT training pipelines
live in ``learning.online_learning``; their neurons and layers remain in
``neuron.online_learning`` and ``layer.online_learning``.

``learning.plasticity`` 管理局部更新记录、trace 和学习器生命周期。
三个学习器类继续通过 ``learning`` 直接导出同一实现；
纯张量规则保留在 ``functional.learning``。FPTT、OTTT/SLTT 梯度训练流程位于
``learning.online_learning``，对应神经元和层仍位于 ``neuron.online_learning``、
``layer.online_learning``。两类方法分别管理自己的更新流程。

**Explicit plasticity updates / 显式突触可塑性更新**

``learner.functional_forward(inputs, states, scale=1.0)`` returns
``((delta_w,), next_states)`` without consuming monitor records or writing
weight gradients. Pass ``(pre, post)`` for STDP and ``(pre, post, reward)``
for MSTDP or MSTDPET. STDP sums updates over time in multi-step mode.
Both reward learners are single-step and use the previous eligibility.
If the synapse has its own memories, pass them after the learner's traces
in ``base.extract_memories(learner)`` order. The learner returns them unchanged.
Use ``learner.step(...)`` to consume recorded activities and commit the update.

``learner.functional_forward(inputs, states, scale=1.0)`` 返回
``((delta_w,), next_states)``，不消费监控记录，也不写权重梯度。
STDP 的输入为 ``(pre, post)``，多步时对时间求和。MSTDP 和 MSTDPET
的输入为 ``(pre, post, reward)``，仅支持单步，奖励作用于上一步的资格值。
若突触本身有状态，按 ``base.extract_memories(learner)`` 的顺序将其放在
学习器的状态之后。学习器原样返回这些突触状态。
用 ``learner.step(...)`` 消费活动记录并提交更新。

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

Each reward learner consumes exactly one forward activity pair. At call ``t``:

每个奖励学习器每次消费恰好一对前向活动。第 ``t`` 次调用：

.. math::

   \Delta W_t^{MSTDP} &= \sum_n r_{t,n}\,\xi_{t-1,n} \\
   e_t^{MSTDPET} &= \exp(-1/\tau_e)e_{t-1}+\xi_{t-1}/\tau_e \\
   \Delta W_t^{MSTDPET} &= r_t e_t

The learner then computes ``xi[t]`` from current activity. Initial eligibility
is zero, so the first update is zero. A reward after the last activity requires
another forward step, including a quiet step where appropriate. Calling
``step()`` without activity returns ``None`` and does not advance time.

随后学习器根据当前活动计算 ``xi[t]``。初始 eligibility 为零，因此第一步更新为零。
最终活动之后的奖励需要后续前向推进，可按任务使用静默输入。
无活动时调用 ``step()`` 返回 ``None``，不会推进时间。

State and migration / 状态与迁移
--------------------------------------------------------------------------------

* ``step(on_grad=True)`` adds the negative scaled update to ``weight.grad`` and
  returns ``None``. ``on_grad=False`` returns the scaled update. Neither updates
  weights directly. This optimizer channel is not a task-loss gradient.
* ``step`` consumes records and keeps learning states; ``reset`` clears states
  and records without changing weights, gradients or recording enablement.
* ``disable`` stops new records; it does not clear existing records. Evaluation
  requires explicit disablement; ``net.eval()`` alone does not disable learners.
* ``close`` permanently removes hooks and clears learning states/records. A
  closed learner cannot be enabled or stepped again.
* Remove ``batch_size`` from ``MSTDPLearner`` construction. Batch size comes from
  actual activity; reset before changing it. Call reward ``step`` immediately
  after every forward instead of accumulating multiple activity pairs.

* ``step(on_grad=True)`` 向 ``weight.grad`` 累加负的缩放更新量，返回 ``None``；
  ``on_grad=False`` 返回缩放更新量。两者均不直接改权重，这个优化器通道不是任务梯度。
* ``step`` 消费记录、保留学习状态；``reset`` 清状态和记录，不修改权重、梯度或启停状态。
* ``disable`` 停止新增记录，不清已有记录。评估时需要显式停用；``net.eval()`` 不会停用学习器。
* ``close`` 永久移除钩子并清空状态和记录；关闭后不能重新启用或推进。
* 创建 ``MSTDPLearner`` 时删除 ``batch_size`` 参数，batch 从实际活动确定。
  更换 batch 大小前 reset；每次前向后立即调用奖励 step，不积压多对活动。

For runnable examples and the MNIST protocol, see :doc:`../tutorials/en/stdp`
and :doc:`../tutorials/cn/stdp`.

.. automodule:: spikingjelly.activation_based.learning
   :members:
   :imported-members:
   :exclude-members: online_learning, plasticity
   :undoc-members:
   :show-inheritance:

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
     - Online training with OTTT or SLTT.

.. toctree::
   :hidden:

   online_learning <spikingjelly.activation_based.learning.online_learning>
