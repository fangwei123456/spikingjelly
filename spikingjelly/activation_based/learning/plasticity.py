from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import base, monitor
from ..functional import learning as functional_learning


__all__ = [
    "STDPLearner",
    "MSTDPLearner",
    "MSTDPETLearner",
]


def _check_open(learner) -> None:
    if not learner.in_spike_monitor.hooks or not learner.out_spike_monitor.hooks:
        raise RuntimeError("Learner is closed; create a new learner to resume.")


def _materialize_trace(trace, reference: torch.Tensor) -> torch.Tensor:
    if isinstance(trace, torch.Tensor):
        return trace
    return torch.full_like(reference, 0.0 if trace is None else trace)


def _padded_conv_input(conv: Union[nn.Conv1d, nn.Conv2d], x: torch.Tensor):
    padding = conv._reversed_padding_repeated_twice
    if not any(padding):
        return x
    mode = "constant" if conv.padding_mode == "zeros" else conv.padding_mode
    return F.pad(x, padding, mode=mode)


@torch.no_grad()
def _step_records(learner, on_grad, scale, *reward):
    _check_open(learner)
    pres = learner.in_spike_monitor.records
    posts = learner.out_spike_monitor.records
    if len(pres) != len(posts):
        raise RuntimeError("Input and output monitor record counts differ.")
    if not pres:
        return None
    if reward and len(pres) != 1:
        raise RuntimeError(
            "Reward learners require exactly one activity pair per step."
        )

    # A later invalid pair must leave all traces and pending records intact.
    states = tuple(learner.memories())
    delta_w = None
    for pre, post in zip(pres, posts):
        (dw,), states = learner.functional_forward(
            (pre, post, *reward), states, scale=scale
        )
        delta_w = dw if delta_w is None else delta_w + dw

    if on_grad:
        weight = learner.synapse.weight
        weight.grad = -delta_w if weight.grad is None else weight.grad - delta_w
    base._commit_states(learner._memories, states)
    learner.in_spike_monitor.clear_recorded_data()
    learner.out_spike_monitor.clear_recorded_data()
    if not on_grad:
        return delta_w


class STDPLearner(base.MemoryModule):
    def __init__(
        self,
        step_mode: str,
        synapse: Union[nn.Conv1d, nn.Conv2d, nn.Linear],
        sn: nn.Module,
        tau_pre: float,
        tau_post: float,
        f_pre: Callable = lambda x: x,
        f_post: Callable = lambda x: x,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.__init__-cn>` | :ref:`English <STDPLearner.__init__-en>`

        ----

        .. _STDPLearner.__init__-cn:

        * **中文**

        局部突触可塑性学习器，支持单步及多步 Linear、Conv1d、Conv2d；卷积
        groups=1、dilation=1。显式监控指定突触的输入和指定模块的输出，不推断相邻神经元。只更新 weight，不更新
        bias。状态由输入初始化；reset() 清空状态和记录，不修改权重和启停状态；close() 永久释放钩子。

        :param step_mode: 单步为 "s"；多步为 "m"。
        :type step_mode: str
        :param synapse: 待更新突触，使用浮点权重。
        :type synapse: Union[torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d]
        :param sn: 输出实际 post 脉冲的模块；活动应与权重使用相同 dtype/device。
        :type sn: torch.nn.Module
        :param tau_pre: 迹时间常数，单位为时间步，有限且 >= 1；使用 1-1/tau 衰减。
        :type tau_pre: float
        :param tau_post: 迹时间常数，单位为时间步，有限且 >= 1；使用 1-1/tau 衰减。
        :type tau_post: float
        :param f_pre: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: 时间常数或 step_mode 不合法。
        :raises NotImplementedError: 突触类型或卷积配置不受支持。

        ----

        .. _STDPLearner.__init__-en:

        * **English**

        Local synaptic plasticity learner supporting single/multi-step Linear, Conv1d
        and Conv2d; convolution groups=1 and dilation=1. Explicitly monitors the
        supplied synapse input and module output; no adjacent neuron is inferred.
        Updates weight, not bias. States materialize from activity. reset() clears
        states/records without changing weights or enablement; close() permanently
        releases hooks.

        :param step_mode: "s" for single-step; "m" for multi-step.
        :type step_mode: str
        :param synapse: Synapse to update, with floating weights.
        :type synapse: Union[torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d]
        :param sn: Module producing actual post spikes; activity should match weight dtype/device.
        :type sn: torch.nn.Module
        :param tau_pre: Trace time constant in time steps, finite and >= 1; decay 1-1/tau.
        :type tau_pre: float
        :param tau_post: Trace time constant in time steps, finite and >= 1; decay 1-1/tau.
        :type tau_post: float
        :param f_pre: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: Invalid time constants or step_mode.
        :raises NotImplementedError: Unsupported synapse type or convolution configuration.
        """

        functional_learning._check_time_constants(
            tau_pre=tau_pre, tau_post=tau_post, exponential=False
        )
        if step_mode not in ("s", "m"):
            raise ValueError("Unsupported step_mode: " + str(step_mode))
        if not isinstance(synapse, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            raise NotImplementedError(
                "Unsupported plasticity synapse: " + str(type(synapse))
            )
        if isinstance(synapse, (nn.Conv1d, nn.Conv2d)):
            if any(d != 1 for d in synapse.dilation):
                raise NotImplementedError(
                    "STDP with dilation != 1 has not been implemented."
                )
            if synapse.groups != 1:
                raise NotImplementedError(
                    "STDP with groups != 1 has not been implemented."
                )
        super().__init__()
        self.step_mode = step_mode
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        base._check_stateless(f_pre, "f_pre")
        base._check_stateless(f_post, "f_post")
        self.f_pre = f_pre
        self.f_post = f_post
        self.synapse = synapse
        self.in_spike_monitor = monitor.InputMonitor(
            synapse, function_on_input=torch.Tensor.detach
        )
        self.out_spike_monitor = monitor.OutputMonitor(
            sn, function_on_output=torch.Tensor.detach
        )

        self.register_memory("trace_pre", None)
        self.register_memory("trace_post", None)

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.reset-cn>` | :ref:`English <STDPLearner.reset-en>`

        ----

        .. _STDPLearner.reset-cn:

        * **中文**

        清空所有学习状态和活动记录，不修改权重、梯度、记录启停状态或已关闭状态。


        ----

        .. _STDPLearner.reset-en:

        * **English**

        Clears all learning states and activity records without changing weights,
        gradients, recording enablement or closed status.
        """
        super().reset()
        self.in_spike_monitor.clear_recorded_data()
        self.out_spike_monitor.clear_recorded_data()

    def disable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.disable-cn>` | :ref:`English <STDPLearner.disable-en>`

        ----

        .. _STDPLearner.disable-cn:

        * **中文**

        停止后续记录，不清空已有状态或记录，不移除钩子。


        ----

        .. _STDPLearner.disable-en:

        * **English**

        Stops subsequent recording without clearing states/records or removing hooks.
        """
        self.in_spike_monitor.disable()
        self.out_spike_monitor.disable()

    def enable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.enable-cn>` | :ref:`English <STDPLearner.enable-en>`

        ----

        .. _STDPLearner.enable-cn:

        * **中文**

        启用后续记录，不清空已有状态或记录；已关闭的学习器不能重新启用。

        :raises RuntimeError: 学习器已关闭。

        ----

        .. _STDPLearner.enable-en:

        * **English**

        Enables subsequent recording without clearing states/records; a closed learner
        cannot be re-enabled.

        :raises RuntimeError: The learner is closed.
        """

        _check_open(self)
        self.in_spike_monitor.enable()
        self.out_spike_monitor.enable()

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        *,
        scale: float = 1.0,
    ) -> tuple[tuple[torch.Tensor], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.single_step_functional_forward-cn>` | :ref:`English <STDPLearner.single_step_functional_forward-en>`

        ----

        .. _STDPLearner.single_step_functional_forward-cn:

        * **中文**

        计算一步 STDP 增量。卷积突触的 ``trace_pre`` 必须与填充后的输入同形。
        保留监控器的记录，不写入权重梯度。

        :param inputs: ``(pre, post)``，活动形状与突触输入输出一致。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(trace_pre, trace_post)``，初始值均为 ``None``。
            其后的突触状态原样返回。
        :type states: tuple[object, ...]
        :param scale: 仅缩放增量，默认为 1。
        :type scale: float
        :return: ``((delta_w,), next_states)``，增量与权重同形。
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: 活动或状态形状不匹配。

        ----

        .. _STDPLearner.single_step_functional_forward-en:

        * **English**

        Compute one STDP update. For convolutions, ``trace_pre`` must match
        the shape of the padded input.
        Leave monitor records and weight gradients unchanged.

        :param inputs: ``(pre, post)`` with activities matching the synapse.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(trace_pre, trace_post)``,
            initially all ``None``. Any following synapse states pass through unchanged.
        :type states: tuple[object, ...]
        :param scale: Scale only the update, default 1.
        :type scale: float
        :return: ``((delta_w,), next_states)`` with a weight-shaped update.
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: Incompatible activity or state shapes.
        """
        pre, post = inputs
        trace_pre, trace_post = states[:2]
        if isinstance(self.synapse, nn.Linear):
            rule = functional_learning.stdp_linear_step
            kwargs = {}
        else:
            pre = _padded_conv_input(self.synapse, pre)
            rule = (
                functional_learning.stdp_conv1d_step
                if isinstance(self.synapse, nn.Conv1d)
                else functional_learning.stdp_conv2d_step
            )
            kwargs = {"stride": self.synapse.stride}
        delta, updated = rule(
            pre,
            post,
            (
                _materialize_trace(trace_pre, pre),
                _materialize_trace(trace_post, post),
            ),
            self.synapse.weight.detach(),
            tau_pre=self.tau_pre,
            tau_post=self.tau_post,
            f_pre=self.f_pre,
            f_post=self.f_post,
            **kwargs,
        )
        return (delta if scale == 1.0 else delta * scale,), (*updated, *states[2:])

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        *,
        scale: float = 1.0,
    ) -> tuple[tuple[torch.Tensor], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.multi_step_functional_forward-cn>` | :ref:`English <STDPLearner.multi_step_functional_forward-en>`

        ----

        .. _STDPLearner.multi_step_functional_forward-cn:

        * **中文**

        按时间顺序累加更新量。空序列保留初态并返回零增量。
        保留监控器的记录，不写入权重梯度。

        :param inputs: ``(pre_seq, post_seq)``，两者第 0 维均为时间维，长度必须相等。
            每步的形状分别与突触的输入和输出一致。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(trace_pre, trace_post)``，初始值均为 ``None``。
            其后的突触状态原样返回。
        :type states: tuple[object, ...]
        :param scale: 仅缩放增量，默认为 1。
        :type scale: float
        :return: ``((delta_w,), next_states)``，增量与权重同形。
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: 活动或状态形状不匹配。

        ----

        .. _STDPLearner.multi_step_functional_forward-en:

        * **English**

        Sum updates over time. Empty sequences preserve traces and return zero.
        Leave monitor records and weight gradients unchanged.

        :param inputs: ``(pre_seq, post_seq)`` with equal time lengths on axis 0. Each
            step matches the synapse input and output shapes, respectively.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(trace_pre, trace_post)``,
            initially all ``None``. Any following synapse states pass through unchanged.
        :type states: tuple[object, ...]
        :param scale: Scale only the update, default 1.
        :type scale: float
        :return: ``((delta_w,), next_states)`` with a weight-shaped update.
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: Incompatible activity or state shapes.
        """
        pre, post = inputs
        weight = self.synapse.weight
        if pre.ndim != weight.ndim + 1 or post.ndim != weight.ndim + 1:
            raise ValueError("Multi-step spike dimensions do not match the synapse.")
        if pre.shape[0] != post.shape[0]:
            raise ValueError("Input and output time lengths differ.")
        if pre.shape[1] != post.shape[1] or (
            pre.shape[2] != weight.shape[1] or post.shape[2] != weight.shape[0]
        ):
            raise ValueError("Spike shapes do not match weight or batch dimensions.")
        if pre.shape[0] == 0:
            # No single-step rule will run its usual trace and layout checks.
            if pre.device != weight.device or post.device != weight.device:
                raise ValueError("Spikes and weight must be on the same device.")
            pre_shape = pre.shape[1:]
            if isinstance(self.synapse, (nn.Conv1d, nn.Conv2d)):
                padded = _padded_conv_input(self.synapse, pre.flatten(0, 1))
                pre_shape = (pre.shape[1], *padded.shape[1:])
                spatial = tuple(
                    (size - kernel) // stride + 1
                    for size, kernel, stride in zip(
                        pre_shape[2:], self.synapse.kernel_size, self.synapse.stride
                    )
                )
                if post.shape[3:] != spatial:
                    raise ValueError("Output spatial shape does not match the synapse.")
            for trace, shape in zip(
                states[:2], (pre_shape, post.shape[1:]), strict=True
            ):
                if isinstance(trace, torch.Tensor):
                    if trace.device != weight.device:
                        raise ValueError(
                            "Traces and weight must be on the same device."
                        )
                    if trace.shape != shape:
                        raise ValueError("Invalid trace shape for spike sequence.")
        total = torch.zeros_like(weight)
        for x, y in zip(pre, post):
            (delta,), states = self.single_step_functional_forward((x, y), states)
            total += delta
        return (total if scale == 1.0 else total * scale,), states

    def step(self, on_grad: bool = True, scale: float = 1.0) -> Optional[torch.Tensor]:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.step-cn>` | :ref:`English <STDPLearner.step-en>`

        ----

        .. _STDPLearner.step-cn:

        * **中文**

        按记录顺序计算 STDP 增量，对批次、卷积空间位置和时间求和。
        所有时间步都使用同一组权重。

        在 ``torch.no_grad()`` 下计算。成功后更新学习器的迹并清空记录。
        若没有记录，返回 ``None``，状态保持不变。记录数量或形状错误时保留记录和原状态。
        此调用不直接修改权重。更新量与权重的形状、数据类型和设备一致。

        :param on_grad: 默认为 ``True``，从 ``weight.grad`` 中减去缩放后的更新量。
            设为 ``False`` 时只返回更新量。
        :type on_grad: bool
        :param scale: 更新量乘数，默认 1；不改变 trace 的推进。
        :type scale: float
        :return: ``on_grad=False`` 且有记录时返回缩放后的更新量，否则返回 ``None``。
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: 已关闭或记录数量不一致。
        :raises ValueError: 活动、状态形状或 step_mode 不合法。

        ----

        .. _STDPLearner.step-en:

        * **English**

        Sum STDP updates over the batch, spatial positions and time steps
        in recording order. All steps use the same weights.

        Compute under ``torch.no_grad()``. On success, update the learner's traces
        and clear the records. With no records, return ``None`` without advancing
        state. Record count or shape errors leave the records and states intact.
        The update matches the weight's shape, dtype and device. The weights
        themselves stay unchanged.

        :param on_grad: By default, subtract the scaled update from ``weight.grad``.
            With ``False``, return the update without changing the gradient.
        :type on_grad: bool
        :param scale: Update multiplier, 1 by default; does not change trace advancement.
        :type scale: float
        :return: Update if on_grad=False and records exist; otherwise None.
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: Closed or mismatched record counts.
        :raises ValueError: Invalid activity/state shape or step_mode.
        """

        return _step_records(self, on_grad, scale)

    def close(self) -> None:
        r"""
        **API Language** - :ref:`中文 <STDPLearner.close-cn>` | :ref:`English <STDPLearner.close-en>`

        ----

        .. _STDPLearner.close-cn:

        * **中文**

        永久移除钩子，清空活动记录和所有学习状态，不修改权重或梯度。重复调用安全；关闭后 enable() 和 step() 抛出
        RuntimeError，继续学习需重新创建学习器。


        ----

        .. _STDPLearner.close-en:

        * **English**

        Permanently removes hooks and clears records and all learning states without
        changing weights or gradients. Idempotent; enable() and step() raise
        RuntimeError afterwards. Create a new learner to resume.
        """
        self.in_spike_monitor.close()
        self.out_spike_monitor.close()
        self.reset()


class MSTDPLearner(base.MemoryModule, base.SingleStepModule):
    def __init__(
        self,
        step_mode: str,
        synapse: nn.Linear,
        sn: nn.Module,
        tau_pre: float,
        tau_post: float,
        f_pre: Callable = lambda x: x,
        f_post: Callable = lambda x: x,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.__init__-cn>` | :ref:`English <MSTDPLearner.__init__-en>`

        ----

        .. _MSTDPLearner.__init__-cn:

        * **中文**

        局部突触可塑性学习器，支持单步 Linear，输入/输出为 [N,I]/[N,O]。显式监控指定突触的输入和指定模块的输出，不推断相邻神经元。只更新
        weight，不更新 bias。状态由输入初始化；reset() 清空状态和记录，不修改权重和启停状态；close() 永久释放钩子。

        :param step_mode: 单步为 "s"；不支持多步。
        :type step_mode: str
        :param synapse: 待更新突触，使用浮点权重。
        :type synapse: torch.nn.Linear
        :param sn: 输出实际 post 脉冲的模块；活动应与权重使用相同 dtype/device。
        :type sn: torch.nn.Module
        :param tau_pre: 迹时间常数，单位为时间步，有限且 > 0；使用 exp(-1/tau) 衰减。
        :type tau_pre: float
        :param tau_post: 迹时间常数，单位为时间步，有限且 > 0；使用 exp(-1/tau) 衰减。
        :type tau_post: float
        :param f_pre: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: 时间常数或 step_mode 不合法。
        :raises NotImplementedError: 突触类型或卷积配置不受支持。

        ----

        .. _MSTDPLearner.__init__-en:

        * **English**

        Local synaptic plasticity learner supporting single-step Linear with [N,I]/[N,O]
        spikes. Explicitly monitors the supplied synapse input and module output; no
        adjacent neuron is inferred. Updates weight, not bias. States materialize from
        activity. reset() clears states/records without changing weights or enablement;
        close() permanently releases hooks.

        :param step_mode: "s" for single-step; multi-step is unsupported.
        :type step_mode: str
        :param synapse: Synapse to update, with floating weights.
        :type synapse: torch.nn.Linear
        :param sn: Module producing actual post spikes; activity should match weight dtype/device.
        :type sn: torch.nn.Module
        :param tau_pre: Trace time constant in time steps, finite and > 0; decay exp(-1/tau).
        :type tau_pre: float
        :param tau_post: Trace time constant in time steps, finite and > 0; decay exp(-1/tau).
        :type tau_post: float
        :param f_pre: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: Invalid time constants or step_mode.
        :raises NotImplementedError: Unsupported synapse type or convolution configuration.
        """

        functional_learning._check_time_constants(
            tau_pre=tau_pre, tau_post=tau_post, exponential=True
        )
        if step_mode != "s":
            raise ValueError("Unsupported step_mode: " + str(step_mode))
        if not isinstance(synapse, nn.Linear):
            raise NotImplementedError(
                "Unsupported plasticity synapse: " + str(type(synapse))
            )
        super().__init__()
        self.step_mode = step_mode
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        base._check_stateless(f_pre, "f_pre")
        base._check_stateless(f_post, "f_post")
        self.f_pre = f_pre
        self.f_post = f_post
        self.synapse = synapse
        self.in_spike_monitor = monitor.InputMonitor(
            synapse, function_on_input=torch.Tensor.detach
        )
        self.out_spike_monitor = monitor.OutputMonitor(
            sn, function_on_output=torch.Tensor.detach
        )

        self.register_memory("trace_pre", None)
        self.register_memory("trace_post", None)
        self.register_memory("eligibility", None)

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.reset-cn>` | :ref:`English <MSTDPLearner.reset-en>`

        ----

        .. _MSTDPLearner.reset-cn:

        * **中文**

        清空所有学习状态和活动记录，不修改权重、梯度、记录启停状态或已关闭状态。


        ----

        .. _MSTDPLearner.reset-en:

        * **English**

        Clears all learning states and activity records without changing weights,
        gradients, recording enablement or closed status.
        """
        super().reset()
        self.in_spike_monitor.clear_recorded_data()
        self.out_spike_monitor.clear_recorded_data()

    def disable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.disable-cn>` | :ref:`English <MSTDPLearner.disable-en>`

        ----

        .. _MSTDPLearner.disable-cn:

        * **中文**

        停止后续记录，不清空已有状态或记录，不移除钩子。


        ----

        .. _MSTDPLearner.disable-en:

        * **English**

        Stops subsequent recording without clearing states/records or removing hooks.
        """
        self.in_spike_monitor.disable()
        self.out_spike_monitor.disable()

    def enable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.enable-cn>` | :ref:`English <MSTDPLearner.enable-en>`

        ----

        .. _MSTDPLearner.enable-cn:

        * **中文**

        启用后续记录，不清空已有状态或记录；已关闭的学习器不能重新启用。

        :raises RuntimeError: 学习器已关闭。

        ----

        .. _MSTDPLearner.enable-en:

        * **English**

        Enables subsequent recording without clearing states/records; a closed learner
        cannot be re-enabled.

        :raises RuntimeError: The learner is closed.
        """

        _check_open(self)
        self.in_spike_monitor.enable()
        self.out_spike_monitor.enable()

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]],
        states: tuple[object, ...],
        *,
        scale: float = 1.0,
    ) -> tuple[tuple[torch.Tensor], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.single_step_functional_forward-cn>` | :ref:`English <MSTDPLearner.single_step_functional_forward-en>`

        ----

        .. _MSTDPLearner.single_step_functional_forward-cn:

        * **中文**

        奖励可以是标量，也可以是形状为 ``[N]`` 的逐样本奖励。
        将每个样本的奖励乘以上一步的 ``eligibility``，再对批次求和。
        保留监控器的记录，不写入权重梯度。

        :param inputs: ``(pre, post, reward)``，活动形状与突触输入输出一致。
        :type inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]]
        :param states: ``(trace_pre, trace_post, eligibility)``，初始值均为 ``None``。
            其后的突触状态原样返回。
        :type states: tuple[object, ...]
        :param scale: 仅缩放增量，默认为 1。
        :type scale: float
        :return: ``((delta_w,), next_states)``，增量与权重同形。
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: 活动、状态或奖励形状不匹配。

        ----

        .. _MSTDPLearner.single_step_functional_forward-en:

        * **English**

        Multiply the previous eligibility by a scalar or per-sample rewards
        of shape ``[N]``, then sum over the batch.
        Leave monitor records and weight gradients unchanged.

        :param inputs: ``(pre, post, reward)`` with activities matching the synapse.
        :type inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]]
        :param states: ``(trace_pre, trace_post, eligibility)``,
            initially all ``None``. Any following synapse states pass through unchanged.
        :type states: tuple[object, ...]
        :param scale: Scale only the update, default 1.
        :type scale: float
        :return: ``((delta_w,), next_states)`` with a weight-shaped update.
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: Incompatible activity, state or reward shapes.
        """
        pre, post, reward = inputs
        trace_pre, trace_post, previous = states[:3]
        eligibility, (trace_pre, trace_post) = functional_learning.mstdp_linear_step(
            pre,
            post,
            (
                _materialize_trace(trace_pre, pre),
                _materialize_trace(trace_post, post),
            ),
            self.synapse.weight.detach(),
            tau_pre=self.tau_pre,
            tau_post=self.tau_post,
            f_pre=self.f_pre,
            f_post=self.f_post,
        )
        reward = torch.as_tensor(
            reward, device=self.synapse.weight.device, dtype=self.synapse.weight.dtype
        ).detach()
        batch_size = pre.shape[0]
        if reward.ndim != 0 and reward.shape != (batch_size,):
            raise ValueError("MSTDP reward must be scalar or shaped [N].")
        if previous is not None and previous.shape != eligibility.shape:
            raise ValueError(
                "Eligibility shape differs; reset before changing batch size."
            )
        if previous is None:
            previous = torch.zeros_like(eligibility)
        if previous.device != self.synapse.weight.device:
            raise ValueError("Eligibility and weight must be on the same device.")
        delta_w = (reward.reshape(-1, 1, 1) * previous).sum(0)
        return (delta_w if scale == 1.0 else delta_w * scale,), (
            trace_pre,
            trace_post,
            eligibility,
            *states[3:],
        )

    def step(
        self,
        reward: Union[float, torch.Tensor],
        on_grad: bool = True,
        scale: float = 1.0,
    ) -> Optional[torch.Tensor]:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.step-cn>` | :ref:`English <MSTDPLearner.step-en>`

        ----

        .. _MSTDPLearner.step-cn:

        * **中文**

        每次处理一对活动记录。将本步奖励乘以上一步的 ``eligibility``，再对批次求和。
        更换批次大小前请调用 ``reset()``。
        第一步的更新量为零。若奖励在最后一次前向之后才到达，需再运行一步前向。

        在 ``torch.no_grad()`` 下计算。成功后更新学习器的迹并清空记录。
        若没有记录，返回 ``None``，状态保持不变。记录数量或形状错误时保留记录和原状态。
        此调用不直接修改权重。更新量与权重的形状、数据类型和设备一致。

        :param reward: 标量或 [N] 奖励；标量广播到每个样本。
        :type reward: Union[float, torch.Tensor]
        :param on_grad: 默认为 ``True``，从 ``weight.grad`` 中减去缩放后的更新量。
            设为 ``False`` 时只返回更新量。
        :type on_grad: bool
        :param scale: 更新量乘数，默认 1；不改变 trace 的推进。
        :type scale: float
        :return: ``on_grad=False`` 且有记录时返回缩放后的更新量，否则返回 ``None``。
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: 学习器已关闭、记录数量不一致，或同一次调用有多对活动记录。
        :raises ValueError: 活动、状态或奖励形状不合法。

        ----

        .. _MSTDPLearner.step-en:

        * **English**

        Process one pair of records. Multiply the previous eligibility by the
        current reward and sum over the batch. Call ``reset()`` before changing
        the batch size.
        The first update is zero. A reward arriving after the final activity
        requires one more forward step.

        Compute under ``torch.no_grad()``. On success, update the learner's traces
        and clear the records. With no records, return ``None`` without advancing
        state. Record count or shape errors leave the records and states intact.
        The update matches the weight's shape, dtype and device. The weights
        themselves stay unchanged.

        :param reward: Scalar or [N] reward; scalars apply to every sample.
        :type reward: Union[float, torch.Tensor]
        :param on_grad: By default, subtract the scaled update from ``weight.grad``.
            With ``False``, return the update without changing the gradient.
        :type on_grad: bool
        :param scale: Update multiplier, 1 by default; does not change trace advancement.
        :type scale: float
        :return: Update if on_grad=False and records exist; otherwise None.
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: The learner is closed, record counts differ, or more than
            one activity pair is pending.
        :raises ValueError: Invalid activity, state or reward shape.
        """

        return _step_records(self, on_grad, scale, reward)

    def close(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPLearner.close-cn>` | :ref:`English <MSTDPLearner.close-en>`

        ----

        .. _MSTDPLearner.close-cn:

        * **中文**

        永久移除钩子，清空活动记录和所有学习状态，不修改权重或梯度。重复调用安全；关闭后 enable() 和 step() 抛出
        RuntimeError，继续学习需重新创建学习器。


        ----

        .. _MSTDPLearner.close-en:

        * **English**

        Permanently removes hooks and clears records and all learning states without
        changing weights or gradients. Idempotent; enable() and step() raise
        RuntimeError afterwards. Create a new learner to resume.
        """
        self.in_spike_monitor.close()
        self.out_spike_monitor.close()
        self.reset()


class MSTDPETLearner(base.MemoryModule, base.SingleStepModule):
    def __init__(
        self,
        step_mode: str,
        synapse: nn.Linear,
        sn: nn.Module,
        tau_pre: float,
        tau_post: float,
        tau_trace: float,
        f_pre: Callable = lambda x: x,
        f_post: Callable = lambda x: x,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.__init__-cn>` | :ref:`English <MSTDPETLearner.__init__-en>`

        ----

        .. _MSTDPETLearner.__init__-cn:

        * **中文**

        局部突触可塑性学习器，支持单步 Linear，输入/输出为 [I]/[O]。显式监控指定突触的输入和指定模块的输出，不推断相邻神经元。只更新
        weight，不更新 bias。状态由输入初始化；reset() 清空状态和记录，不修改权重和启停状态；close() 永久释放钩子。

        :param step_mode: 单步为 "s"；不支持多步。
        :type step_mode: str
        :param synapse: 待更新突触，使用浮点权重。
        :type synapse: torch.nn.Linear
        :param sn: 输出实际 post 脉冲的模块；活动应与权重使用相同 dtype/device。
        :type sn: torch.nn.Module
        :param tau_pre: 迹时间常数，单位为时间步，有限且 > 0；使用 exp(-1/tau) 衰减。
        :type tau_pre: float
        :param tau_post: 迹时间常数，单位为时间步，有限且 > 0；使用 exp(-1/tau) 衰减。
        :type tau_post: float
        :param tau_trace: eligibility trace 时间常数，单位为时间步，有限且 > 0。
        :type tau_trace: float
        :param f_pre: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: 权重调制函数，默认恒等映射；返回与权重形状兼容的张量。
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: 时间常数或 step_mode 不合法。
        :raises NotImplementedError: 突触类型或卷积配置不受支持。

        ----

        .. _MSTDPETLearner.__init__-en:

        * **English**

        Local synaptic plasticity learner supporting single-step Linear with [I]/[O]
        spikes. Explicitly monitors the supplied synapse input and module output; no
        adjacent neuron is inferred. Updates weight, not bias. States materialize from
        activity. reset() clears states/records without changing weights or enablement;
        close() permanently releases hooks.

        :param step_mode: "s" for single-step; multi-step is unsupported.
        :type step_mode: str
        :param synapse: Synapse to update, with floating weights.
        :type synapse: torch.nn.Linear
        :param sn: Module producing actual post spikes; activity should match weight dtype/device.
        :type sn: torch.nn.Module
        :param tau_pre: Trace time constant in time steps, finite and > 0; decay exp(-1/tau).
        :type tau_pre: float
        :param tau_post: Trace time constant in time steps, finite and > 0; decay exp(-1/tau).
        :type tau_post: float
        :param tau_trace: Eligibility-trace time constant in time steps, finite and > 0.
        :type tau_trace: float
        :param f_pre: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_pre: Callable[[torch.Tensor], torch.Tensor]
        :param f_post: Weight modulation, identity by default; returns a tensor compatible with the
            weight shape.
        :type f_post: Callable[[torch.Tensor], torch.Tensor]
        :raises ValueError: Invalid time constants or step_mode.
        :raises NotImplementedError: Unsupported synapse type or convolution configuration.
        """

        functional_learning._check_time_constants(
            tau_pre=tau_pre, tau_post=tau_post, exponential=True
        )
        if step_mode != "s":
            raise ValueError("Unsupported step_mode: " + str(step_mode))
        if not isinstance(synapse, nn.Linear):
            raise NotImplementedError(
                "Unsupported plasticity synapse: " + str(type(synapse))
            )
        functional_learning._check_time_constants(tau_trace=tau_trace, exponential=True)
        super().__init__()
        self.step_mode = step_mode
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.tau_trace = tau_trace
        base._check_stateless(f_pre, "f_pre")
        base._check_stateless(f_post, "f_post")
        self.f_pre = f_pre
        self.f_post = f_post
        self.synapse = synapse
        self.in_spike_monitor = monitor.InputMonitor(
            synapse, function_on_input=torch.Tensor.detach
        )
        self.out_spike_monitor = monitor.OutputMonitor(
            sn, function_on_output=torch.Tensor.detach
        )

        self.register_memory("trace_pre", None)
        self.register_memory("trace_post", None)
        self.register_memory("trace_e", None)
        self.register_memory("eligibility", None)

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.reset-cn>` | :ref:`English <MSTDPETLearner.reset-en>`

        ----

        .. _MSTDPETLearner.reset-cn:

        * **中文**

        清空所有学习状态和活动记录，不修改权重、梯度、记录启停状态或已关闭状态。


        ----

        .. _MSTDPETLearner.reset-en:

        * **English**

        Clears all learning states and activity records without changing weights,
        gradients, recording enablement or closed status.
        """
        super().reset()
        self.in_spike_monitor.clear_recorded_data()
        self.out_spike_monitor.clear_recorded_data()

    def disable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.disable-cn>` | :ref:`English <MSTDPETLearner.disable-en>`

        ----

        .. _MSTDPETLearner.disable-cn:

        * **中文**

        停止后续记录，不清空已有状态或记录，不移除钩子。


        ----

        .. _MSTDPETLearner.disable-en:

        * **English**

        Stops subsequent recording without clearing states/records or removing hooks.
        """
        self.in_spike_monitor.disable()
        self.out_spike_monitor.disable()

    def enable(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.enable-cn>` | :ref:`English <MSTDPETLearner.enable-en>`

        ----

        .. _MSTDPETLearner.enable-cn:

        * **中文**

        启用后续记录，不清空已有状态或记录；已关闭的学习器不能重新启用。

        :raises RuntimeError: 学习器已关闭。

        ----

        .. _MSTDPETLearner.enable-en:

        * **English**

        Enables subsequent recording without clearing states/records; a closed learner
        cannot be re-enabled.

        :raises RuntimeError: The learner is closed.
        """

        _check_open(self)
        self.in_spike_monitor.enable()
        self.out_spike_monitor.enable()

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]],
        states: tuple[object, ...],
        *,
        scale: float = 1.0,
    ) -> tuple[tuple[torch.Tensor], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.single_step_functional_forward-cn>` | :ref:`English <MSTDPETLearner.single_step_functional_forward-en>`

        ----

        .. _MSTDPETLearner.single_step_functional_forward-cn:

        * **中文**

        用上一步的 ``eligibility`` 更新 ``trace_e``，再乘以标量奖励得到权重增量。
        保留监控器的记录，不写入权重梯度。

        :param inputs: ``(pre, post, reward)``，活动形状与突触输入输出一致。
        :type inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]]
        :param states: ``(trace_pre, trace_post, trace_e, eligibility)``，初始值均为 ``None``。
            其后的突触状态原样返回。
        :type states: tuple[object, ...]
        :param scale: 仅缩放增量，默认为 1。
        :type scale: float
        :return: ``((delta_w,), next_states)``，增量与权重同形。
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: 活动、状态或奖励形状不匹配。

        ----

        .. _MSTDPETLearner.single_step_functional_forward-en:

        * **English**

        Update the eligibility trace from prior eligibility and apply a scalar reward.
        Leave monitor records and weight gradients unchanged.

        :param inputs: ``(pre, post, reward)`` with activities matching the synapse.
        :type inputs: tuple[torch.Tensor, torch.Tensor, Union[float, torch.Tensor]]
        :param states: ``(trace_pre, trace_post, trace_e, eligibility)``,
            initially all ``None``. Any following synapse states pass through unchanged.
        :type states: tuple[object, ...]
        :param scale: Scale only the update, default 1.
        :type scale: float
        :return: ``((delta_w,), next_states)`` with a weight-shaped update.
        :rtype: tuple[tuple[torch.Tensor], tuple[object, ...]]
        :raises ValueError: Incompatible activity, state or reward shapes.
        """
        pre, post, reward = inputs
        trace_pre, trace_post, trace_e, previous = states[:4]
        eligibility, (trace_pre, trace_post) = functional_learning.mstdpet_linear_step(
            pre,
            post,
            (
                _materialize_trace(trace_pre, pre),
                _materialize_trace(trace_post, post),
            ),
            self.synapse.weight.detach(),
            tau_pre=self.tau_pre,
            tau_post=self.tau_post,
            f_pre=self.f_pre,
            f_post=self.f_post,
        )
        reward = torch.as_tensor(
            reward, device=self.synapse.weight.device, dtype=self.synapse.weight.dtype
        ).detach()
        if reward.ndim != 0:
            raise ValueError("MSTDPET reward must be scalar.")
        for state in (previous, trace_e):
            if state is not None and state.shape != self.synapse.weight.shape:
                raise ValueError("Eligibility state shape differs from weight.")
        if previous is None:
            previous = torch.zeros_like(eligibility)
        if trace_e is None:
            trace_e = torch.zeros_like(eligibility)
        delta_w, trace_e = functional_learning.mstdpet_reward_step(
            reward,
            previous,
            trace_e,
            tau_trace=self.tau_trace,
        )
        return (delta_w if scale == 1.0 else delta_w * scale,), (
            trace_pre,
            trace_post,
            trace_e,
            eligibility,
            *states[4:],
        )

    def step(
        self,
        reward: Union[float, torch.Tensor],
        on_grad: bool = True,
        scale: float = 1.0,
    ) -> Optional[torch.Tensor]:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.step-cn>` | :ref:`English <MSTDPETLearner.step-en>`

        ----

        .. _MSTDPETLearner.step-cn:

        * **中文**

        每次处理一对活动记录。先将 ``trace_e`` 乘以 ``exp(-1 / tau_trace)``，
        再加上 ``eligibility[t-1] / tau_trace``。更新量等于本步奖励乘以更新后的 ``trace_e``。
        第一步的更新量为零。若奖励在最后一次前向之后才到达，需再运行一步前向。

        在 ``torch.no_grad()`` 下计算。成功后更新学习器的迹并清空记录。
        若没有记录，返回 ``None``，状态保持不变。记录数量或形状错误时保留记录和原状态。
        此调用不直接修改权重。更新量与权重的形状、数据类型和设备一致。

        :param reward: 标量奖励。
        :type reward: Union[float, torch.Tensor]
        :param on_grad: 默认为 ``True``，从 ``weight.grad`` 中减去缩放后的更新量。
            设为 ``False`` 时只返回更新量。
        :type on_grad: bool
        :param scale: 更新量乘数，默认 1；不改变 trace 的推进。
        :type scale: float
        :return: ``on_grad=False`` 且有记录时返回缩放后的更新量，否则返回 ``None``。
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: 学习器已关闭、记录数量不一致，或同一次调用有多对活动记录。
        :raises ValueError: 活动、状态或奖励形状不合法。

        ----

        .. _MSTDPETLearner.step-en:

        * **English**

        Process one pair of records. Multiply ``trace_e`` by ``exp(-1 / tau_trace)``
        and add ``eligibility[t-1] / tau_trace``. Multiply the updated trace by
        the current reward to obtain the weight update.
        The first update is zero. A reward arriving after the final activity
        requires one more forward step.

        Compute under ``torch.no_grad()``. On success, update the learner's traces
        and clear the records. With no records, return ``None`` without advancing
        state. Record count or shape errors leave the records and states intact.
        The update matches the weight's shape, dtype and device. The weights
        themselves stay unchanged.

        :param reward: Scalar reward.
        :type reward: Union[float, torch.Tensor]
        :param on_grad: By default, subtract the scaled update from ``weight.grad``.
            With ``False``, return the update without changing the gradient.
        :type on_grad: bool
        :param scale: Update multiplier, 1 by default; does not change trace advancement.
        :type scale: float
        :return: Update if on_grad=False and records exist; otherwise None.
        :rtype: Optional[torch.Tensor]
        :raises RuntimeError: The learner is closed, record counts differ, or more than
            one activity pair is pending.
        :raises ValueError: Invalid activity, state or reward shape.
        """

        return _step_records(self, on_grad, scale, reward)

    def close(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MSTDPETLearner.close-cn>` | :ref:`English <MSTDPETLearner.close-en>`

        ----

        .. _MSTDPETLearner.close-cn:

        * **中文**

        永久移除钩子，清空活动记录和所有学习状态，不修改权重或梯度。重复调用安全；关闭后 enable() 和 step() 抛出
        RuntimeError，继续学习需重新创建学习器。


        ----

        .. _MSTDPETLearner.close-en:

        * **English**

        Permanently removes hooks and clears records and all learning states without
        changing weights or gradients. Idempotent; enable() and step() raise
        RuntimeError afterwards. Create a new learner to resume.
        """
        self.in_spike_monitor.close()
        self.out_spike_monitor.close()
        self.reset()
