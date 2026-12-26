from typing import Optional

import torch

from .. import base, functional, surrogate
from .lif import LIFNode

__all__ = ["SLTTLIFNode"]


def _check_online_leaf(module: base.MemoryModule) -> None:
    for name, child in module.named_modules():
        if name and isinstance(child, base.MemoryModule):
            raise ValueError(
                f"{module._get_name()} cannot contain MemoryModule {name!r}. "
                "Place stateful operations outside the online layer."
            )


def _check_online_states(module: base.MemoryModule, states: tuple[object, ...]) -> None:
    expected = len(module._memories)
    if len(states) != expected:
        raise ValueError(
            f"{module._get_name()} expected {expected} states, got {len(states)}."
        )
    if not isinstance(states[0], (float, torch.Tensor)):
        raise ValueError("The voltage must be a float or a tensor.")


class SLTTLIFNode(LIFNode, base.SingleStepModule):
    def __init__(
        self,
        tau: float = 2.0,
        decay_input: bool = True,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = True,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SLTTLIFNode.__init__-cn>` | :ref:`English <SLTTLIFNode.__init__-en>`

        ----

        .. _SLTTLIFNode.__init__-cn:

        * **中文**

        用于 SLTT 训练的单步 LIF 神经元。该类继承 :class:`LIFNode` 的放电行为，
        仅支持 ``step_mode='s'``，并通过截断时间梯度来降低训练的时间与显存开销。

        SLTT LIF 神经元模型，来源于
        `Towards Memory- and Time-Efficient Backpropagation for Training Spiking Neural Networks
        <https://arxiv.org/pdf/2302.14311.pdf>`_。
        该模型在正向传播过程中与 Leaky Integrate-and-Fire（LIF）神经元相同，
        通过截断时间梯度实现更高的时间与显存效率。

        :param tau: 膜电位时间常数
        :type tau: float

        :param decay_input: 输入是否也会参与衰减
        :type decay_input: bool

        :param v_threshold: 神经元的阈值电压
        :type v_threshold: float

        :param v_reset: 神经元的重置电压。如果不为 ``None`` ，当神经元释放脉冲后，
            电压会被重置为 ``v_reset`` ；如果设置为 ``None`` ，当神经元释放脉冲后，
            电压会被减去 ``v_threshold``
        :type v_reset: Optional[float]

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param detach_reset: 是否将 reset 过程的计算图分离。
            只影响经过当前步重置后电压的梯度
        :type detach_reset: bool

        :param step_mode: 步进模式。为了保证神经元的显存占用较小，仅支持 ``'s'`` （单步）
        :type step_mode: str


        :param store_v_seq: 传递给 :class:`LIFNode` 的参数。本类仅支持单步模式，设置为
            ``True`` 时每个时间步结束后的电压会被追加到 ``self.v_seq`` ，直到调用
            ``reset()`` ；每一步都会复制整个序列，因此该选项主要用于监控和调试
        :type store_v_seq: bool
        :raises ValueError: 替代函数包含 ``MemoryModule``，或步进模式不是单步。

        ----

        .. _SLTTLIFNode.__init__-en:

        * **English**

        Single-step LIF neuron for SLTT training. This class inherits the firing
        behavior of :class:`LIFNode` but only supports ``step_mode='s'``. It
        reduces training time and memory cost by truncating
        temporal gradients.

        SLTT LIF neuron, proposed in
        `Towards Memory- and Time-Efficient Backpropagation for Training Spiking Neural Networks
        <https://arxiv.org/pdf/2302.14311.pdf>`_.
        The forward propagation of this neuron is identical to that of the
        Leaky Integrate-and-Fire (LIF) neuron, while it truncates temporal gradients to enable more
        memory- and time-efficient training.

        :param tau: membrane time constant
        :type tau: float

        :param decay_input: whether the input will decay
        :type decay_input: bool

        :param v_threshold: threshold voltage of the neuron
        :type v_threshold: float

        :param v_reset: reset voltage of the neuron. If not ``None``, the membrane
            potential will be reset to ``v_reset`` after firing a spike.
            If ``None``, the membrane potential will subtract ``v_threshold``
            after firing a spike
        :type v_reset: Optional[float]

        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.Sigmoid()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param detach_reset: whether to detach the computation graph of the reset
            operation in backward propagation. Only affects gradients through
            the current post-reset voltage.
        :type detach_reset: bool

        :param step_mode: step mode. To guarantee memory-efficient computation,
            only ``'s'`` (single-step) mode is supported
        :type step_mode: str


        :param store_v_seq: forwarded to :class:`LIFNode`. This class only supports
            single-step mode, so when ``True`` the voltage after each time-step is
            appended to ``self.v_seq`` until ``reset()`` is called; every step copies
            the whole sequence, so this option is meant for monitoring and debugging
        :type store_v_seq: bool
        :raises ValueError: The surrogate contains a ``MemoryModule`` or the step
            mode is not single-step.
        """
        super().__init__(
            tau,
            decay_input,
            v_threshold,
            v_reset,
            surrogate_function,
            detach_reset,
            step_mode,
            store_v_seq,
        )
        _check_online_leaf(self)

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        r"""
        **API Language** - :ref:`中文 <sltt-state-cn>` | :ref:`English <sltt-state-en>`

        ----

        .. _sltt-state-cn:

        * **中文**

        校验登记数量并按电流初始化电压，不修改托管状态。

        :param inputs: 单步电流元组，电流形状为 ``[N, ...]``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 按登记顺序排列的状态，首项为电压初值或张量。
        :type states: tuple[object, ...]
        :param step_mode: 单步模式 ``"s"``。
        :type step_mode: str
        :return: 与电流形状、设备和类型匹配的电压，后接其余原状态。
        :rtype: tuple[object, ...]
        :raises ValueError: 登记数量、电压类型或形状不匹配。

        ----

        .. _sltt-state-en:

        * **English**

        Check the registered count and materialize voltage without updating memory.

        :param inputs: Tuple containing a single current of shape ``[N, ...]``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: States in registration order, with initial voltage or tensor first.
        :type states: tuple[object, ...]
        :param step_mode: Single-step mode ``"s"``.
        :type step_mode: str
        :return: Voltage matching the current shape, device and dtype, followed by
            the remaining states unchanged.
        :rtype: tuple[object, ...]
        :raises ValueError: State count, voltage type or shape mismatch.
        """
        _check_online_states(self, states)
        return super().materialize_states(inputs, states, step_mode)

    def _multi_step(self, inputs, states, store_v_seq, **kwargs):
        raise ValueError(f"{self._get_name()} only supports single-step execution.")

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <sltt-step-cn>` | :ref:`English <sltt-step-en>`

        ----

        .. _sltt-step-cn:

        * **中文**

        从显式电压计算一步，不写入托管状态或电压历史。训练时分离传入电压，
        保留当前输入的梯度。评估时按硬阈值发放。

        :param inputs: 单步电流张量元组，形状为 ``[N, ...]``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 按登记顺序排列的状态。首项为浮点电压初值或与电流同形的张量。
        :type states: tuple[object, ...]
        :param kwargs: 保留的关键字参数，本转移不使用。
        :type kwargs: object
        :return: 脉冲元组与更新后的状态元组。脉冲和电压的形状与电流一致。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 登记数量、电压类型或形状不匹配。

        ----

        .. _sltt-step-en:

        * **English**

        Advance the explicit voltage without writing managed state or history.
        Training detaches the incoming voltage and retains current input gradients.
        Evaluation uses a hard threshold.

        :param inputs: Tuple containing the step current of shape ``[N, ...]``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Registered states in order, starting with a float initial
            voltage or a tensor matching the current shape.
        :type states: tuple[object, ...]
        :param kwargs: Additional keywords, unused by this transition.
        :type kwargs: object
        :return: Spike tuple and updated state tuple. Spikes and voltage have
            the same shape as the current.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: State count, voltage type or shape mismatch.
        """
        _check_online_states(self, states)
        (x,) = inputs
        v = super().materialize_states(inputs, states, "s")[0]
        spike, v = functional.lif_step(
            x,
            v.detach() if self.training else v,
            self.tau,
            self.decay_input,
            self.v_threshold,
            self.v_reset,
            self.surrogate_function if self.training else surrogate.heaviside,
            self.detach_reset,
        )
        return (spike,), (v, *states[1:])
