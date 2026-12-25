from typing import Optional

import torch

from .. import functional, surrogate
from .base_node import BaseNode, NonSpikingBaseNode, SimpleBaseNode


__all__ = ["SimpleLIFNode", "LIFNode", "NonSpikingLIFNode"]


class SimpleLIFNode(SimpleBaseNode):
    def __init__(
        self,
        tau: float,
        decay_input: bool,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = False,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SimpleLIFNode.__init__-cn>` | :ref:`English <SimpleLIFNode.__init__-en>`

        ----

        .. _SimpleLIFNode.__init__-cn:

        * **中文**

        基于 :class:`SimpleBaseNode` 充电-放电-重置接口的纯 PyTorch LIF 实现。

        :param tau: 膜电位时间常数（详见 :class:`LIFNode`）
        :type tau: float
        :param decay_input: 输入是否参与衰减（详见 :class:`LIFNode`）
        :type decay_input: bool
        :param v_threshold: 神经元的阈值电压（详见父类）
        :type v_threshold: float
        :param v_reset: 神经元的重置电压；为 ``None`` 时使用软重置，充电时膜电位向 0 衰减（详见父类）
        :type v_reset: Optional[float]
        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: 是否将 reset 过程的计算图分离
        :type detach_reset: bool
        :param step_mode: 步进模式，可为 ``"s"`` 或 ``"m"``
        :type step_mode: str

        ----

        .. _SimpleLIFNode.__init__-en:

        * **English**

        A pure-PyTorch LIF implementation built on the charge-fire-reset interface
        of :class:`SimpleBaseNode`.

        :param tau: Membrane time constant (see :class:`LIFNode`)
        :type tau: float
        :param decay_input: Whether input participates in decay (see :class:`LIFNode`)
        :type decay_input: bool
        :param v_threshold: Threshold voltage of the neuron (see parent)
        :type v_threshold: float
        :param v_reset: Reset voltage of the neuron; ``None`` selects soft reset
            and the charge decays toward 0 (see parent)
        :type v_reset: Optional[float]
        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.Sigmoid()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: Whether to detach reset graph in backward
        :type detach_reset: bool
        :param step_mode: Step mode, either ``"s"`` or ``"m"``
        :type step_mode: str
        """
        super().__init__(
            v_threshold, v_reset, surrogate_function, detach_reset, step_mode
        )
        self.tau = tau
        self.decay_input = decay_input

    def neuronal_charge(self, x: torch.Tensor) -> None:
        r"""
        **API Language** - :ref:`中文 <SimpleLIFNode.neuronal_charge-cn>` | :ref:`English <SimpleLIFNode.neuronal_charge-en>`

        ----

        .. _SimpleLIFNode.neuronal_charge-cn:

        * **中文**

        根据单步输入更新膜电位 ``self.v``。当 ``v_reset`` 为 ``None`` 时（软重置），
        充电方程中的 :math:`V_{reset}` 取 ``0``。

        若 ``decay_input == True``：

        .. math::
            H[t] = V[t-1] + \frac{1}{\tau}(X[t] - (V[t-1] - V_{reset}))

        若 ``decay_input == False``：

        .. math::
            H[t] = V[t-1] - \frac{1}{\tau}(V[t-1] - V_{reset}) + X[t]

        :param x: 单步输入张量
        :type x: torch.Tensor

        ----

        .. _SimpleLIFNode.neuronal_charge-en:

        * **English**

        Update membrane potential ``self.v`` from a single-step input. When
        ``v_reset`` is ``None`` (soft reset), :math:`V_{reset}` is taken as ``0``.

        If ``decay_input == True``:

        .. math::
            H[t] = V[t-1] + \frac{1}{\tau}(X[t] - (V[t-1] - V_{reset}))

        If ``decay_input == False``:

        .. math::
            H[t] = V[t-1] - \frac{1}{\tau}(V[t-1] - V_{reset}) + X[t]

        :param x: Single-step input tensor
        :type x: torch.Tensor
        """
        v_reset = 0.0 if self.v_reset is None else self.v_reset
        if self.decay_input:
            self.v = self.v + (v_reset - self.v + x) / self.tau
        else:
            self.v = self.v + (v_reset - self.v) / self.tau + x


class LIFNode(BaseNode):
    def __init__(
        self,
        tau: float = 2.0,
        decay_input: bool = True,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = False,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        """
        **API Language** - :ref:`中文 <LIFNode.__init__-cn>` | :ref:`English <LIFNode.__init__-en>`

        ----

        .. _LIFNode.__init__-cn:

        * **中文**

        Leaky Integrate-and-Fire 神经元模型，可以看作是带漏电的积分器。其阈下神经动力学方程为：

        若 ``decay_input == True``:

            .. math::
                H[t] = V[t-1] + \\frac{1}{\\tau}(X[t] - (V[t-1] - V_{reset}))

        若 ``decay_input == False``:

            .. math::
                H[t] = V[t-1] - \\frac{1}{\\tau}(V[t-1] - V_{reset}) + X[t]

        :param tau: 膜电位时间常数
        :type tau: float

        :param decay_input: 输入是否也会参与衰减
        :type decay_input: bool

        :param v_threshold: 神经元的阈值电压
        :type v_threshold: float

        :param v_reset: 神经元的重置电压。如果不为 ``None``，当神经元释放脉冲后，电压会被重置为 ``v_reset``；
            如果设置为 ``None``，当神经元释放脉冲后，电压会被减去 ``v_threshold``
        :type v_reset: Optional[float]

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param detach_reset: 是否将 reset 过程的计算图分离
        :type detach_reset: bool

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        :param store_v_seq: 在使用 ``step_mode = 'm'`` 时，给与 ``shape = [T, N, *]`` 的输入后，是否保存中间过程的 ``shape = [T, N, *]``
            的各个时间步的电压值 ``self.v_seq`` 。设置为 ``False`` 时计算完成后只保留最后一个时刻的电压，即 ``shape = [N, *]`` 的 ``self.v`` 。
            通常设置成 ``False`` ，可以节省内存。在使用 ``step_mode = 's'`` 时，每个时间步结束后的电压会被追加到 ``self.v_seq`` ，
            直到调用 ``reset()`` ；每一步都会复制整个序列，因此该选项主要用于监控和调试
        :type store_v_seq: bool

        ----

        .. _LIFNode.__init__-en:

        * **English**

        The Leaky Integrate-and-Fire neuron, which can be seen as a leaky integrator.
        The subthreshold neural dynamics of it is as followed:

        If ``decay_input == True``:

            .. math::
                H[t] = V[t-1] + \\frac{1}{\\tau}(X[t] - (V[t-1] - V_{reset}))

        If ``decay_input == False``:

            .. math::
                H[t] = V[t-1] - \\frac{1}{\\tau}(V[t-1] - V_{reset}) + X[t]

        :param tau: membrane time constant
        :type tau: float

        :param decay_input: whether the input will decay
        :type decay_input: bool

        :param v_threshold: threshold of this neurons layer
        :type v_threshold: float

        :param v_reset: reset voltage of this neurons layer. If not ``None``, the neuron's voltage will be set to ``v_reset``
            after firing a spike. If ``None``, the neuron's voltage will subtract ``v_threshold`` after firing a spike
        :type v_reset: Optional[float]

        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.Sigmoid()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param detach_reset: whether detach the computation graph of reset in backward
        :type detach_reset: bool

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str

        :param store_v_seq: when using ``step_mode = 'm'`` and given input with ``shape = [T, N, *]``, this option controls
            whether storing the voltage at each time-step to ``self.v_seq`` with ``shape = [T, N, *]``. If set to ``False``,
            only the voltage at last time-step will be stored to ``self.v`` with ``shape = [N, *]``, which can reduce the
            memory consumption. When using ``step_mode = 's'``, the voltage after each time-step is appended to
            ``self.v_seq`` until ``reset()`` is called; every step copies the whole sequence, so this option is meant for
            monitoring and debugging
        :type store_v_seq: bool
        """
        assert isinstance(tau, float) and tau > 1.0

        super().__init__(
            v_threshold,
            v_reset,
            surrogate_function,
            detach_reset,
            step_mode=step_mode,
            store_v_seq=store_v_seq,
        )

        self.tau = tau
        self.decay_input = decay_input

    def extra_repr(self):
        return super().extra_repr() + f", tau={self.tau}"

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x = inputs[0]
        v = states[0]

        spike, v = functional.lif_step(
            x,
            v,
            self.tau,
            self.decay_input,
            self.v_threshold,
            self.v_reset,
            self.surrogate_function,
            self.detach_reset,
        )
        return (spike,), (v, *states[1:])

    def _multi_step(self, inputs, states, store_v_seq, **kwargs):
        v = states[0]
        spikes, v, trace = functional.lif_multi_step(
            inputs[0],
            v,
            self.tau,
            self.decay_input,
            self.v_threshold,
            self.v_reset,
            self.surrogate_function,
            self.detach_reset,
            store_v_seq,
            neuron_storage=None
            if self._neuron_precision is None
            else self._neuron_precision[0],
            neuron_fwd="fp32"
            if self._neuron_precision is None
            else self._neuron_precision[1],
            neuron_bwd="fp32"
            if self._neuron_precision is None
            else self._neuron_precision[2],
        )
        return (spikes,), (v, *states[1:]), trace


class NonSpikingLIFNode(NonSpikingBaseNode):
    def __init__(self, tau: float = 2.0, decode: Optional[str] = None):
        """Non-spiking version of :class:`LIFNode` that outputs continuous-valued membrane potentials instead of spikes.
        See also: :class:`spikingjelly.activation_based.layer.misc.SynapseFilter`.

        :param tau: 膜电位时间常数
        :type tau: float
        :param decode: 解码方式
        :type decode: Optional[str]

        :param tau: Membrane time constant
        :type tau: float
        :param decode: Decoding method
        :type decode: Optional[str]
        """
        super().__init__(decode)

        self.tau = tau

    def neuronal_charge(self, x: torch.Tensor):
        self.v = self.v + (x - self.v) / self.tau
