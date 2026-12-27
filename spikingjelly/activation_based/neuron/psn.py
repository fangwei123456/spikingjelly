import math
from typing import Optional

import torch
import torch.nn as nn

from .. import base, functional, surrogate


__all__ = ["PSN", "MaskedPSN", "SlidingPSN"]


class PSN(nn.Module, base.MultiStepModule):
    def __init__(
        self,
        T: int,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <PSN.__init__-cn>` | :ref:`English <PSN.__init__-en>`

        ----

        .. _PSN.__init__-cn:

        * **中文**

        并行脉冲神经元（Parallel Spiking Neuron，PSN），由 `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_ 提出。神经元动力学定义如下：

        .. math::
            :nowrap:

            \begin{align*}
            H &= WX, \qquad W \in \mathbb{R}^{T \times T}, X \in \mathbb{R}^{T \times N} \\
            S &= \Theta(H - B), \qquad B \in \mathbb{R}^{T}, S \in \{0, 1\}^{T \times N}
            \end{align*}

        其中 :math:`W` 是可学习的权重矩阵，:math:`B` 是可学习的阈值。

        .. admonition:: 注意
            :class: note

            PSN 仅支持多步模式。

        :param T: 时间步数
        :type T: int

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.ATan()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        ----

        .. _PSN.__init__-en:

        * **English**

        The Parallel Spiking Neuron (PSN), proposed in `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_. The neuronal dynamics are defined as:

        .. math::
            :nowrap:

            \begin{align*}
            H &= WX, \qquad W \in \mathbb{R}^{T \times T}, X \in \mathbb{R}^{T \times N} \\
            S &= \Theta(H - B), \qquad B \in \mathbb{R}^{T}, S \in \{0, 1\}^{T \times N}
            \end{align*}

        where :math:`W` is the learnable weight matrix, and :math:`B` is the learnable threshold.

        .. admonition:: Note
            :class: note

            The PSN only supports the multi-step mode.

        :param T: the number of time-steps
        :type T: int

        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.ATan()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
"""
        super().__init__()
        self.T = T
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()
        self.surrogate_function = surrogate_function
        weight = torch.zeros([T, T])
        bias = torch.zeros([T, 1])

        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.constant_(self.bias, -1.0)

    def forward(self, x_seq: torch.Tensor):
        # x_seq.shape = [T, N, *]
        h_seq = torch.addmm(self.bias, self.weight, x_seq.flatten(1))
        spike_seq = self.surrogate_function(h_seq)
        return spike_seq.view(x_seq.shape)

    def extra_repr(self) -> str:
        return f"T={self.T}"


class MaskedPSN(base.MemoryModule):
    def __init__(
        self,
        k: int,
        T: int,
        lambda_init: float = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <MaskedPSN.__init__-cn>` | :ref:`English <MaskedPSN.__init__-en>`

        ----

        .. _MaskedPSN.__init__-cn:

        * **中文**

        Masked Parallel Spiking Neuron，由 `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_ 提出。神经元动力学定义如下：

        .. math::
            :nowrap:

            \begin{align*}
            H &= (W \cdot {M}_{k})X, \qquad W \in \mathbb{R}^{T \times T}, {M}_{k} \in \mathbb{R}^{T \times T}, X \in \mathbb{R}^{T \times N} \\
            S &= \Theta(H - B), \qquad B \in \mathbb{R}^{T}, S \in \{0, 1\}^{T \times N}
            \end{align*}

        其中 :math:`W` 是可学习权重矩阵，:math:`B` 是可学习阈值，:math:`{M}_{k}` 定义为：

        .. math::
            {M}_{k}[i][j] = \begin{cases}
                1, & j \leq i \leq j + k - 1 \\
                0, & \mathrm{otherwise}
            \end{cases}.

        :math:`\lambda` 用于调节逐步掩码过程：

        .. math::
            M_{k}(\lambda) = \lambda \cdot M_{k} + (1 - \lambda) \cdot J,

        其中 :math:`J` 为全 1 矩阵。用户可以在训练中通过 ``self.lambda_ = ...`` 设置 :math:`\lambda`。

        .. admonition:: 注意
            :class: note

            Masked PSN 支持单步模式和多步模式，但多步模式比单步模式快得多。

        :param k: Masked PSN 的阶数
        :type k: int

        :param T: 时间步数
        :type T: int

        :param lambda_init: :math:`\lambda` 的初始值，用于调节逐步掩码过程
        :type lambda_init: float

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.ATan()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        ----

        .. _MaskedPSN.__init__-en:

        * **English**

        Masked Parallel Spiking Neuron (Masked PSN), proposed in `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_. The neuronal dynamics are defined as:

        .. math::
            :nowrap:

            \begin{align*}
            H &= (W \cdot {M}_{k})X, \qquad W \in \mathbb{R}^{T \times T}, {M}_{k} \in \mathbb{R}^{T \times T}, X \in \mathbb{R}^{T \times N} \\
            S &= \Theta(H - B), \qquad B \in \mathbb{R}^{T}, S \in \{0, 1\}^{T \times N}
            \end{align*}

        where :math:`W` is the learnable weight matrix, :math:`B` is the learnable threshold, and :math:`{M}_{k}` is defined as:

        .. math::
            {M}_{k}[i][j] = \begin{cases}
                1, & j \leq i \leq j + k - 1 \\
                0, & \mathrm{otherwise}
            \end{cases}.

        :math:`\lambda` is used to adjust the progressive masking process:

        .. math::
            M_{k}(\lambda) = \lambda \cdot M_{k} + (1 - \lambda) \cdot J,

        where :math:`J` is an all-one matrix. Users can set :math:`\lambda` during training by calling ``self.lambda_ = ...``.

        .. admonition:: Note
            :class: note

            The masked PSN supports both single-step and multi-step mode. Multi-step mode is much faster than single-step mode.

        :param k: the order of the Masked PSN
        :type k: int

        :param T: the number of time-steps
        :type T: int

        :param lambda_init: the initial value of :math:`\lambda` to adjust the progressive masking process
        :type lambda_init: float

        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.ATan()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str
"""
        super().__init__()
        self.register_memory("time_step", 0)
        self.register_memory("queue", base.TensorQueue())
        self.step_mode = step_mode
        self.k = k
        self.T = T
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()
        base._check_stateless(surrogate_function, "surrogate_function")
        self.surrogate_function = surrogate_function
        weight = torch.zeros([T, T])
        bias = torch.zeros([T, 1])
        self.register_buffer("_lambda_", torch.as_tensor(lambda_init))

        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(bias)

        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.constant_(self.bias, -1.0)

        mask1 = torch.ones([T, T])
        mask0 = torch.tril(mask1) * torch.triu(mask1, -(self.k - 1))
        self.register_buffer("mask0", mask0)
        self.register_buffer("mask1", mask1)

    @staticmethod
    def gen_masked_weight(
        lambda_: torch.Tensor,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
        weight: torch.Tensor,
    ):
        return (lambda_ * mask0 + (1.0 - lambda_) * mask1) * weight

    def masked_weight(self):
        if self.lambda_ >= 1.0:
            return self.weight * self.mask0
        else:
            return self.gen_masked_weight(
                self.lambda_, self.mask0, self.mask1, self.weight
            )

    def single_step_forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <MaskedPSN.single_step_forward-cn>` | :ref:`English <MaskedPSN.single_step_forward-en>`

        ----

        .. _MaskedPSN.single_step_forward-cn:

        * **中文**

        执行一次单步状态转移并返回脉冲。超过 ``T`` 时保留旧行为：先将输入推进
        ``queue``，再抛出异常；``time_step`` 不增加。

        :param x: 当前输入张量，形状为 ``[N, *]``。
        :type x: torch.Tensor
        :return: 与 ``x`` 同形状的脉冲张量。
        :rtype: torch.Tensor
        :raises ValueError: ``lambda_ < 1`` 时。
        :raises OverflowError: 调用次数超过 ``T`` 时。

        ----

        .. _MaskedPSN.single_step_forward-en:

        * **English**

        Run one state transition and return spikes. When the call exceeds
        ``T``, the input is first advanced into ``queue`` before the error;
        ``time_step`` does not increase.

        :param x: Current input tensor shaped ``[N, *]``.
        :type x: torch.Tensor
        :return: Spike tensor with the same shape as ``x``.
        :rtype: torch.Tensor
        :raises ValueError: If ``lambda_ < 1``.
        :raises OverflowError: If the call exceeds ``T``.
        """
        if self.lambda_ >= 1.0 and self.time_step + 1 > self.T:
            self.queue.append(x.flatten())
            if len(self.queue) > self.k:
                self.queue.pop(0)
        return super().single_step_forward(x)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x = inputs[0]
        time_step = states[0]
        if self.lambda_ < 1.0:
            raise ValueError(
                "The masked PSN can not work in single-step mode when k < 1!"
            )

        if time_step + 1 > self.T:
            raise OverflowError(
                f"The MaskedPSN(T={self.T}) has run {time_step + 1} time-steps!"
            )

        spike, time_step, queue = functional.masked_psn_step(
            x,
            time_step,
            tuple(states[1]),
            self.masked_weight(),
            self.bias,
            self.k,
            self.surrogate_function,
        )
        return (spike,), (time_step, list(queue))

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x_seq = inputs[0]
        # x_seq.shape = [T, N, *]
        assert x_seq.shape[0] == self.T
        h_seq = torch.addmm(self.bias, self.masked_weight(), x_seq.flatten(1))
        spike_seq = self.surrogate_function(h_seq).view(x_seq.shape)
        return (spike_seq,), (states[0], list(states[1]))

    @property
    def lambda_(self):
        return self._lambda_

    @lambda_.setter
    def lambda_(self, value: float):
        torch.fill_(self.lambda_, value)

    def extra_repr(self):
        return super().extra_repr() + f", lambda_={self.lambda_}, T={self.T}"


class SlidingPSN(base.MemoryModule):
    def __init__(
        self,
        k: int,
        exp_init: bool = True,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SlidingPSN.__init__-cn>` | :ref:`English <SlidingPSN.__init__-en>`

        ----

        .. _SlidingPSN.__init__-cn:

        * **中文**

        Sliding Parallel Spiking Neuron，由 `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_ 提出。神经元动力学定义如下：

        .. math::
            :nowrap:

            \begin{align*}
            H[t] &= \sum_{i=0}^{k-1} W_i \cdot X[t - k + 1 + i] \\
            S[t] &= \Theta(H[t] - B)
            \end{align*}

        其中 :math:`W = [W_0, W_1, ..., W_{k-1}] \in \mathbb{R}^{k}` 是可学习权重，:math:`B` 是可学习阈值。

        .. admonition:: 注意
            :class: note

            Sliding PSN 支持单步模式和多步模式，但多步模式比单步模式快得多。两种模式都使用并更新
            ``queue`` 中最近的 ``k`` 个输入，因此长序列可以分段输入；处理新的序列前需要调用 ``reset()``。

        :param k: Sliding PSN 的阶数，必须为正整数
        :type k: int

        :param exp_init: 如果为 ``True``，权重初始化为 ``(..., 1/4, 1/2, 1)``；如果为 ``False``，权重使用 Kaiming uniform 初始化
        :type exp_init: bool

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.ATan()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str
        :raises ValueError: 当 ``k <= 0`` 时。

        ----

        .. _SlidingPSN.__init__-en:

        * **English**

        Sliding Parallel Spiking Neuron (Sliding PSN), proposed in `Parallel Spiking Neurons with High Efficiency and Long-term Dependencies Learning Ability <https://arxiv.org/abs/2304.12760>`_. The neuronal dynamics are defined as:

        .. math::
            :nowrap:

            \begin{align*}
            H[t] &= \sum_{i=0}^{k-1} W_i \cdot X[t - k + 1 + i] \\
            S[t] &= \Theta(H[t] - B)
            \end{align*}

        where :math:`W = [W_0, W_1, ..., W_{k-1}] \in \mathbb{R}^{k}` is the learnable weight, and :math:`B` is the learnable threshold.

        .. admonition:: Note
            :class: note

            Sliding PSN supports both single-step and multi-step mode. Multi-step mode is much faster than single-step mode.
            Both modes use and update the last ``k`` inputs in ``queue``, so a long sequence can be passed in chunks.
            Call ``reset()`` before a new sequence.

        :param k: the order of the Sliding PSN, a positive integer
        :type k: int

        :param exp_init: if ``True``, the weight will be initialized as ``(..., 1/4, 1/2, 1)``; if ``False``, the weight will be initialized by Kaiming uniform
        :type exp_init: bool

        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.ATan()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str
        :raises ValueError: If ``k <= 0``.
        """

        super().__init__()
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        self.register_memory("queue", base.TensorQueue())
        self.step_mode = step_mode
        self.k = k
        if surrogate_function is None:
            surrogate_function = surrogate.ATan()
        base._check_stateless(surrogate_function, "surrogate_function")
        self.surrogate_function = surrogate_function

        if exp_init:
            weight = torch.ones([k])
            for i in range(k - 2, -1, -1):
                weight[i] = weight[i + 1] / 2.0
        else:
            weight = torch.ones([1, k])
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
            weight = weight[0]

        self.weight = nn.Parameter(weight)
        self.bias = nn.Parameter(torch.as_tensor(-1.0))

    def gen_gemm_weight(self, T: int, history: int = 0) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <SlidingPSN.gen_gemm_weight-cn>` | :ref:`English <SlidingPSN.gen_gemm_weight-en>`

        ----

        .. _SlidingPSN.gen_gemm_weight-cn:

        * **中文**

        生成多步模式的权重矩阵。矩阵乘以按时间排列的 ``history + T`` 个输入，得到最后 ``T`` 步的加权和。

        :param T: 输出的时间步数，必须为非负整数
        :type T: int
        :param history: 位于这 ``T`` 步之前的输入数量，必须为非负整数，默认为 ``0``
        :type history: int
        :return: shape 为 ``[T, history + T]`` 的矩阵，device 和 dtype 与 ``weight`` 相同
        :rtype: torch.Tensor

        ----

        .. _SlidingPSN.gen_gemm_weight-en:

        * **English**

        Build the weight matrix of the multi-step mode. Its product with ``history + T`` inputs in time order
        gives the weighted sums of the last ``T`` steps.

        :param T: the nonnegative number of output time-steps
        :type T: int
        :param history: the nonnegative number of inputs before these ``T`` steps, ``0`` by default
        :type history: int
        :return: a matrix shaped ``[T, history + T]``, with the device and dtype of ``weight``
        :rtype: torch.Tensor
        """
        weight = torch.zeros(
            [T, history + T], device=self.weight.device, dtype=self.weight.dtype
        )
        for i in range(T):
            end = history + i + 1
            length = min(end, self.k)
            weight[i, end - length : end] = self.weight[-length:]

        return weight

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        spike, queue = functional.sliding_psn_step(
            inputs[0],
            tuple(states[0]),
            self.weight,
            self.bias,
            self.surrogate_function,
        )
        return (spike,), (list(queue),)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x_seq = inputs[0]
        queue = list(states[0])
        x_flat = x_seq.flatten(1)
        # Queue the inputs themselves: rows of the concatenation below would keep
        # the graphs of all earlier calls alive.
        queue_next = (queue + list(x_flat[-self.k :]))[-self.k :]
        # The first outputs also depend on the last k - 1 inputs of earlier calls.
        history = queue[max(0, len(queue) - self.k + 1) :]
        if history:
            x_flat = torch.cat((torch.stack(history), x_flat))
        weight = self.gen_gemm_weight(x_seq.shape[0], len(history))
        h_seq = torch.addmm(self.bias, weight, x_flat).view(x_seq.shape)
        output = self.surrogate_function(h_seq)
        return (output,), (queue_next,)

    def extra_repr(self):
        return super().extra_repr() + f", order={self.k}"
