import random
from abc import abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import base, functional, neuron, surrogate


def _population_parameters(obs_dim, pop_dim, mean_range, std):
    mean = torch.linspace(mean_range[0], mean_range[1], pop_dim)
    mean = mean.expand(1, obs_dim, pop_dim).clone()
    return nn.Parameter(mean), nn.Parameter(torch.full_like(mean, std))


def _population_activity(obs, obs_dim, mean, std):
    obs = obs.view(-1, obs_dim, 1)
    return torch.exp(-0.5 * ((obs - mean) / std).square()).flatten(1)


class StatelessEncoder(nn.Module, base.StepModule):
    def __init__(self, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <StatelessEncoder.__init__-cn>` | :ref:`English <StatelessEncoder.__init__-en>`

        ----

        .. _StatelessEncoder.__init__-cn:

        * **中文**

        无状态编码器的基类。请使用具体子类，如 :class:`PoissonEncoder`。
        每次调用 ``encoder(x)`` 都会对当前输入 ``x`` 进行编码。

        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _StatelessEncoder.__init__-en:

        * **English**

        Base class for stateless encoders. Use a concrete subclass such as
        :class:`PoissonEncoder`. Each call to ``encoder(x)`` encodes the current input.

        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str
        """
        super().__init__()
        self.step_mode = step_mode

    @abstractmethod
    def forward(self, x: torch.Tensor):
        r"""
        **API Language** - :ref:`中文 <StatelessEncoder.forward-cn>` | :ref:`English <StatelessEncoder.forward-en>`

        ----

        .. _StatelessEncoder.forward-cn:

        * **中文**

        编码函数，将输入 ``x`` 编码为脉冲 ``spike`` 。

        :param x: 输入数据
        :type x: torch.Tensor
        :return: 脉冲张量，形状与 ``x.shape`` 相同
        :rtype: torch.Tensor

        ----

        .. _StatelessEncoder.forward-en:

        * **English**

        Encode the input ``x`` as spikes.

        :param x: input data
        :type x: torch.Tensor
        :return: spike, whose shape is same with ``x.shape``
        :rtype: torch.Tensor
        """
        raise NotImplementedError


class StatefulEncoder(base.MemoryModule):
    def __init__(self, T: int, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <StatefulEncoder.__init__-cn>` | :ref:`English <StatefulEncoder.__init__-en>`

        ----

        .. _StatefulEncoder.__init__-cn:

        * **中文**

        有状态编码器的基类。在单步模式下，具体子类首次调用时将 ``x`` 编码为
        脉冲序列 ``spike``。从 ``t = 0`` 开始，第 ``t`` 次调用返回 ``spike[t % T]``。
        调用 ``reset()`` 清空序列和计数器，下次调用时重新编码。

        :param T: 编码周期，单位为时间步，须为正整数
        :type T: int

        :param step_mode: 步进模式，``'s'`` 表示单步（默认），``'m'`` 表示多步
        :type step_mode: str

        ----

        .. _StatefulEncoder.__init__-en:

        * **English**

        Base class for stateful encoders. In single-step mode, a concrete subclass
        encodes ``x`` as a spike sequence ``spike`` on the first call. Call ``t`` returns
        ``spike[t % T]``, starting at ``t = 0``. Calling ``reset()`` clears the sequence
        and counter so the next call encodes a new input.

        :param T: Encoding period in time steps. Must be a positive integer.
        :type T: int

        :param step_mode: ``'s'`` for single-step (default) or ``'m'`` for multi-step.
        :type step_mode: str

        ----

        * **代码示例 | Example**

        .. code-block:: python

            import torch
            from spikingjelly.activation_based.encoding import PeriodicEncoder

            spike = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            encoder = PeriodicEncoder(spike)
            for t in range(3):
                torch.testing.assert_close(encoder(spike), spike[t % 2])
            encoder.reset()
            torch.testing.assert_close(encoder(spike), spike[0])
        """
        super().__init__()
        self.step_mode = step_mode
        assert isinstance(T, int) and T >= 1
        self.T = T
        self.register_memory("spike", None)
        self.register_memory("t", 0)

    def single_step_forward(self, x: torch.Tensor = None):
        r"""
        **API Language** - :ref:`中文 <StatefulEncoder.forward-cn>` | :ref:`English <StatefulEncoder.forward-en>`

        ----

        .. _StatefulEncoder.forward-cn:

        * **中文**

        编码函数，返回第 ``t`` 次调用的编码结果 ``spike[t % T]`` 。

        :param x: 输入数据
        :type x: torch.Tensor

        :return: 脉冲，shape 与 ``x.shape`` 相同
        :rtype: torch.Tensor

        ----

        .. _StatefulEncoder.forward-en:

        * **English**

        Encode function that returns the encoding result at the ``t`` -th call, ``spike[t % T]``.

        :param x: input data
        :type x: torch.Tensor

        :return: spike, whose shape is same with ``x.shape``
        :rtype: torch.Tensor
        """

        return super().single_step_forward(x)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        spike, t = states
        if spike is None:
            spike = self.single_step_encode(inputs[0])
        output = spike[t]
        return (output,), (spike, (t + 1) % spike.shape[0])

    @abstractmethod
    def single_step_encode(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <StatefulEncoder.single_step_encode-cn>` | :ref:`English <StatefulEncoder.single_step_encode-en>`

        ----

        .. _StatefulEncoder.single_step_encode-cn:

        * **中文**

        :param x: 输入数据
        :type x: torch.Tensor


        ----

        .. _StatefulEncoder.single_step_encode-en:

        * **English**

        :param x: input data
        :type x: torch.Tensor
        """
        raise NotImplementedError

    def extra_repr(self) -> str:
        r"""
        **API Language** - :ref:`中文 <StatefulEncoder.extra_repr-cn>` | :ref:`English <StatefulEncoder.extra_repr-en>`

        ----

        .. _StatefulEncoder.extra_repr-cn:

        * **中文**

        返回编码器的额外表示信息，即编码周期 ``T``。

        :return: 表示字符串 ``"T=T"``
        :rtype: str

        ----

        .. _StatefulEncoder.extra_repr-en:

        * **English**

        Returns the extra representation string of the encoder, i.e., the encoding period ``T``.

        :return: the representation string ``"T=T"``
        :rtype: str
        """
        return f"T={self.T}"


class PeriodicEncoder(StatefulEncoder):
    def __init__(self, spike: torch.Tensor, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <PeriodicEncoder.__init__-cn>` | :ref:`English <PeriodicEncoder.__init__-en>`

        ----

        .. _PeriodicEncoder.__init__-cn:

        * **中文**

        周期性编码器，在第 ``t`` 次调用时输出 ``spike[t % T]``，其中 ``T = spike.shape[0]``

        .. warning::

            不要忘记调用 :meth:`reset` ，因为这个编码器是有状态的。

        :param spike: 输入脉冲
        :type spike: torch.Tensor

        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _PeriodicEncoder.__init__-en:

        * **English**

        The periodic encoder that outputs ``spike[t % T]`` at ``t`` -th calling, where ``T = spike.shape[0]``

        .. admonition:: Warning
            :class: warning

            Do not forget to reset the encoder because the encoder is stateful!

        :param spike: the input spike
        :type spike: torch.Tensor

        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str
        """
        super().__init__(spike.shape[0], step_mode)

    def single_step_encode(self, spike: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <PeriodicEncoder.single_step_encode-cn>` | :ref:`English <PeriodicEncoder.single_step_encode-en>`

        ----

        .. _PeriodicEncoder.single_step_encode-cn:

        * **中文**

        设置周期性编码器的脉冲序列。将输入的 ``spike`` 作为编码器的脉冲序列，并将编码周期 ``T`` 设置为 ``spike.shape[0]``。

        :param spike: 脉冲张量，其第0维为编码周期
        :type spike: torch.Tensor

        ----

        .. _PeriodicEncoder.single_step_encode-en:

        * **English**

        Sets the spike sequence for the periodic encoder. The input ``spike`` is used as the encoder's
        spike sequence, and the encoding period ``T`` is set to ``spike.shape[0]``.

        :param spike: the spike tensor, whose 0-th dimension is the encoding period
        :type spike: torch.Tensor
        """
        return spike


class LatencyEncoder(StatefulEncoder):
    def __init__(
        self, T: int, enc_function: str = "linear", step_mode: str = "s"
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <LatencyEncoder.__init__-cn>` | :ref:`English <LatencyEncoder.__init__-en>`

        ----

        .. _LatencyEncoder.__init__-cn:

        * **中文**

        延迟编码器，将 ``0 <= x <= 1`` 的输入转化为在 ``0 <= t_f <= T-1`` 时刻发放的脉冲。输入的强度越大，发放越早。

        当 ``enc_function == 'linear'``:
            .. math::
                t_f(x) = (T - 1)(1 - x)

        当 ``enc_function == 'log'``:
            .. math::
                t_f(x) = (T - 1) - \text{ln}(\alpha * x + 1)

        其中 :math:`\alpha = \mathrm{exp}(T - 1) - 1`。计算使用等价的对数域形式，避免大编码周期或低精度输入导致指数溢出。

        .. warning::

            必须确保 ``0 <= x <= 1``。

        .. warning::

            不要忘记调用reset，因为这个编码器是有状态的。

        :param T: 最大（最晚）脉冲发放时刻
        :type T: int

        :param enc_function: 定义使用哪个函数将输入强度转化为脉冲发放时刻，可以为 `linear` 或 `log`
        :type enc_function: str

        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _LatencyEncoder.__init__-en:

        * **English**

        The latency encoder will encode ``0 <= x <= 1`` to spike whose firing time is ``0 <= t_f <= T-1``. A larger
        ``x`` will cause a earlier firing time.

        If ``enc_function == 'linear'``:
            .. math::
                t_f(x) = (T - 1)(1 - x)

        If ``enc_function == 'log'``:
            .. math::
                t_f(x) = (T - 1) - \text{ln}(\alpha * x + 1)

        where :math:`\alpha = \mathrm{exp}(T - 1) - 1`. Computation uses an
        equivalent log-domain form to avoid exponential overflow for long periods
        or low-precision inputs.

        .. admonition:: Warning
            :class: warning

            The user must assert ``0 <= x <= 1``.

        .. admonition:: Warning
            :class: warning

            Do not forget to reset the encoder because the encoder is stateful!

        :param T: the maximum (latest) firing time
        :type T: int

        :param enc_function: how to convert intensity to firing time. `linear` or `log`
        :type enc_function: str

        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str

        ----

        * **代码示例 | Example**

        .. code-block:: python

            x = torch.rand(size=[8, 2])
            print("x", x)
            T = 20
            encoder = LatencyEncoder(T)
            for t in range(T):
                print(encoder(x))
        """
        super().__init__(T, step_mode)
        if enc_function not in ("linear", "log"):
            raise NotImplementedError

        self.enc_function = enc_function

    def single_step_encode(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <LatencyEncoder.single_step_encode-cn>` | :ref:`English <LatencyEncoder.single_step_encode-en>`

        ----

        .. _LatencyEncoder.single_step_encode-cn:

        * **中文**

        根据输入 ``x`` 计算脉冲发放时刻 :math:`t_f`，并舍入到最近的整数，恰好居中时取偶数。
        对 FP16 和 BF16 输入，使用 FP32 计算发放时刻。

        :param x: 取值范围为 ``[0, 1]`` 的输入张量
        :type x: torch.Tensor
        :return: 形状为 ``[T, *x.shape]`` 的 one-hot 脉冲张量，数据类型和设备与 ``x`` 相同
        :rtype: torch.Tensor

        ----

        .. _LatencyEncoder.single_step_encode-en:

        * **English**

        Compute the firing time :math:`t_f` from ``x`` and round to the nearest
        integer, breaking ties to even. For FP16 and BF16 inputs, compute
        firing times in FP32.

        :param x: input tensor with values in ``[0, 1]``
        :type x: torch.Tensor
        :return: one-hot spike tensor of shape ``[T, *x.shape]`` with the same
            dtype and device as ``x``
        :rtype: torch.Tensor
        """
        if self.enc_function == "log":
            # t_f = -log(x + (1 - x) * exp(-(T - 1))). Work in log
            # space so neither exp(T - 1) nor its product with x can overflow.
            values = (
                x.float()
                if x.dtype in (torch.float16, torch.bfloat16)
                or not x.is_floating_point()
                else x
            )
            t_f = -torch.logaddexp(values.log(), torch.log1p(-values) - (self.T - 1))
            t_f = t_f.round().long()
        else:
            # In FP16 or BF16 even the last valid index T - 1 can round up to T.
            values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
            t_f = ((self.T - 1.0) * (1.0 - values)).round().long()

        spike = F.one_hot(t_f, num_classes=self.T).to(x)
        # [*, T] -> [T, *]
        d_seq = list(range(spike.ndim - 1))
        d_seq.insert(0, spike.ndim - 1)
        return spike.permute(d_seq)


class PoissonEncoder(StatelessEncoder):
    def __init__(self, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <PoissonEncoder.__init__-cn>` | :ref:`English <PoissonEncoder.__init__-en>`

        ----

        .. _PoissonEncoder.__init__-cn:

        * **中文**

        无状态的泊松编码器。输出脉冲的发放概率与输入 ``x`` 相同。

        .. warning::

            必须确保 ``0 <= x <= 1``。

        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _PoissonEncoder.__init__-en:

        * **English**

        The poisson encoder will output spike whose firing probability is ``x``。

        .. admonition:: Warning
            :class: warning

            The user must assert ``0 <= x <= 1``.

        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str
        """
        super().__init__(step_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <PoissonEncoder.forward-cn>` | :ref:`English <PoissonEncoder.forward-en>`

        ----

        .. _PoissonEncoder.forward-cn:

        * **中文**

        前向传播。根据输入 ``x`` 中的概率值生成泊松脉冲序列。每个元素以概率 ``x`` 独立地发放脉冲。概率为零时不会发放脉冲，为一时始终发放脉冲。

        :param x: 任意形状的浮点张量，取值范围应为 ``[0, 1]``，表示脉冲发放概率
        :type x: torch.Tensor
        :return: 脉冲张量，形状、dtype 和 device 与 ``x`` 相同
        :rtype: torch.Tensor

        ----

        .. _PoissonEncoder.forward-en:

        * **English**

        Forward pass. Generates Poisson spike trains based on the probability values in ``x``.
        Each element independently fires a spike with probability ``x``.
        Zero probabilities never fire, and unit probabilities always fire.

        :param x: floating-point tensor of any shape in ``[0, 1]``, representing firing probabilities
        :type x: torch.Tensor
        :return: spike tensor with the same shape, dtype, and device as ``x``
        :rtype: torch.Tensor
        """
        out_spike = torch.rand_like(x).lt(x).to(x)
        return out_spike


class WeightedPhaseEncoder(StatefulEncoder):
    def __init__(self, K: int, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <WeightedPhaseEncoder.__init__-cn>` | :ref:`English <WeightedPhaseEncoder.__init__-en>`

        ----

        .. _WeightedPhaseEncoder.__init__-cn:

        * **中文**

        带权的相位编码，一种基于二进制表示的编码方法。

        将输入按照二进制各位展开，从高位到低位遍历输入进行脉冲编码。相比于频率编码，每一位携带的信息量更多。编码相位数为 :math:`K` 时，
        可以对于处于区间 :math:`[0, 1-2^{-K}]` 的数进行编码。以下为原始论文中的示例：

        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | Phase (K=8)                      | 1              | 2              | 3              | 4              | 5              | 6              | 7              | 8              |
        +==================================+================+================+================+================+================+================+================+================+
        | Spike weight :math:`\omega(t)`   | 2\ :sup:`-1`   | 2\ :sup:`-2`   | 2\ :sup:`-3`   | 2\ :sup:`-4`   | 2\ :sup:`-5`   | 2\ :sup:`-6`   | 2\ :sup:`-7`   | 2\ :sup:`-8`   |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 192/256                          | 1              | 1              | 0              | 0              | 0              | 0              | 0              | 0              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 1/256                            | 0              | 0              | 0              | 0              | 0              | 0              | 0              | 1              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 128/256                          | 1              | 0              | 0              | 0              | 0              | 0              | 0              | 0              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 255/256                          | 1              | 1              | 1              | 1              | 1              | 1              | 1              | 1              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+

        参考文献：
        Kim J, Kim H, Huh S, et al. Deep neural networks with weighted spikes[J]. Neurocomputing, 2018, 311: 373-386.

        .. warning::

            不要忘记调用reset，因为这个编码器是有状态的。

        :param K: 编码周期。通常情况下，与SNN的仿真周期（总步长一致）
        :type K: int

        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _WeightedPhaseEncoder.__init__-en:

        * **English**

        The weighted phase encoder, which is based on binary system. It will flatten ``x`` as a binary number. When
        ``T=K``, it can encode :math:`x \in [0, 1-2^{-K}]` to different spikes. Here is the example from the origin paper:

        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | Phase (K=8)                      | 1              | 2              | 3              | 4              | 5              | 6              | 7              | 8              |
        +==================================+================+================+================+================+================+================+================+================+
        | Spike weight :math:`\omega(t)`   | 2\ :sup:`-1`   | 2\ :sup:`-2`   | 2\ :sup:`-3`   | 2\ :sup:`-4`   | 2\ :sup:`-5`   | 2\ :sup:`-6`   | 2\ :sup:`-7`   | 2\ :sup:`-8`   |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 192/256                          | 1              | 1              | 0              | 0              | 0              | 0              | 0              | 0              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 1/256                            | 0              | 0              | 0              | 0              | 0              | 0              | 0              | 1              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 128/256                          | 1              | 0              | 0              | 0              | 0              | 0              | 0              | 0              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+
        | 255/256                          | 1              | 1              | 1              | 1              | 1              | 1              | 1              | 1              |
        +----------------------------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+----------------+

        Reference:
        Kim J, Kim H, Huh S, et al. Deep neural networks with weighted spikes[J]. Neurocomputing, 2018, 311: 373-386.

        .. admonition:: Warning
            :class: warning

            Do not forget to reset the encoder because the encoder is stateful!

        :param K: the encoding period. It is usually same with the total simulation time-steps of SNN
        :type K: int

        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str
        """
        super().__init__(K, step_mode)

    def single_step_encode(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <WeightedPhaseEncoder.single_step_encode-cn>` | :ref:`English <WeightedPhaseEncoder.single_step_encode-en>`

        ----

        .. _WeightedPhaseEncoder.single_step_encode-cn:

        * **中文**

        单步编码函数。将输入 ``x`` 按照二进制加权相位编码方式展开为脉冲序列。

        :param x: 浮点输入数据，取值范围应为 ``[0, 1 - 2^{-T}]``；不会被原地修改。
        :type x: torch.Tensor
        :return: 形状为 ``[T, *x.shape]`` 的脉冲序列，与 ``x`` 的数据类型和设备相同。
        :rtype: torch.Tensor
        :raises AssertionError: 当 ``x`` 不在 ``[0, 1 - 2^{-T}]`` 范围内时

        ----

        .. _WeightedPhaseEncoder.single_step_encode-en:

        * **English**

        Single-step encoding function. Encodes the input ``x`` into spike trains using the
        weighted phase encoding scheme based on binary decomposition.

        :param x: Floating-point input in ``[0, 1 - 2^{-T}]``; not modified in place.
        :type x: torch.Tensor
        :return: Spike sequence with shape ``[T, *x.shape]``, preserving the dtype
            and device of ``x``.
        :rtype: torch.Tensor
        :raises AssertionError: if ``x`` is not in the range ``[0, 1 - 2^{-T}]``
        """
        assert (x >= 0).all() and (x <= 1 - 2 ** (-self.T)).all()
        inputs = x.clone()
        spike = torch.empty((self.T,) + x.shape, device=x.device, dtype=x.dtype)
        w = 0.5
        for i in range(self.T):
            spike[i] = inputs >= w
            inputs -= w * spike[i]
            w *= 0.5
        return spike


class PopSpikeEncoderDeterministic(nn.Module):
    def __init__(self, obs_dim, pop_dim, spike_ts, mean_range, std):
        r"""
        **API Language** - :ref:`中文 <PopSpikeEncoderDeterministic.__init__-cn>` | :ref:`English <PopSpikeEncoderDeterministic.__init__-en>`

        ----

        .. _PopSpikeEncoderDeterministic.__init__-cn:

        * **中文**

        可学习的群体编码脉冲编码器，使用确定性脉冲序列。编码器使用高斯函数作为感受野，将输入观测映射到群体输出。

        :param obs_dim: 观测空间的维度
        :type obs_dim: int

        :param pop_dim: 每个观测维度的编码器数量
        :type pop_dim: int

        :param spike_ts: 脉冲时间步数
        :type spike_ts: int

        :param mean_range: 均值范围 [min, max]
        :type mean_range: tuple

        :param std: 标准差
        :type std: float

        ----

        .. _PopSpikeEncoderDeterministic.__init__-en:

        * **English**

        Learnable population coding spike encoder with deterministic spike trains. The encoder uses Gaussian functions
        as receptive fields to map input observations to population outputs.

        :param obs_dim: dimension of observation space
        :type obs_dim: int

        :param pop_dim: number of encoders per observation dimension
        :type pop_dim: int

        :param spike_ts: number of spike time steps
        :type spike_ts: int

        :param mean_range: mean range [min, max]
        :type mean_range: tuple

        :param std: standard deviation
        :type std: float
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_dim = pop_dim
        self.encoder_neuron_num = obs_dim * pop_dim
        self.spike_ts = spike_ts

        self.mean, self.std = _population_parameters(obs_dim, pop_dim, mean_range, std)

        self.neurons = neuron.IFNode(
            v_threshold=0.999,
            v_reset=None,
            surrogate_function=surrogate.DeterministicPass(),
            detach_reset=True,
        )

        functional.set_step_mode(self, step_mode="m")

    def forward(self, obs):
        r"""
        **API Language** - :ref:`中文 <PopSpikeEncoderDeterministic.forward-cn>` | :ref:`English <PopSpikeEncoderDeterministic.forward-en>`

        ----

        .. _PopSpikeEncoderDeterministic.forward-cn:

        * **中文**

        前向传播。将输入观测映射为高斯群体激活，并在 ``spike_ts`` 个时间步上重复后输入脉冲神经元，输出确定性脉冲序列。

        :param obs: 输入观测张量，最后一维大小应与 ``obs_dim`` 一致
        :type obs: torch.Tensor
        :return: 编码后的脉冲序列，形状为 ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor

        ----

        .. _PopSpikeEncoderDeterministic.forward-en:

        * **English**

        Forward pass. The input observations are mapped to Gaussian population activations, repeated for
        ``spike_ts`` time steps, and fed into spiking neurons to produce deterministic spike trains.

        :param obs: input observation tensor whose last dimension should match ``obs_dim``
        :type obs: torch.Tensor
        :return: encoded spike sequence with shape ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor
        """
        pop_act = _population_activity(obs, self.obs_dim, self.mean, self.std)
        return self.neurons(pop_act.unsqueeze(0).repeat(self.spike_ts, 1, 1))


class PopSpikeEncoderRandom(nn.Module):
    def __init__(self, obs_dim, pop_dim, spike_ts, mean_range, std):
        r"""
        **API Language** - :ref:`中文 <PopSpikeEncoderRandom.__init__-cn>` | :ref:`English <PopSpikeEncoderRandom.__init__-en>`

        ----

        .. _PopSpikeEncoderRandom.__init__-cn:

        * **中文**

        可学习的群体编码脉冲编码器，使用随机脉冲序列。编码器使用高斯函数作为感受野，将输入观测映射到群体输出。

        :param obs_dim: 观测空间的维度
        :type obs_dim: int

        :param pop_dim: 每个观测维度的编码器数量
        :type pop_dim: int

        :param spike_ts: 脉冲时间步数
        :type spike_ts: int

        :param mean_range: 均值范围 [min, max]
        :type mean_range: tuple

        :param std: 标准差
        :type std: float

        ----

        .. _PopSpikeEncoderRandom.__init__-en:

        * **English**

        Learnable population coding spike encoder with random spike trains. The encoder uses Gaussian functions
        as receptive fields to map input observations to population outputs.

        :param obs_dim: dimension of observation space
        :type obs_dim: int

        :param pop_dim: number of encoders per observation dimension
        :type pop_dim: int

        :param spike_ts: number of spike time steps
        :type spike_ts: int

        :param mean_range: mean range [min, max]
        :type mean_range: tuple

        :param std: standard deviation
        :type std: float
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_dim = pop_dim
        self.encoder_neuron_num = obs_dim * pop_dim
        self.spike_ts = spike_ts

        self.mean, self.std = _population_parameters(obs_dim, pop_dim, mean_range, std)

        self.pseudo_spike = surrogate.poisson_pass.apply

    def forward(self, obs):
        r"""
        **API Language** - :ref:`中文 <PopSpikeEncoderRandom.forward-cn>` | :ref:`English <PopSpikeEncoderRandom.forward-en>`

        ----

        .. _PopSpikeEncoderRandom.forward-cn:

        * **中文**

        前向传播。将输入观测映射为高斯群体激活，并在每个时间步通过随机采样生成脉冲序列。

        :param obs: 输入观测张量，最后一维大小应与 ``obs_dim`` 一致
        :type obs: torch.Tensor
        :return: 随机脉冲序列，形状为 ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor

        ----

        .. _PopSpikeEncoderRandom.forward-en:

        * **English**

        Forward pass. The input observations are mapped to Gaussian population activations, and random spikes
        are sampled at each time step.

        :param obs: input observation tensor whose last dimension should match ``obs_dim``
        :type obs: torch.Tensor
        :return: random spike sequence with shape ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor
        """
        pop_act = _population_activity(obs, self.obs_dim, self.mean, self.std)
        return self.pseudo_spike(
            pop_act.unsqueeze(0).expand(self.spike_ts, *pop_act.shape)
        )


class PopEncoder(nn.Module):
    def __init__(self, obs_dim, pop_dim, spike_ts, mean_range, std):
        r"""
        **API Language** - :ref:`中文 <PopEncoder.__init__-cn>` | :ref:`English <PopEncoder.__init__-en>`

        ----

        .. _PopEncoder.__init__-cn:

        * **中文**

        可学习的群体编码器，输出编码后的脉冲输入序列，用于SNN训练。

        :param obs_dim: 观测空间的维度
        :type obs_dim: int

        :param pop_dim: 每个观测维度的编码器数量
        :type pop_dim: int

        :param spike_ts: 脉冲时间步数
        :type spike_ts: int

        :param mean_range: 均值范围 [min, max]
        :type mean_range: tuple

        :param std: 标准差
        :type std: float

        ----

        .. _PopEncoder.__init__-en:

        * **English**

        Learnable population coding encoder that outputs encoded spike input sequences for SNN training.

        :param obs_dim: dimension of observation space
        :type obs_dim: int

        :param pop_dim: number of encoders per observation dimension
        :type pop_dim: int

        :param spike_ts: number of spike time steps
        :type spike_ts: int

        :param mean_range: mean range [min, max]
        :type mean_range: tuple

        :param std: standard deviation
        :type std: float
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_dim = pop_dim
        self.encoder_neuron_num = obs_dim * pop_dim
        self.spike_ts = spike_ts

        self.mean, self.std = _population_parameters(obs_dim, pop_dim, mean_range, std)

    def forward(self, obs):
        r"""
        **API Language** - :ref:`中文 <PopEncoder.forward-cn>` | :ref:`English <PopEncoder.forward-en>`

        ----

        .. _PopEncoder.forward-cn:

        * **中文**

        前向传播。将输入观测映射为高斯群体激活，并在 ``spike_ts`` 个时间步上复制该激活，返回连续输入序列。

        :param obs: 输入观测张量，最后一维大小应与 ``obs_dim`` 一致
        :type obs: torch.Tensor
        :return: 编码输入序列，形状为 ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor

        ----

        .. _PopEncoder.forward-en:

        * **English**

        Forward pass. The input observations are mapped to Gaussian population activations and repeated for
        ``spike_ts`` time steps as a continuous input sequence.

        :param obs: input observation tensor whose last dimension should match ``obs_dim``
        :type obs: torch.Tensor
        :return: encoded input sequence with shape ``[spike_ts, batch_size, obs_dim * pop_dim]``
        :rtype: torch.Tensor
        """
        pop_act = _population_activity(obs, self.obs_dim, self.mean, self.std)
        return pop_act.unsqueeze(0).repeat(self.spike_ts, 1, 1)


_I2E_SELECTABLE_DIRECTIONS: tuple[tuple[tuple[int, int], ...], ...] = (
    ((5, 6), (1, 2), (2, 3), (4, 5), (7, 8), (8, 9)),
    ((5, 2), (4, 1), (6, 3), (7, 4), (8, 5), (9, 6)),
    ((5, 3), (4, 2), (7, 5), (8, 6)),
    ((5, 1), (6, 2), (8, 4), (9, 5)),
    ((9, 4), (6, 1)),
    ((4, 3), (7, 6)),
    ((3, 8), (2, 7)),
    ((8, 1), (9, 2)),
)


class I2EEncoder(nn.Module):
    def __init__(
        self,
        padding_mode: str = "replicate",
        ratio: float = 0.12,
        shuffle: tuple[int, ...] = (4, 5, 6, 7, 0, 1, 2, 3),
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <I2EEncoder.__init__-cn>` | :ref:`English <I2EEncoder.__init__-en>`

        ----

        .. _I2EEncoder.__init__-cn:

        * **中文**

        初始化 I2EEncoder，将图像转换为八个方向的正、负脉冲响应。
        具体方法详见论文：https://arxiv.org/abs/2511.08065。

        :param padding_mode: ``torch.nn.functional.pad`` 使用的边界填充模式，默认 ``"replicate"``。
        :type padding_mode: str
        :param ratio: 相对于输入图像强度范围的脉冲阈值比例，必须为非负数。
        :type ratio: float
        :param shuffle: 八个方向输出的重排索引，必须是 ``0`` 到 ``7`` 的一个排列。
        :type shuffle: tuple[int, ...]
        :raises ValueError: 当 ``ratio`` 为负数或 ``shuffle`` 不是 ``0`` 到 ``7`` 的排列时。

        ----

        .. _I2EEncoder.__init__-en:

        * **English**

        Initializes I2EEncoder and converts an image into positive and negative responses for eight directions.
        See the paper for details: https://arxiv.org/abs/2511.08065.

        :param padding_mode: boundary padding mode used by ``torch.nn.functional.pad``; defaults to ``"replicate"``.
        :type padding_mode: str
        :param ratio: non-negative fraction of the input image's intensity range used as the spike threshold.
        :type ratio: float
        :param shuffle: permutation of the eight direction outputs, containing every integer from ``0`` to ``7``.
        :type shuffle: tuple[int, ...]
        :raises ValueError: if ``ratio`` is negative or ``shuffle`` is not a permutation of ``0`` through ``7``.
        """
        super().__init__()
        if ratio < 0:
            raise ValueError("ratio must be non-negative")
        if len(shuffle) != 8 or sorted(shuffle) != list(range(8)):
            raise ValueError("shuffle must be a permutation of 0 through 7")

        self.padding_mode = padding_mode
        self.ratio = ratio
        self.register_buffer(
            "shuffle", torch.as_tensor(shuffle, dtype=torch.long), persistent=False
        )
        self.register_buffer("weight", torch.zeros((8, 1, 3, 3)), persistent=False)

    def set_weight(self) -> None:
        r"""
        **API Language** - :ref:`中文 <I2EEncoder.set_weight-cn>` | :ref:`English <I2EEncoder.set_weight-en>`

        ----

        .. _I2EEncoder.set_weight-cn:

        * **中文**

        根据当前模式生成方向差分卷积核，并按照 ``shuffle`` 重排输出方向。
        训练模式下每次调用都用 Python ``random`` 为每个方向随机选取一个等价方向对；
        评估模式始终使用每个方向的第一个方向对。随机选取由 ``random.seed`` 控制，
        ``torch.manual_seed`` 不影响它。

        ----

        .. _I2EEncoder.set_weight-en:

        * **English**

        Generates directional difference kernels for the current mode and reorders them according to ``shuffle``.
        In training mode, every call randomly picks one equivalent direction pair per direction with
        Python's ``random`` module; evaluation mode always uses the first pair of each direction.
        The random choice is controlled by ``random.seed`` and is not affected by ``torch.manual_seed``.
        """
        selected_directions = [
            random.choice(directions) if self.training else directions[0]
            for directions in _I2E_SELECTABLE_DIRECTIONS
        ]

        with torch.no_grad():
            self.weight.zero_()
            for index, directions in enumerate(selected_directions):
                x0, y0 = divmod(directions[0] - 1, 3)
                x1, y1 = divmod(directions[1] - 1, 3)
                self.weight[index, 0, x0, y0] = -1
                self.weight[index, 0, x1, y1] = 1
            shuffled_weight = self.weight.index_select(0, self.shuffle)
            self.weight.copy_(shuffled_weight)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <I2EEncoder.forward-cn>` | :ref:`English <I2EEncoder.forward-en>`

        ----

        .. _I2EEncoder.forward-cn:

        * **中文**

        将输入图像编码为 I2E 脉冲。输入形状为 ``[B, C, H, W]``，输出形状为 ``[8, B, 2, H, W]``，
        其中第 2 维分别表示正、负响应。阈值为 ``ratio`` 乘以输入图像（填充前）的强度范围；
        方向响应不小于阈值且非零时才发放脉冲。

        :param img: 四维浮点图像张量，形状为 ``[B, C, H, W]``，通常 ``C=3``。
        :type img: torch.Tensor
        :return: 与输入位于同一设备、dtype 与输入相同的浮点脉冲张量。
        :rtype: torch.Tensor

        ----

        .. _I2EEncoder.forward-en:

        * **English**

        Encodes an image into I2E spikes. The input has shape ``[B, C, H, W]`` and the output has shape
        ``[8, B, 2, H, W]``; dimension 2 contains positive and negative responses. The threshold is
        ``ratio`` times the intensity range of the input image before padding; a directional response
        spikes when its magnitude reaches the threshold and is not zero.

        :param img: four-dimensional floating-point image tensor with shape ``[B, C, H, W]``, usually with ``C=3``.
        :type img: torch.Tensor
        :return: floating-point spike tensor on the input device with the dtype of the input.
        :rtype: torch.Tensor
        """
        self.set_weight()
        img_v = torch.amax(img, dim=1, keepdim=True)  # [B, 1, H, W]
        img_range = (
            torch.amax(img_v, dim=(2, 3), keepdim=True)
            - torch.amin(img_v, dim=(2, 3), keepdim=True)
        ).unsqueeze(0)  # [1, B, 1, 1, 1]
        img_v = F.pad(img_v, (1, 1, 1, 1), mode=self.padding_mode)  # [B, 1, H+2, W+2]
        all_img_v = F.conv2d(
            img_v, self.weight.to(device=img_v.device, dtype=img_v.dtype)
        ).permute(1, 0, 2, 3)  # [8, B, H, W]

        pos_v = all_img_v.clamp_min(0)
        neg_v = (-all_img_v).clamp_min(0)
        out = torch.stack((pos_v, neg_v), dim=2)  # [8, B, 2, H, W]
        out = out.ge(img_range * self.ratio) & out.gt(0)
        out = out.to(dtype=img.dtype)
        return out.detach()
