from abc import abstractmethod
from typing import Optional

import torch
import torch.nn as nn

from .. import base, functional, surrogate

__all__ = ["BaseNode", "NonSpikingBaseNode", "SimpleBaseNode"]


class SimpleBaseNode(base.MemoryModule):
    def __init__(
        self,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = False,
        step_mode: str = "s",
    ) -> None:
        """
        **API Language** - :ref:`中文 <SimpleBaseNode.__init__-cn>` | :ref:`English <SimpleBaseNode.__init__-en>`

        ----

        .. _SimpleBaseNode.__init__-cn:

        * **中文**

        普通前向每步依次调用 :meth:`neuronal_charge`、:meth:`neuronal_fire` 和
        :meth:`neuronal_reset` 来更新膜电位。``SimpleIFNode`` 和 ``SimpleLIFNode``
        也支持显式传入膜电位。若重写上述任一方法或 ``single_step_forward``，
        请在 ``single_step_functional_forward`` 中实现相同的计算规则。

        :param v_threshold: 神经元的阈值电压
        :type v_threshold: float
        :param v_reset: 神经元的重置电压
        :type v_reset: Optional[float]
        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: 是否将 reset 过程的计算图分离
        :type detach_reset: bool
        :param step_mode: 步进模式，可以为 ``'s'`` (单步) 或 ``'m'`` (多步)
        :type step_mode: str

        ----

        .. _SimpleBaseNode.__init__-en:

        * **English**

        Each ordinary step calls :meth:`neuronal_charge`, :meth:`neuronal_fire`
        and :meth:`neuronal_reset` in order to update the voltage.
        ``SimpleIFNode`` and ``SimpleLIFNode`` also accept an explicit voltage.
        If you override any of these methods or ``single_step_forward``,
        implement the same equations in ``single_step_functional_forward``.

        :param v_threshold: threshold of this neurons layer
        :type v_threshold: float
        :param v_reset: reset voltage of this neurons layer
        :type v_reset: Optional[float]
        :param surrogate_function: Surrogate gradient function.
            By default (``None``), each instance gets its own ``surrogate.Sigmoid()``.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: whether detach the computation graph of reset in backward
        :type detach_reset: bool
        :param step_mode: the step mode, which can be ``'s'`` (single-step) or ``'m'`` (multi-step)
        :type step_mode: str
        """
        super().__init__()
        self.v_threshold = v_threshold
        self.v_reset = v_reset
        if surrogate_function is None:
            surrogate_function = surrogate.Sigmoid()
        base._check_stateless(surrogate_function, "surrogate_function")
        self.surrogate_function = surrogate_function
        self.detach_reset = detach_reset
        self.step_mode = step_mode
        self.register_memory(name="v", value=0.0)

    def single_step_forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.single_step_forward-cn>` | :ref:`English <SimpleBaseNode.single_step_forward-en>`

        ----

        .. _SimpleBaseNode.single_step_forward-cn:

        * **中文**

        依次执行充电、放电和重置，完成一个时间步的前向传播。

        :param x: 单步输入张量
        :type x: torch.Tensor
        :return: 输出脉冲
        :rtype: torch.Tensor

        ----

        .. _SimpleBaseNode.single_step_forward-en:

        * **English**

        Run one time step by applying charge, fire, and reset in order.

        :param x: Single-step input tensor
        :type x: torch.Tensor
        :return: Output spikes
        :rtype: torch.Tensor
        """
        self.neuronal_charge(x)
        spike = self.neuronal_fire()
        self.neuronal_reset(spike)
        return spike

    def multi_step_forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.multi_step_forward-cn>` | :ref:`English <SimpleBaseNode.multi_step_forward-en>`

        ----

        .. _SimpleBaseNode.multi_step_forward-cn:

        * **中文**

        沿时间维逐步调用 :meth:`single_step_forward`。

        :param x_seq: 输入序列，形状约定为 ``[T, N, *]``
        :type x_seq: torch.Tensor
        :return: 沿时间维堆叠的输出脉冲序列
        :rtype: torch.Tensor

        ----

        .. _SimpleBaseNode.multi_step_forward-en:

        * **English**

        Apply :meth:`single_step_forward` successively along the time dimension.

        :param x_seq: Input sequence with conventional shape ``[T, N, *]``
        :type x_seq: torch.Tensor
        :return: Output spike sequence stacked along the time dimension
        :rtype: torch.Tensor
        """
        return torch.stack([self.single_step_forward(x) for x in x_seq])

    def neuronal_charge(self, x: torch.Tensor) -> None:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.neuronal_charge-cn>` | :ref:`English <SimpleBaseNode.neuronal_charge-en>`

        ----

        .. _SimpleBaseNode.neuronal_charge-cn:

        * **中文**

        用当前输入更新 ``self.v``。重写此方法时，请同步实现 ``single_step_functional_forward``。

        :param x: 单步输入张量
        :type x: torch.Tensor
        :raises NotImplementedError: 子类未实现充电方程时抛出

        ----

        .. _SimpleBaseNode.neuronal_charge-en:

        * **English**

        Update ``self.v`` from one input step. If you override this method,
        also implement ``single_step_functional_forward``.

        :param x: Single-step input tensor
        :type x: torch.Tensor
        :raises NotImplementedError: If the subclass does not implement a charge equation
        """
        self.v = self._charge(x, self.v)

    def _charge(self, x, v):
        raise NotImplementedError

    def neuronal_fire(self) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.neuronal_fire-cn>` | :ref:`English <SimpleBaseNode.neuronal_fire-en>`

        ----

        .. _SimpleBaseNode.neuronal_fire-cn:

        * **中文**

        根据当前膜电位和阈值计算脉冲。

        :return: 输出脉冲
        :rtype: torch.Tensor

        ----

        .. _SimpleBaseNode.neuronal_fire-en:

        * **English**

        Calculate spikes from the current membrane potential and threshold.

        :return: Output spikes
        :rtype: torch.Tensor
        """
        return self.surrogate_function(self.v - self.v_threshold)

    def neuronal_reset(self, spike: torch.Tensor) -> None:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.neuronal_reset-cn>` | :ref:`English <SimpleBaseNode.neuronal_reset-en>`

        ----

        .. _SimpleBaseNode.neuronal_reset-cn:

        * **中文**

        根据输出脉冲对 ``self.v`` 执行硬重置或软重置。

        :param spike: 当前时间步的输出脉冲
        :type spike: torch.Tensor

        ----

        .. _SimpleBaseNode.neuronal_reset-en:

        * **English**

        Apply hard or soft reset to ``self.v`` according to the output spikes.

        :param spike: Output spikes of the current time step
        :type spike: torch.Tensor
        """
        self.v = functional.voltage_reset(
            self.v, spike, self.v_threshold, self.v_reset, self.detach_reset
        )

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <SimpleBaseNode.single_step_functional_forward-cn>` | :ref:`English <SimpleBaseNode.single_step_functional_forward-en>`

        ----

        .. _SimpleBaseNode.single_step_functional_forward-cn:

        * **中文**

        调用子类的 ``_charge(x, v)`` 计算充电后的膜电位，再计算脉冲和重置后的膜电位。
        ``SimpleIFNode`` 和 ``SimpleLIFNode`` 分别实现了各自的充电方程。
        此调用不修改 ``self.v``。

        :param inputs: 单步输入 ``(x,)``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 标量或与输入同形的电压 ``(v,)``。
        :type states: tuple[object, ...]
        :param kwargs: 保留的关键字参数。
        :type kwargs: object
        :return: ``((spike,), (v_next,))``。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: 子类未实现 ``_charge``，或重写了普通前向的计算规则
            却没有同步重写本方法。

        ----

        .. _SimpleBaseNode.single_step_functional_forward-en:

        * **English**

        Call the subclass's ``_charge(x, v)``, then compute the spike and reset
        voltage without changing ``self.v``. ``SimpleIFNode`` and ``SimpleLIFNode``
        each supply their own charge equation.

        :param inputs: One input step ``(x,)``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Voltage ``(v,)``, scalar or shaped like x.
        :type states: tuple[object, ...]
        :param kwargs: Reserved keyword arguments.
        :type kwargs: object
        :return: ``((spike,), (v_next,))``.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: The subclass lacks ``_charge`` or customizes the
            ordinary step without overriding this method.
        """
        cls = type(self)
        if (
            cls.single_step_functional_forward
            is SimpleBaseNode.single_step_functional_forward
            and any(
                getattr(cls, name) is not getattr(SimpleBaseNode, name)
                for name in (
                    "single_step_forward",
                    "neuronal_charge",
                    "neuronal_fire",
                    "neuronal_reset",
                )
            )
        ):
            raise NotImplementedError(
                f"{cls.__name__} overrides managed dynamics. Implement a matching "
                "single_step_functional_forward."
            )
        (v,) = states
        h = self._charge(inputs[0], v)
        spike = self.surrogate_function(h - self.v_threshold)
        v = functional.voltage_reset(
            h, spike, self.v_threshold, self.v_reset, self.detach_reset
        )
        return (spike,), (v,)


class BaseNode(base.MemoryModule):
    _trace_attributes = ("v_seq",)

    def __init__(
        self,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = 0.0,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = False,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        """
        **API Language** - :ref:`中文 <BaseNode.__init__-cn>` | :ref:`English <BaseNode.__init__-en>`

        ----

        .. _BaseNode.__init__-cn:

        * **中文**

        生产级可微分神经元独立实现单步和多步动力学。覆写单步方法仅影响单步。
        常规多步入口共用 ``_multi_step(inputs, states, store_v_seq, **kwargs)``，
        返回输出元组、全部末态元组及可选电压轨迹；基类负责 managed 状态提交。
        需要多步逐次调用单步时请继承 :class:`SimpleBaseNode`。

        已物化的张量状态必须与单步输入形状相同。改变批量或特征形状前调用
        ``functional.reset_net(node)``；显式状态调用须传入形状匹配的状态。
        形状不匹配会抛出 ``ValueError``，不会自动丢弃旧状态。

        :param v_threshold: 神经元的阈值电压
        :type v_threshold: float

        :param v_reset: 神经元的重置电压。如果不为 ``None``，当神经元释放脉冲后，电压会被重置为 ``v_reset``；
            如果设置为 ``None``，当神经元释放脉冲后，电压会被减去 ``v_threshold``
        :type v_reset: Optional[float]

        :param surrogate_function: 替代梯度函数。
            默认情况下（``None``），每个实例都有独立的 ``surrogate.Sigmoid()``。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]

        :param detach_reset: 是否将reset过程的计算图分离
        :type detach_reset: bool

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        :param store_v_seq: 在使用 ``step_mode = 'm'`` 时，给与 ``shape = [T, N, *]`` 的输入后，是否保存中间过程的 ``shape = [T, N, *]``
            的各个时间步的电压值 ``self.v_seq`` 。设置为 ``False`` 时计算完成后只保留最后一个时刻的电压，即 ``shape = [N, *]`` 的 ``self.v`` 。
            通常设置成 ``False`` ，可以节省内存。在使用 ``step_mode = 's'`` 时，每个时间步结束后的电压会被追加到 ``self.v_seq`` ，
            直到调用 ``reset()`` ；每一步都会复制整个序列，因此该选项主要用于监控和调试
        :type store_v_seq: bool

        ----

        .. _BaseNode.__init__-en:

        * **English**

        Production neurons implement single-step and multi-step dynamics independently.
        Overriding single-step affects only that mode. The default sequence entry points
        share ``_multi_step(inputs, states, store_v_seq, **kwargs)``, which returns
        output and final-state tuples and an optional voltage trace. The base class
        commits managed state. Use :class:`SimpleBaseNode` for single-step customization
        that applies across time.

        Materialized tensor states must match the single-step input shape. Call
        ``functional.reset_net(node)`` before changing batch or feature shape;
        explicit-state calls must supply matching states. A shape mismatch raises
        ``ValueError`` without silently discarding the old state.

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
        assert isinstance(v_reset, float) or v_reset is None
        assert isinstance(v_threshold, float)
        assert isinstance(detach_reset, bool)
        super().__init__()

        if v_reset is None:
            self.register_memory("v", 0.0)
        else:
            self.register_memory("v", v_reset)

        self.v_threshold = v_threshold
        self.v_reset = v_reset

        self.detach_reset = detach_reset
        if surrogate_function is None:
            surrogate_function = surrogate.Sigmoid()
        base._check_stateless(surrogate_function, "surrogate_function")
        self.surrogate_function = surrogate_function

        self.step_mode = step_mode
        self._neuron_precision = None

        self.store_v_seq = store_v_seq

        # Lava conversion reads this instance value so callers can tune its scale.
        self.lava_s_cale = 1 << 6

    @property
    def store_v_seq(self):
        return self._store_v_seq

    @store_v_seq.setter
    def store_v_seq(self, value: bool):
        self._store_v_seq = value
        self.v_seq = None

    def reset(self):
        super().reset()
        self.v_seq = None

    def detach(self):
        r"""
        **API Language** - :ref:`中文 <BaseNode.detach-cn>` | :ref:`English <BaseNode.detach-en>`

        ----

        .. _BaseNode.detach-cn:

        * **中文**

        从计算图中分离所有有状态变量，行为与
        :meth:`MemoryModule.detach <spikingjelly.activation_based.base.MemoryModule.detach>`
        相同。若 ``store_v_seq = True`` ，已累积的 ``self.v_seq`` 也会被分离，
        因此在单步模式下逐步记录电压时， ``functional.detach_net`` 仍可用于实现
        TBPTT (Truncated Back Propagation Through Time)。

        ----

        .. _BaseNode.detach-en:

        * **English**

        Detach all stateful variables from the computation graph, behaving like
        :meth:`MemoryModule.detach <spikingjelly.activation_based.base.MemoryModule.detach>`.
        When ``store_v_seq = True``, the accumulated ``self.v_seq`` is detached as
        well, so ``functional.detach_net`` still implements TBPTT (Truncated Back
        Propagation Through Time) when the voltage is recorded step by step in
        single-step mode.
        """
        super().detach()
        if isinstance(self.v_seq, torch.Tensor):
            self.v_seq = self.v_seq.detach()

    @staticmethod
    def apply_hard_reset(v: torch.Tensor, spike: torch.Tensor, v_reset: float):
        v = (1.0 - spike) * v + spike * v_reset
        return v

    @staticmethod
    def apply_soft_reset(v: torch.Tensor, spike: torch.Tensor, v_threshold: float):
        v = v - spike * v_threshold
        return v

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <BaseNode.single_step_functional_forward-cn>` | :ref:`English <BaseNode.single_step_functional_forward-en>`

        ----

        .. _BaseNode.single_step_functional_forward-cn:

        * **中文**

        使用显式状态执行一个神经元时间步。生产级神经元子类必须实现本方法，
        且不得修改模块 memory 或传入的 ``states``。

        :param inputs: 单步输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前神经元的显式状态元组
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: 子类未实现 functional 状态转移时抛出

        ----

        .. _BaseNode.single_step_functional_forward-en:

        * **English**

        Run one neuron time step with explicit states. Production neuron
        subclasses must implement this method without mutating module memories
        or the supplied ``states``.

        :param inputs: Tuple of single-step input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Tuple of explicit neuron states
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: If the subclass does not implement a functional state transition
        """
        raise NotImplementedError(
            f"{self._get_name()} must implement single_step_functional_forward."
        )

    def extra_repr(self):
        return f"v_threshold={self.v_threshold}, v_reset={self.v_reset}, detach_reset={self.detach_reset}, step_mode={self.step_mode}"

    def single_step_forward(self, x: torch.Tensor, *args, **kwargs):
        r"""
        **API Language** - :ref:`中文 <BaseNode.single_step_forward-cn>` | :ref:`English <BaseNode.single_step_forward-en>`

        ----

        .. _BaseNode.single_step_forward-cn:

        * **中文**

        执行一个时间步的前向传播，行为与
        :meth:`MemoryModule.single_step_forward <spikingjelly.activation_based.base.MemoryModule.single_step_forward>`
        相同。若 ``store_v_seq = True`` ，本步重置后的电压 ``self.v`` 会被追加到
        ``self.v_seq`` （ ``shape = [T, N, *]`` ， ``T`` 为自上次 ``reset()`` 以来的步数），
        因此被 ``LinearRecurrentContainer`` 、 ``ElementWiseRecurrentContainer`` 或
        ``MultiStepContainer`` 以单步模式驱动的神经元也能记录电压序列。若输入的形状、
        设备或数据类型发生变化，序列会重新开始； ``detach()`` 会同时分离已累积的序列，
        以便实现 TBPTT。每一步都会复制整个序列，代价为
        :math:`O(T^2)` ，因此该功能主要用于监控和调试。

        :param x: 单步输入张量，约定 ``shape = [N, *]``
        :type x: torch.Tensor
        :return: 单步前向传播的输出
        :rtype: object

        ----

        .. _BaseNode.single_step_forward-en:

        * **English**

        Run one time-step, behaving like
        :meth:`MemoryModule.single_step_forward <spikingjelly.activation_based.base.MemoryModule.single_step_forward>`.
        When ``store_v_seq = True``, the post-reset voltage ``self.v`` of this step is
        appended to ``self.v_seq`` (``shape = [T, N, *]``, where ``T`` counts the steps
        since the last ``reset()``), so neurons driven in single-step mode by
        ``LinearRecurrentContainer``, ``ElementWiseRecurrentContainer`` or
        ``MultiStepContainer`` also record their voltage sequence. The sequence restarts
        when the input shape, device or dtype changes, and ``detach()`` also detaches the
        accumulated sequence so that TBPTT stays bounded. Every step copies the whole
        sequence, an :math:`O(T^2)` cost, so this is meant for monitoring and debugging.

        :param x: Single-step input tensor, conventionally with ``shape = [N, *]``
        :type x: torch.Tensor
        :return: Output of the single-step forward pass
        :rtype: object
        """
        outputs = super().single_step_forward(x, *args, **kwargs)
        if self.store_v_seq:
            v = self._v_seq_source()
            if isinstance(v, torch.Tensor):
                self._append_v_seq(v)
        return outputs

    def _v_seq_source(self):
        # The voltage recorded into ``self.v_seq`` after a single step. Subclasses
        # that keep their voltage in a differently named memory override this to
        # return that tensor; a non-tensor (unmaterialized) value is skipped.
        return self.v

    def _append_v_seq(self, v: torch.Tensor):
        # Append one single-step voltage to ``self.v_seq``, restarting the sequence
        # when the shape, device or dtype changes.
        v_step = v.unsqueeze(0)
        v_seq = self.v_seq
        if (
            v_seq is None
            or v_seq.shape[1:] != v_step.shape[1:]
            or v_seq.device != v_step.device
            or v_seq.dtype != v_step.dtype
        ):
            self.v_seq = v_step.clone()
        else:
            self.v_seq = torch.cat((v_seq, v_step))

    def _multi_step(self, inputs, states, store_v_seq, **kwargs):
        # Both sequence entry points use the same transition. Only managed calls record voltage.
        raise NotImplementedError(
            f"{self._get_name()} has no multi-step implementation."
        )

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <BaseNode-multi-functional-cn>` | :ref:`English <BaseNode-multi-functional-en>`

        ----

        .. _BaseNode-multi-functional-cn:

        * **中文**

        执行本型号的序列转移。模块 memory、监控轨迹和输入状态均保持不变。

        :param inputs: 时间优先的张量元组，形状为 ``[T, N, ...]``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 按注册顺序排列的已物化初态。
        :type states: tuple[object, ...]
        :param kwargs: 传给序列实现的关键字参数。
        :type kwargs: object
        :return: 输出序列元组和末态元组。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: 本型号未实现序列转移。

        ----

        .. _BaseNode-multi-functional-en:

        * **English**

        Run the model's sequence transition, leaving module memory, monitoring
        traces and input states untouched.

        :param inputs: Tuple of time-major tensors of shape ``[T, N, ...]``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Materialized initial states in registration order.
        :type states: tuple[object, ...]
        :param kwargs: Keyword arguments passed to the sequence implementation.
        :type kwargs: object
        :return: Tuple of output sequences and tuple of final states.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: The model has no sequence implementation.
        """
        outputs, states, _ = self._multi_step(inputs, states, False, **kwargs)
        return outputs, states

    def multi_step_forward(self, x_seq: torch.Tensor, *args, **kwargs):
        inputs = (x_seq, *args)
        memories = self._memories
        states = self.materialize_states(inputs, tuple(memories.values()), "m")
        outputs, states, trace = self._multi_step(
            inputs, states, self.store_v_seq, **kwargs
        )
        if len(states) != len(memories):
            raise ValueError(
                f"{self._get_name()} returned an incorrect number of states."
            )
        base._commit_states(memories, states)
        self.v_seq = trace
        return outputs[0] if len(outputs) == 1 else outputs

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        if len(states) != len(self._memories):
            raise ValueError(
                f"{self._get_name()} expected {len(self._memories)} states, "
                f"but got {len(states)}."
            )
        x = inputs[0][0] if step_mode == "m" else inputs[0]
        state_dtype = (
            self._neuron_precision[0]
            if step_mode == "m" and self._neuron_precision is not None
            else x.dtype
        )
        v = states[0]
        if v is None:
            raise TypeError(
                f"{self._get_name()} requires a scalar or tensor for state 'v'."
            )
        if type(v) in (int, float):
            v = torch.full_like(x, v, dtype=state_dtype, requires_grad=False)
        elif isinstance(v, torch.Tensor):
            if v.shape != x.shape:
                raise ValueError(
                    f"{type(self).__name__} state shape {tuple(v.shape)} does not "
                    f"match input {tuple(x.shape)}; call reset_net(node) before "
                    "changing input shape, or supply matching explicit states."
                )
            elif v.dtype != state_dtype or v.device != x.device:
                v = v.to(dtype=state_dtype, device=x.device)
        return (v, *states[1:])


_NON_SPIKING_DECODES = ("max-mem", "max-abs-mem", "mean-mem", "last-mem")


class NonSpikingBaseNode(nn.Module, base.MultiStepModule):
    def __init__(self, decode: Optional[str] = None):
        r"""
        **API Language** - :ref:`中文 <NonSpikingBaseNode.__init__-cn>` | :ref:`English <NonSpikingBaseNode.__init__-en>`

        ----

        .. _NonSpikingBaseNode.__init__-cn:

        * **中文**

        非脉冲节点基类，输出膜电位，或按 ``decode`` 解码后输出。

        :param decode: 解码方式。可选值为 ``'max-mem'``、``'max-abs-mem'``、``'mean-mem'``
            和 ``'last-mem'``。为 ``None`` 时，``forward`` 返回完整的膜电位序列，
            即包含 ``T`` 个张量的列表。
        :type decode: Optional[str]
        :raises ValueError: ``decode`` 不是 ``None`` 或上述取值之一。

        ----

        .. _NonSpikingBaseNode.__init__-en:

        * **English**

        Base class of non-spiking nodes that outputs the membrane potential, or the decoded output specified by ``decode``.

        :param decode: Decoding mode. Available values are ``'max-mem'``, ``'max-abs-mem'``,
            ``'mean-mem'`` and ``'last-mem'``. When it is ``None``, ``forward`` returns
            the whole membrane potential sequence, i.e. a list of ``T`` tensors.
        :type decode: Optional[str]
        :raises ValueError: If ``decode`` is neither ``None`` nor one of the values above.
        """
        super().__init__()
        if decode is not None and decode not in _NON_SPIKING_DECODES:
            raise ValueError(
                f"decode must be None or one of {_NON_SPIKING_DECODES}, got {decode!r}."
            )
        self.decode = decode

    @abstractmethod
    def neuronal_charge(self, x: torch.Tensor):
        raise NotImplementedError

    def forward(self, x_seq: torch.Tensor):
        self.v = torch.full_like(x_seq[0].data, fill_value=0.0)

        T = x_seq.shape[0]
        v_seq = []

        for t in range(T):
            self.neuronal_charge(x_seq[t])
            v_seq.append(self.v)

        if self.decode == "max-mem":
            return torch.max(torch.stack(v_seq, 0), 0).values
        elif self.decode == "max-abs-mem":
            v_stack = torch.stack(v_seq, 0)
            max_mem = torch.max(v_stack, 0).values
            min_mem = torch.min(v_stack, 0).values
            mem = max_mem * (max_mem.abs() > min_mem.abs()) + min_mem * (
                max_mem.abs() <= min_mem.abs()
            )
            return mem
        elif self.decode == "mean-mem":
            return torch.mean(torch.stack(v_seq, 0), 0)
        elif self.decode == "last-mem":
            return v_seq[-1]
        else:
            return v_seq
