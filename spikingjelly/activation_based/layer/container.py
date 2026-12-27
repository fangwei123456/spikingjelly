from typing import Callable, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .. import base, functional
from ..functional.net_config import _step_mode_modules


__all__ = [
    "MultiStepContainer",
    "SeqToANNContainer",
    "TLastMultiStepContainer",
    "TLastSeqToANNContainer",
    "StepModeContainer",
    "RecurrentContainer",
    "ElementWiseRecurrentContainer",
    "LinearRecurrentContainer",
]


def _check_step_mode(*children: nn.Module) -> None:
    for child in children:
        for m in _step_mode_modules(child):
            if getattr(m, "step_mode", "s") != "s":
                raise ValueError(
                    f"{type(m).__name__}.step_mode must be 's' inside this container."
                )


class MultiStepContainer(nn.Sequential, base.MultiStepModule):
    _manages_child_step_mode = True

    def __init__(self, *args):
        r"""
        **API Language** - :ref:`中文 <MultiStepContainer.__init__-cn>` | :ref:`English <MultiStepContainer.__init__-en>`

        ----

        .. _MultiStepContainer.__init__-cn:

        * **中文**

        :func:`spikingjelly.activation_based.functional.multi_step_forward`
        的容器。构造方式与 `torch.nn.Sequential` 一致。

        ----

        .. _MultiStepContainer.__init__-en:

        * **English**

        Container of :func:`spikingjelly.activation_based.functional.multi_step_forward`.
        Its constructor signature is the same as `torch.nn.Sequential`.
        """
        super().__init__(*args)
        _check_step_mode(*self)

    def forward(self, x_seq: Tensor):
        """
        :param x_seq: with shape ``[T, batch_size, ...]``
        :type x_seq: torch.Tensor

        :return: y_seq with shape ``[T, batch_size, ...]``
        :rtype: torch.Tensor
        """
        return functional.multi_step_forward(x_seq, (super().forward,))


class SeqToANNContainer(nn.Sequential, base.MultiStepModule):
    _manages_child_step_mode = True

    def __init__(self, *args):
        """
        **API Language** - :ref:`中文 <SeqToANNContainer-cn>` | :ref:`English <SeqToANNContainer-en>`

        ----

        .. _SeqToANNContainer-cn:

        * **中文**

        :func:`spikingjelly.activation_based.functional.seq_to_ann_forward`
        的容器。构造方式与 `torch.nn.Sequential` 一致。

        ----

        .. _SeqToANNContainer-en:

        * **English**

        Container of :func:`spikingjelly.activation_based.functional.seq_to_ann_forward`.
        Its constructor signature is the same as `torch.nn.Sequential`.
        """
        super().__init__(*args)
        _check_step_mode(*self)

    def forward(self, x_seq: Tensor):
        """
        :param x_seq: with shape ``[T, batch_size, ...]``
        :type x_seq: torch.Tensor

        :return: y_seq with shape ``[T, batch_size, ...]``
        :rtype: torch.Tensor
        """
        return functional.seq_to_ann_forward(x_seq, (super().forward,))


class TLastSeqToANNContainer(nn.Sequential, base.MultiStepModule):
    _manages_child_step_mode = True

    def __init__(self, *args):
        """
        See :func:`spikingjelly.activation_based.functional.forward.t_last_seq_to_ann_forward` .
        """
        super().__init__(*args)
        _check_step_mode(*self)

    def forward(self, x_seq: Tensor):
        """
        :param x_seq: shape ``[batch_size, ..., T]``
        :type x_seq: Tensor

        :return: y_seq with shape ``[batch_size, ..., T]``
        :rtype: Tensor
        """
        return functional.t_last_seq_to_ann_forward(x_seq, (super().forward,))


class TLastMultiStepContainer(nn.Sequential, base.MultiStepModule):
    _manages_child_step_mode = True

    def __init__(self, *args):
        """
        See :func:`spikingjelly.activation_based.functional.forward.t_last_multi_step_forward` .
        """
        super().__init__(*args)
        _check_step_mode(*self)

    def forward(self, x_seq: Tensor):
        """
        :param x_seq: shape ``[batch_size, ..., T]``
        :type x_seq: Tensor

        :return: y_seq with shape ``[batch_size, ..., T]``
        :rtype: Tensor
        """
        return functional.t_last_multi_step_forward(x_seq, (super().forward,))


class StepModeContainer(nn.Sequential, base.StepModule):
    _manages_child_step_mode = True

    def __init__(self, stateful: bool, step_mode: str = "s", *args):
        """
        Call single-step forward, multi-step forward or seq-to-ANN forward according to
        ``stateful`` and ``step_mode``.

        :param stateful: 是否是有状态的容器
        :type stateful: bool
        :param step_mode: 步进模式，``\"s\"`` 或 ``\"m\"``
        :type step_mode: str
        :param args: 与 ``torch.nn.Sequential`` 相同的构造参数

        :param stateful: Whether the container is stateful
        :type stateful: bool
        :param step_mode: Step mode, ``\"s\"`` or ``\"m\"``
        :type step_mode: str
        :param args: Same constructor arguments as ``torch.nn.Sequential``
        :type args: tuple
        """
        super().__init__(*args)
        self.stateful = stateful
        _check_step_mode(*self)
        self.step_mode = step_mode

    def forward(self, x: torch.Tensor):
        if self.step_mode == "s":
            return super().forward(x)
        if self.stateful:
            return functional.multi_step_forward(x, (super().forward,))
        return functional.seq_to_ann_forward(x, (super().forward,))


class _RecurrentContainer(nn.Module, base.StepModule):
    _manages_child_step_mode = True

    def __init__(self, out_features: Optional[int], step_mode: str) -> None:
        super().__init__()
        if out_features is not None and (
            type(out_features) is not int or out_features <= 0
        ):
            raise ValueError("out_features must be a positive integer.")
        self.step_mode = step_mode
        self.out_features = out_features
        self.history = base.MemoryModule()
        self.history.register_memory("y", None)

    @property
    def y(self) -> Optional[Tensor]:
        return self.history.y

    def forward(self, x: Tensor) -> Tensor:
        sequence = self.step_mode == "m"
        if sequence and (x.ndim == 0 or x.shape[0] == 0):
            raise ValueError("Recurrent input must have a non-empty time dimension.")
        sample = x[0] if sequence else x
        shape = sample.shape
        if self.out_features is not None:
            shape = (*shape[:-1], self.out_features)
        y = self.history.y
        if y is None:
            y = sample.new_zeros(shape)
        elif not isinstance(y, Tensor) or y.shape != shape:
            raise ValueError(
                "Recurrent state shape does not match input; call reset_net(container) "
                "before changing batch shape."
            )

        outputs = []
        for current in x if sequence else (x,):
            y = self.sub_module(self._combine(y, current))
            if not isinstance(y, Tensor) or y.shape != shape:
                raise ValueError(f"Recurrent output must have feedback shape {shape}.")
            self.history.y = y
            outputs.append(y)
        return torch.stack(outputs) if sequence else y

    def extra_repr(self) -> str:
        return f"step_mode={self.step_mode}"


class RecurrentContainer(_RecurrentContainer):
    def __init__(
        self,
        sub_module: nn.Module,
        combine: Callable[[Tensor, Tensor], Tensor] = torch.add,
        *,
        out_features: Optional[int] = None,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <RecurrentContainer-init-cn>` | :ref:`English <RecurrentContainer-init-en>`

        ----

        .. _RecurrentContainer-init-cn:

        * **中文**

        逐步计算 ``y = sub_module(combine(previous, current))``。单步输入
        ``[N, *]``，多步输入 ``[T, N, *]``，其中 ``T > 0``。该容器调度时间维，
        子模块始终按单步运行。首步反馈为与输入同设备、同类型的零张量，
        之后使用 ``history.y`` 保存的上一步输出。输出保留输入的时间维和批维。
        调用 :func:`~spikingjelly.activation_based.functional.reset_net` 重置整个容器，
        或调用 ``history.reset()`` 仅清空反馈。属性 ``y`` 只读，普通前向失败后请重置整个容器。
        显式计算请使用 :func:`~spikingjelly.activation_based.base.to_functional_forward`。

        :param sub_module: 将组合后的输入映射为当前输出的单步模块。
        :type sub_module: torch.nn.Module
        :param combine: 按前一步输出、当前输入的顺序接收张量，默认为 ``torch.add``。
            有状态的组合函数应使用单步模块，以便登记其状态。
        :type combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        :param out_features: 输出末维宽度，必须为正。默认 ``None`` 要求每步输出与输入同形。
            宽度不同时，``combine`` 需处理两种宽度。
        :type out_features: Optional[int]
        :param step_mode: ``"s"``（默认）处理单步，``"m"`` 顺序处理多步。
        :type step_mode: str
        :raises ValueError: 步进模式或宽度无效、时间维为空、反馈或输出形状不符时抛出。

        ----

        .. _RecurrentContainer-init-en:

        * **English**

        Compute ``y = sub_module(combine(previous, current))`` at each step.
        Inputs are ``[N, *]`` or ``[T, N, *]`` with ``T > 0``. The container
        schedules time while children run in single-step mode. Feedback starts
        at zero on the input device and dtype. Each step stores its output in
        ``history.y`` for the next step. Outputs retain the time and batch axes.
        Use :func:`~spikingjelly.activation_based.functional.reset_net` to reset
        the whole container or ``history.reset()`` to clear feedback alone.
        The ``y`` property is read-only. Reset the whole container after a failed
        managed call. For explicit execution use :func:`~spikingjelly.activation_based.base.to_functional_forward`.

        :param sub_module: Single-step module mapping the combined input to the output.
        :type sub_module: torch.nn.Module
        :param combine: Takes the previous output followed by the current input.
            Defaults to ``torch.add``. Use a single-step module for a stateful
            function so its states are registered.
        :type combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        :param out_features: Positive output width along the last dimension.
            With ``None`` (default), each output must match the input shape.
            For unequal widths, ``combine`` must handle both widths.
        :type out_features: Optional[int]
        :param step_mode: ``"s"`` (default) for one step, ``"m"`` for a sequence.
        :type step_mode: str
        :raises ValueError: If a mode or width is invalid, time is empty, or a
            feedback or output shape does not match.
        """
        super().__init__(out_features, step_mode)
        _check_step_mode(sub_module)
        if isinstance(combine, nn.Module):
            _check_step_mode(combine)
        self.sub_module = sub_module
        # Keep the parameter paths of existing element-wise feedback modules.
        self.element_wise_function = combine

    def _combine(self, previous: Tensor, current: Tensor) -> Tensor:
        return self.element_wise_function(previous, current)


class ElementWiseRecurrentContainer(RecurrentContainer):
    def __init__(
        self,
        sub_module: nn.Module,
        element_wise_function: Callable,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <ElementWiseRecurrentContainer.__init__-cn>` | :ref:`English <ElementWiseRecurrentContainer.__init__-en>`

        ----

        .. _ElementWiseRecurrentContainer.__init__-cn:

        * **中文**

        使用逐元素运算的自连接包装器。记 ``sub_module`` 的输入输出为 :math:`i[t]` 和 :math:`y[t]` （注意 :math:`y[t]` 也是整个模块的输出），
        整个模块的输入为 :math:`x[t]`，则

        .. math::

            i[t] = f(y[t-1], x[t])

        其中 :math:`f` 是用户自定义的逐元素函数。默认 :math:`y[-1] = 0`。
        与 :class:`RecurrentContainer` 共享调度逻辑。用 ``history.reset()`` 清空反馈，
        用 ``functional.reset_net(container)`` 重置所有状态。


        .. Note::

            ``sub_module`` 输入和输出的尺寸需要相同。

        :param sub_module: 被包含的模块
        :type sub_module: torch.nn.Module

        :param element_wise_function: 用户自定义的逐元素函数，应该形如 ``z=f(y, x)``
        :type element_wise_function: Callable

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        ----

        .. _ElementWiseRecurrentContainer.__init__-en:

        * **English**

        A container that use a element-wise recurrent connection. Denote the inputs and outputs of ``sub_module`` as :math:`i[t]`
        and :math:`y[t]` (Note that :math:`y[t]` is also the outputs of this module), and the inputs of this module as
        :math:`x[t]`, then

        .. math::

            i[t] = f(y[t-1], x[t])

        where :math:`f` is the user-defined element-wise function and :math:`y[-1] = 0`.
        This uses the same schedule as :class:`RecurrentContainer`. Call
        ``history.reset()`` to clear feedback or ``functional.reset_net(container)``
        to reset all states.

        .. admonition:: Note
            :class: note

            The shape of inputs and outputs of ``sub_module`` must be the same.

        :param sub_module: the contained module
        :type sub_module: torch.nn.Module

        :param element_wise_function: the user-defined element-wise function, which should have the format ``z=f(y, x)``
        :type element_wise_function: Callable

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str

        ----

        * **代码示例 | Example**

        .. code-block:: python

            import torch
            from spikingjelly.activation_based import functional, layer, neuron

            T = 8
            net = layer.ElementWiseRecurrentContainer(
                neuron.IFNode(v_reset=None), element_wise_function=torch.add
            )
            print(net)
            x = torch.zeros([T])
            x[0] = 1.5
            for t in range(T):
                print(t, f"x[t]={x[t]}, s[t]={net(x[t])}")

            functional.reset_net(net)
        """
        super().__init__(sub_module, element_wise_function, step_mode=step_mode)

    def extra_repr(self) -> str:
        return f"element-wise function={self.element_wise_function}, step_mode={self.step_mode}"


class LinearRecurrentContainer(_RecurrentContainer):
    def __init__(
        self,
        sub_module: nn.Module,
        in_features: int,
        out_features: int,
        bias: bool = True,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <LinearRecurrentContainer.__init__-cn>` | :ref:`English <LinearRecurrentContainer.__init__-en>`

        ----

        .. _LinearRecurrentContainer.__init__-cn:

        * **中文**

        反馈具有一个时间步延迟。``history.reset()`` 只清除容器的 ``history.y``，
        使用 ``functional.reset_net(container)`` 同时清除子模块的时间状态。
        batch/前导维度改变前需要 reset；否则前向传播抛出 ``ValueError``。
        固定 ``rc.weight=[I,R]`` 且 ``bias=False`` 时，子模块接收 ``x[t]+R y[t-1]``。

        使用线性层的自连接包装器。记 ``sub_module`` 的输入和输出为 :math:`i[t]` 和 :math:`y[t]` （注意 :math:`y[t]` 也是整个模块的输出），
        整个模块的输入记作 :math:`x[t]` ，则

        .. math::

            i[t] = \begin{pmatrix} x[t] \\ y[t-1]\end{pmatrix} W^{T} + b

        其中 :math:`W, b` 是线性层的权重和偏置项。默认 :math:`y[-1] = 0`。

        :math:`x[t]` 应该 ``shape = [N, *, in_features]``，:math:`y[t]` 则应该 ``shape = [N, *, out_features]``。

        .. Note::

            自连接是由 ``torch.nn.Linear(in_features + out_features, in_features, bias)`` 实现的。

        :param sub_module: 被包含的模块
        :type sub_module: torch.nn.Module

        :param in_features: 输入的特征数量
        :type in_features: int

        :param out_features: 输出的特征数量
        :type out_features: int

        :param bias: 若为 ``False``，则线性自连接不会带有可学习的偏执项
        :type bias: bool

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        ----

        .. _LinearRecurrentContainer.__init__-en:

        * **English**

        Feedback is delayed by one time step. ``history.reset()`` clears only
        ``history.y``. Use ``functional.reset_net(container)`` to also clear
        temporal states of its child. Reset before changing batch/leading shape;
        otherwise forward raises ``ValueError``. With fixed ``rc.weight=[I,R]``
        and ``bias=False``, the child receives ``x[t]+R y[t-1]``.

        A container that use a linear recurrent connection. Denote the inputs and outputs of ``sub_module`` as :math:`i[t]`
        and :math:`y[t]` (Note that :math:`y[t]` is also the outputs of this module), and the inputs of this module as
        :math:`x[t]`, then

        .. math::

            i[t] = \begin{pmatrix} x[t] \\ y[t-1]\end{pmatrix} W^{T} + b

        where :math:`W, b` are the weight and bias of the linear connection. We set :math:`y[-1] = 0`.

        :math:`x[t]` should have the shape ``[N, *, in_features]``, and :math:`y[t]` has the shape ``[N, *, out_features]``.

        .. admonition:: Note
            :class: note

            The recurrent connection is implement by ``torch.nn.Linear(in_features + out_features, in_features, bias)``.

        :param sub_module: the contained module
        :type sub_module: torch.nn.Module

        :param in_features: size of each input sample
        :type in_features: int

        :param out_features: size of each output sample
        :type out_features: int

        :param bias: If set to ``False``, the linear recurrent layer will not learn an additive bias
        :type bias: bool

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str

        ----

        * **代码示例 | Example**

        .. code-block:: python

            import torch
            from torch import nn
            from spikingjelly.activation_based import functional, layer, neuron

            in_features = 4
            out_features = 2
            T = 8
            N = 2
            net = layer.LinearRecurrentContainer(
                nn.Sequential(
                    nn.Linear(in_features, out_features),
                    neuron.LIFNode(),
                ),
                in_features,
                out_features,
            )
            print(net)
            x = torch.rand([T, N, in_features])
            for t in range(T):
                print(t, net(x[t]))

            functional.reset_net(net)
        """
        super().__init__(out_features, step_mode)
        _check_step_mode(sub_module)
        self.rc = nn.Linear(in_features + out_features, in_features, bias)
        self.sub_module = sub_module

    def _combine(self, previous: Tensor, current: Tensor) -> Tensor:
        return self.rc(torch.cat((current, previous), dim=-1))
