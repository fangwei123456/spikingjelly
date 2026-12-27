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
    "ElementWiseRecurrentContainer",
    "LinearRecurrentContainer",
]


def _require_single_step(module) -> None:
    if getattr(module, "step_mode", "s") != "s":
        raise ValueError(
            f"{type(module).__name__}.step_mode must be 's' inside this container."
        )


def _check_step_mode(*children: nn.Module) -> None:
    for child in children:
        for module in _step_mode_modules(child):
            _require_single_step(module)


class MultiStepContainer(nn.Sequential, base.MultiStepModule):
    propagate_step_mode = False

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
    propagate_step_mode = False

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
    propagate_step_mode = False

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
    propagate_step_mode = False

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
    propagate_step_mode = False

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


def _step_parts(module, path: str):
    # Keep module references out of the plan so replicas use their own children.
    if not isinstance(module, nn.Module):
        return 0, []
    if (
        isinstance(module, nn.Sequential)
        and getattr(module.forward, "__func__", None) is nn.Sequential.forward
    ):
        parts = tuple(
            _step_parts(child, f"{path}.{name}")
            for name, child in module._modules.items()
        )
        return sum(width for width, _ in parts), parts
    modules = tuple(module.named_modules())
    owners = [m for _, m in modules if isinstance(m, base.MemoryModule)]
    if not owners:
        # Resolve mutable inplace flags on each replica without scanning its tree.
        return 0, [
            name.split(".") for name, m in modules if name and hasattr(m, "inplace")
        ]
    cls = type(module)
    if not callable(getattr(module, "functional_forward", None)) or (
        isinstance(module, base.MemoryModule)
        and cls.functional_forward is base.MemoryModule.functional_forward
        and cls.single_step_functional_forward
        is base.MemoryModule.single_step_functional_forward
    ):
        raise TypeError(
            f"{path} contains temporal state and needs a functional_forward."
        )
    return sum(len(owner._memories) for owner in owners), None


def _explicit_step(module, inputs, states, parts):
    # None selects a native transition, including for zero-slot subtrees.
    if parts is None:
        (out,), updated = module.functional_forward(inputs, states)
        if len(updated) != len(states):
            raise ValueError(f"{type(module).__name__} changed the state count.")
        return out, updated
    if isinstance(parts, tuple):
        (x,) = inputs
        updated = []
        offset = 0
        for child, (width, subparts) in zip(module, parts, strict=True):
            x, child_states = _explicit_step(
                child, (x,), states[offset : offset + width], subparts
            )
            updated.extend(child_states)
            offset += width
        return x, tuple(updated)
    # Delay can return a tensor from the caller's history by reference.
    inplace = getattr(module, "inplace", False)
    for path in parts:
        child = module
        for name in path:
            child = child._modules[name]
        if child.inplace:
            inplace = True
            break
    if inplace:
        inputs = tuple(x.clone() for x in inputs)
    return module(*inputs), ()


class _RecurrentContainer(base.MemoryModule):
    propagate_step_mode = False

    def __init__(self, out_features: Optional[int], step_mode: str) -> None:
        super().__init__()
        if out_features is not None and (
            type(out_features) is not int or out_features <= 0
        ):
            raise ValueError("out_features must be a positive integer.")
        self.step_mode = step_mode
        self.sub_module_out_features = out_features
        self.register_memory("y", None)

    def _initial_feedback(self, x: Tensor, y: Optional[Tensor]) -> Tensor:
        _require_single_step(self.sub_module)
        shape = x.shape
        if self.sub_module_out_features is not None:
            shape = (*shape[:-1], self.sub_module_out_features)
        if y is None:
            return x.new_zeros(shape)
        if not isinstance(y, Tensor) or y.shape != shape:
            raise ValueError(
                "Recurrent state shape does not match input; call reset_net(container) "
                "before changing batch shape."
            )
        return y

    @staticmethod
    def _check_output(out: Tensor, previous: Tensor) -> None:
        if not isinstance(out, Tensor) or out.shape != previous.shape:
            raise ValueError(
                f"Recurrent output must have feedback shape {previous.shape}."
            )

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        r"""
        **API Language** - :ref:`中文 <recurrent-materialize_states-cn>` | :ref:`English <recurrent-materialize_states-en>`

        ----

        .. _recurrent-materialize_states-cn:

        * **中文**

        准备反馈 ``y``，不改变模块状态。逐元素容器的反馈与单步输入同形。
        线性容器将单步输入的末维替换为 ``out_features``。

        :param inputs: 仅含一个输入张量的元组。多步输入的首维为非空时间维。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 完整扁平状态，依次为 ``y``、子模块状态和可选的逐元素函数状态。
            ``y`` 为 ``None`` 时，使用输入的 dtype 和设备创建全零反馈。
        :type states: tuple[object, ...]
        :param step_mode: ``"s"`` 使用单步输入，``"m"`` 使用序列的第一步。
        :type step_mode: str
        :return: 首项为已准备好的反馈，其余状态原样保留。
        :rtype: tuple[object, ...]
        :raises ValueError: 输入或状态数量错误，多步输入缺少非空时间维，
            反馈张量形状不匹配，反馈既非张量也非 ``None``，或子模块未使用单步模式。

        ----

        .. _recurrent-materialize_states-en:

        * **English**

        Prepare feedback ``y`` without changing the module. Element-wise feedback
        matches one input step. Linear feedback replaces the last dimension of
        that step with ``out_features``.

        :param inputs: A tuple containing one input tensor. Sequences need a
            nonempty leading time dimension.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Flat tuple of ``y``, the body's states and any states of
            the element-wise function, in that order. If ``y`` is ``None``,
            initialize it to zeros on the input device with the input dtype.
        :type states: tuple[object, ...]
        :param step_mode: ``"s"`` uses one input step and ``"m"`` uses the first step.
        :type step_mode: str
        :return: The prepared feedback followed by the unchanged child states.
        :rtype: tuple[object, ...]
        :raises ValueError: The input or state count is wrong, a sequence lacks a
            nonempty time dimension, feedback is neither ``None`` nor a tensor
            of the expected shape, or the body is not in single-step mode.
        """
        if len(states) != self._num_states:
            raise ValueError(
                f"Expected {self._num_states} recurrent states, got {len(states)}."
            )
        (x,) = inputs
        if step_mode == "m":
            if x.ndim == 0 or x.shape[0] == 0:
                raise ValueError(
                    "Recurrent input must have a non-empty time dimension."
                )
            x = x[0]
        return (self._initial_feedback(x, states[0]), *states[1:])

    def single_step_forward(self, x: Tensor) -> Tensor:
        previous = self._initial_feedback(x, self.y)
        out = self.sub_module(self._combine(previous, x))
        self._check_output(out, previous)
        self.y = out
        return out

    def multi_step_forward(self, x_seq: Tensor) -> Tensor:
        if x_seq.ndim == 0 or x_seq.shape[0] == 0:
            raise ValueError("Recurrent input must have a non-empty time dimension.")
        return torch.stack([self.single_step_forward(x) for x in x_seq])

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        (x,) = inputs
        previous = states[0]
        stop = self._body_end
        drive, combine_states = self._explicit_combine(previous, x, states[stop:])
        out, body_states = _explicit_step(
            self.sub_module, (drive,), states[1:stop], self._body_parts
        )
        self._check_output(out, previous)
        return (out,), (out, *body_states, *combine_states)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        (xs,) = inputs
        outputs = []
        for x in xs:
            (out,), states = self.single_step_functional_forward((x,), states, **kwargs)
            outputs.append(out)
        return (torch.stack(outputs),), states

    def extra_repr(self) -> str:
        return f"step_mode={self.step_mode}"


class ElementWiseRecurrentContainer(_RecurrentContainer):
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
        显式状态依次为反馈 ``y``、子网络和组合函数的全部状态。用 ``reset()`` 清空反馈，
        用 ``functional.reset_net(container)`` 重置所有状态。


        .. Note::

            ``sub_module`` 输入和输出的尺寸需要相同。

        :param sub_module: 被包含的模块
        :type sub_module: torch.nn.Module

        :param element_wise_function: 形如 ``z=f(y, x)`` 的函数。有状态的模块必须
            提供显式前向。子树的状态布局在构造后应保持不变。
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
        Explicit states are ``y``, the body states and then the combine states. Call
        ``reset()`` to clear feedback or ``functional.reset_net(container)``
        to reset all states.

        .. admonition:: Note
            :class: note

            The shape of inputs and outputs of ``sub_module`` must be the same.

        :param sub_module: the contained module
        :type sub_module: torch.nn.Module

        :param element_wise_function: Callable of the form ``z=f(y, x)``. Stateful
            modules must provide an explicit transition. Keep the subtree state
            layout fixed after construction.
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
        super().__init__(None, step_mode)
        _check_step_mode(sub_module)
        if isinstance(element_wise_function, nn.Module):
            _check_step_mode(element_wise_function)
        self.sub_module = sub_module
        self.element_wise_function = element_wise_function
        base._memory_owners(self)
        width, self._body_parts = _step_parts(sub_module, "sub_module")
        self._body_end = 1 + width
        width, self._combine_parts = _step_parts(
            element_wise_function, "element_wise_function"
        )
        self._num_states = self._body_end + width

    def _combine(self, previous: Tensor, current: Tensor) -> Tensor:
        _require_single_step(self.element_wise_function)
        return self.element_wise_function(previous, current)

    def _explicit_combine(self, previous, current, states):
        _require_single_step(self.element_wise_function)
        return _explicit_step(
            self.element_wise_function, (previous, current), states, self._combine_parts
        )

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

        反馈具有一个时间步延迟。``reset()`` 只清除容器的 ``y``，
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

        Feedback is delayed by one time step. ``reset()`` clears only
        ``y``. Use ``functional.reset_net(container)`` to also clear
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
        base._memory_owners(self)
        width, self._body_parts = _step_parts(sub_module, "sub_module")
        self._body_end = 1 + width
        self._num_states = self._body_end

    def _explicit_combine(self, previous, current, states):
        return self._combine(previous, current), states

    def _combine(self, previous: Tensor, current: Tensor) -> Tensor:
        return self.rc(torch.cat((current, previous), dim=-1))
