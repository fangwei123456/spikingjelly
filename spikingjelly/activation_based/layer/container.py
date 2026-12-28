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
    set_step_mode_visits_children = False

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
    set_step_mode_visits_children = False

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
    set_step_mode_visits_children = False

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
    set_step_mode_visits_children = False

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
    set_step_mode_visits_children = False

    def __init__(self, stateful: bool, step_mode: str = "s", *args):
        r"""
        **API Language** - :ref:`中文 <StepModeContainer-init-cn>` | :ref:`English <StepModeContainer-init-en>`

        ----

        .. _StepModeContainer-init-cn:

        * **中文**

        让一组单步模块既能处理一个时间步，也能处理整段序列。
        单步模式下，容器按顺序调用各层。多步模式下，容器根据 ``stateful``
        决定如何处理输入的时间维，内部各层仍使用单步模式。

        容器设置了 ``set_step_mode_visits_children = False``。因此，调用
        ``functional.set_step_mode(container, "m")`` 只切换容器本身的模式。

        :param stateful: 若某层需要保留上一步的状态，请传入 ``True``，
            容器会按时间顺序逐步调用各层。若各步可独立计算，传入 ``False``
            可将时间维和批次维合并，一次计算所有时间步。
        :type stateful: bool
        :param step_mode: ``"s"``（默认）接收单步输入 ``[N, ...]``，
            ``"m"`` 接收序列 ``[T, N, ...]``。
        :type step_mode: str
        :param args: 按 :class:`torch.nn.Sequential` 的构造方式传入单步模块。
        :type args: tuple
        :raises ValueError: 步进模式无效，或要包装的模块未使用单步模式。

        ----

        .. _StepModeContainer-init-en:

        * **English**

        Run a sequence of single-step layers on one step or a whole input
        sequence. In single-step mode, the container calls the layers in order.
        In multi-step mode, ``stateful`` determines how the container handles
        the time dimension. The layers keep their single-step mode.

        The container sets ``set_step_mode_visits_children = False``, so calling
        ``functional.set_step_mode(container, "m")`` switches only the container.

        :param stateful: Pass ``True`` if a layer needs state from the previous
            step. The container processes the steps in order. For independent
            steps, pass ``False`` to merge the time and batch dimensions and
            process all steps in one call.
        :type stateful: bool
        :param step_mode: ``"s"`` (default) for a single step ``[N, ...]``
            or ``"m"`` for a sequence ``[T, N, ...]``.
        :type step_mode: str
        :param args: Single-step layers as accepted by :class:`torch.nn.Sequential`.
        :type args: tuple
        :raises ValueError: The mode is invalid or a wrapped layer is not in
            single-step mode.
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
        outputs, updated = module.functional_forward(inputs, states)
        if len(outputs) != 1:
            raise ValueError(
                f"{type(module).__name__} must return one output, got {len(outputs)}."
            )
        if len(updated) != len(states):
            raise ValueError(f"{type(module).__name__} changed the state count.")
        return outputs[0], updated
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
    set_step_mode_visits_children = False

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
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        (xs,) = inputs
        outputs = []
        for x in xs:
            (out,), states = self.single_step_functional_forward((x,), states)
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

        每一步先将上一步的输出与当前输入传给 ``element_wise_function``，
        再将结果送入 ``sub_module``。初始反馈为零。

        .. math::

            y[t] = \mathrm{sub\_module}(f(y[t-1], x[t]))

        输入和输出同形。显式状态依次为反馈 ``y``、子模块状态、组合函数状态。
        ``reset()`` 只清除反馈，``functional.reset_net(container)`` 重置整棵子树。

        容器逐步调用 ``sub_module``，因此设置了 ``set_step_mode_visits_children = False``。
        调用 ``functional.set_step_mode(container, "m")`` 时，``sub_module`` 仍为单步模式。

        :param sub_module: 每步接收一个张量并返回一个张量的单步模块。
        :type sub_module: torch.nn.Module
        :param element_wise_function: 按 ``(previous, current)`` 顺序接收两个张量的函数。
        :type element_wise_function: Callable
        :param step_mode: ``"s"``（默认）处理单步，``"m"`` 沿首维逐步处理非空序列。
        :type step_mode: str
        :raises TypeError: 有状态的子模块或组合函数不支持显式状态转移。
        :raises ValueError: 步进模式无效，子层未配置为单步模式，或同一状态有多个登记路径。

        ----

        .. _ElementWiseRecurrentContainer.__init__-en:

        * **English**

        At each step, pass the previous output and the current input to
        ``element_wise_function``, then feed the result to ``sub_module``.
        Feedback starts at zero.

        .. math::

            y[t] = \mathrm{sub\_module}(f(y[t-1], x[t]))

        Input and output shapes must match. The flat state tuple contains
        feedback ``y``, the states of ``sub_module`` and then those of the
        function. Use ``reset()`` to clear feedback only or
        ``functional.reset_net(container)`` to reset the entire subtree.

        The container calls ``sub_module`` once per step and sets
        ``set_step_mode_visits_children = False``. Calling
        ``functional.set_step_mode(container, "m")`` keeps ``sub_module`` in
        single-step mode.

        :param sub_module: Single-step module that takes and returns one tensor.
        :type sub_module: torch.nn.Module
        :param element_wise_function: Function taking tensors in ``(previous, current)`` order.
        :type element_wise_function: Callable
        :param step_mode: ``"s"`` (default) for one step or ``"m"`` for a nonempty
            sequence with time on the first axis.
        :type step_mode: str
        :raises TypeError: A stateful module or function lacks an explicit transition.
        :raises ValueError: The mode is invalid, a child is not in single-step mode,
            or a state owner has multiple registration paths.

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

        将当前输入和上一步的输出沿末维拼接，用线性层 ``rc`` 投影回输入宽度，
        再交给 ``sub_module``。初始反馈为零。

        .. math::

            i[t] = \operatorname{concat}(x[t], y[t-1]) W^\top + b

        ``rc.weight`` 的形状为 ``[in_features, in_features + out_features]``。
        例如，输入宽度为 4、输出宽度为 2 时，``rc`` 把 6 个特征投影为 4 个。

        显式状态依次为反馈 ``y`` 和子模块的全部状态。``reset()`` 只清除反馈。
        开始独立序列或改变批量大小前，调用 ``functional.reset_net(container)``。

        容器逐步调用 ``sub_module``，因此设置了 ``set_step_mode_visits_children = False``。
        调用 ``functional.set_step_mode(container, "m")`` 时，``sub_module`` 仍为单步模式。

        :param sub_module: 将 ``[..., in_features]`` 映射到 ``[..., out_features]``
            的单步模块。两者的前导维度必须相同。
        :type sub_module: torch.nn.Module
        :param in_features: 每步输入的末维大小。
        :type in_features: int
        :param out_features: 输出和反馈的末维大小，必须为正。
        :type out_features: int
        :param bias: 是否为 ``rc`` 添加可学习偏置，默认为 ``True``。
        :type bias: bool
        :param step_mode: ``"s"``（默认）处理单步，``"m"`` 沿首维逐步处理非空序列。
        :type step_mode: str
        :raises TypeError: 有状态的子模块不支持显式状态转移。
        :raises ValueError: 输出宽度或模式无效，子层未配置为单步模式，或同一状态有多个登记路径。

        ----

        .. _LinearRecurrentContainer.__init__-en:

        * **English**

        Concatenate the current input and the previous output along the last
        dimension. The linear layer ``rc`` projects this vector back to the input
        width before passing it to ``sub_module``. Feedback starts at zero.

        .. math::

            i[t] = \operatorname{concat}(x[t], y[t-1]) W^\top + b

        ``rc.weight`` has shape ``[in_features, in_features + out_features]``.
        For example, with four input and two output features, ``rc`` maps six
        features to four.

        The flat state tuple starts with feedback ``y`` followed by all states
        of ``sub_module``. A local ``reset()`` clears only feedback. Call
        ``functional.reset_net(container)`` before starting an independent
        sequence or changing the batch size.

        The container calls ``sub_module`` once per step and sets
        ``set_step_mode_visits_children = False``. Calling
        ``functional.set_step_mode(container, "m")`` keeps ``sub_module`` in
        single-step mode.

        :param sub_module: Single-step module mapping ``[..., in_features]`` to
            ``[..., out_features]`` with the same leading dimensions.
        :type sub_module: torch.nn.Module
        :param in_features: Size of the last input dimension at each step.
        :type in_features: int
        :param out_features: Positive width of the output and feedback.
        :type out_features: int
        :param bias: Whether ``rc`` learns a bias, by default ``True``.
        :type bias: bool
        :param step_mode: ``"s"`` (default) for one step or ``"m"`` for a nonempty
            sequence with time on the first axis.
        :type step_mode: str
        :raises TypeError: A stateful child lacks an explicit transition.
        :raises ValueError: The output width or mode is invalid, a child is not
            in single-step mode, or a state owner has multiple registration paths.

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
