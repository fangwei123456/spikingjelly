import copy
from typing import Tuple, Generator, Optional, Callable

import torch
import torch.nn as nn


class StepModule:
    r"""
    **API Language** - :ref:`中文 <StepModule-cn>` | :ref:`English <StepModule-en>`

    ----

    .. _StepModule-cn:

    * **中文**

    步进模式接口基类。

    实现该接口的模块通过 ``step_mode`` 区分单步模式 ``"s"`` 与多步模式 ``"m"``。

    ----

    .. _StepModule-en:

    * **English**

    Base interface for step-mode aware modules.

    Modules implementing this interface distinguish single-step mode ``"s"``
    from multi-step mode ``"m"`` through ``step_mode``.
    """

    def supported_step_mode(self) -> Tuple[str]:
        r"""
        **API Language** - :ref:`中文 <StepModule.supported_step_mode-cn>` | :ref:`English <StepModule.supported_step_mode-en>`

        ----

        .. _StepModule.supported_step_mode-cn:

        * **中文**

        :return: 包含支持的步进模式的tuple。``"s"`` 代表单步模式， ``"m"`` 代表多步模式。
        :rtype: Tuple[str]

        ----

        .. _StepModule.supported_step_mode-en:

        * **English**

        :return: a tuple that contains the supported step mode(s).  ``"s"`` is for
            single-step mode, and ``"m"`` is for multi-step mode.
        :rtype: Tuple[str]
        """
        return ("s", "m")

    @property
    def step_mode(self) -> str:
        r"""
        **API Language** - :ref:`中文 <StepModule.step_mode-cn>` | :ref:`English <StepModule.step_mode-en>`

        ----

        .. _StepModule.step_mode-cn:

        * **中文**

        :return: 模块当前使用的步进模式
        :rtype: str

        ----

        .. _StepModule.step_mode-en:

        * **English**

        :return: the current step mode of this module
        :rtype: str
        """
        return self._step_mode

    @step_mode.setter
    def step_mode(self, value: str):
        r"""
        **API Language** - :ref:`中文 <StepModule.step_mode-setter-cn>` | :ref:`English <StepModule.step_mode-setter-en>`

        ----

        .. _StepModule.step_mode-setter-cn:

        * **中文**

        将本模块的步进模式设置为 ``value`` 。

        :param value: 步进模式
        :type value: str

        :raises ValueError: 当 ``value`` 不在 ``self.supported_step_mode()`` 中时抛出

        ----

        .. _StepModule.step_mode-setter-en:

        * **English**

        Set the step mode of this module to be ``value`` .

        :param value: the step mode
        :type value: str

        :raises ValueError: Raised when ``value`` is not included in ``self.supported_step_mode()``
        """
        if value not in self.supported_step_mode():
            raise ValueError(
                f'step_mode can only be {self.supported_step_mode()}, but got "{value}"!'
            )
        self._step_mode = value


class SingleStepModule(StepModule):
    r"""
    **API Language** - :ref:`中文 <SingleStepModule-cn>` | :ref:`English <SingleStepModule-en>`

    ----

    .. _SingleStepModule-cn:

    * **中文**

    单步模式模块的接口基类。

    实现该接口的模块仅支持单步模式 ``"s"``。

    ----

    .. _SingleStepModule-en:

    * **English**

    Base interface for single-step mode modules.

    Modules implementing this interface only support single-step mode ``"s"``.
    """

    def supported_step_mode(self):
        r"""
        **API Language** - :ref:`中文 <SingleStepModule.supported_step_mode-cn>` | :ref:`English <SingleStepModule.supported_step_mode-en>`

        ----

        .. _SingleStepModule.supported_step_mode-cn:

        * **中文**

        :return: 仅包含 ``"s"`` 的 tuple
        :rtype: Tuple[str]

        ----

        .. _SingleStepModule.supported_step_mode-en:

        * **English**

        :return: A tuple containing only ``"s"``
        :rtype: Tuple[str]
        """
        return ("s",)


class MultiStepModule(StepModule):
    r"""
    **API Language** - :ref:`中文 <MultiStepModule-cn>` | :ref:`English <MultiStepModule-en>`

    ----

    .. _MultiStepModule-cn:

    * **中文**

    多步模式模块的接口基类。

    实现该接口的模块仅支持多步模式 ``"m"``。

    ----

    .. _MultiStepModule-en:

    * **English**

    Base interface for multi-step mode modules.

    Modules implementing this interface only support multi-step mode ``"m"``.
    """

    def supported_step_mode(self):
        r"""
        **API Language** - :ref:`中文 <MultiStepModule.supported_step_mode-cn>` | :ref:`English <MultiStepModule.supported_step_mode-en>`

        ----

        .. _MultiStepModule.supported_step_mode-cn:

        * **中文**

        :return: 仅包含 ``"m"`` 的 tuple
        :rtype: Tuple[str]

        ----

        .. _MultiStepModule.supported_step_mode-en:

        * **English**

        :return: A tuple containing only ``"m"``
        :rtype: Tuple[str]
        """
        return ("m",)


class _TensorQueue(list[torch.Tensor]):
    """A flat history of tensor references, oldest first."""

    def __deepcopy__(self, memo):
        result = _TensorQueue()
        for item in self:
            # PyTorch cannot deepcopy a non-leaf, including a converted reset value.
            if not item.is_leaf and id(item) not in memo:
                memo[id(item)] = (
                    item.detach().clone().requires_grad_(item.requires_grad)
                )
            result.append(copy.deepcopy(item, memo))
        return result

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "_TensorQueue":
        return _TensorQueue(map(fn, self))

    def detach(self) -> "_TensorQueue":
        return self._apply(torch.Tensor.detach)


def _commit_states(memories: dict, states: tuple[object, ...]) -> None:
    for name, value in zip(memories, states, strict=True):
        current = memories[name]
        # Sequence-native PSNs return the streaming queue unchanged.
        if type(current) is _TensorQueue and value is not current:
            value = _TensorQueue(value)
        memories[name] = value


def _detach_state(value, memo=None):
    """Return ``value`` with every tensor detached from the autograd graph.

    Tensors are detached out of place, so tensors owned by the caller are never
    modified. ``list`` and ``dict`` (and subclasses such as ``defaultdict``) are
    copied with the same type and filled with detached items and keys. A
    ``tuple`` is rebuilt only when one of its items changes, keeping namedtuple
    and other subclass types; an unchanged tuple is returned as is. ``memo``
    maps ``id`` of a visited container to its result, so a container that holds
    itself ends the recursion and shared containers stay shared. Any other
    object is returned unchanged.
    """
    if isinstance(value, torch.Tensor):
        return value.detach()
    if not isinstance(value, (tuple, list, dict)):
        return value
    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, tuple):
        items = [_detach_state(v, memo) for v in value]
        if id(value) in memo:  # reached again through a container it holds
            return memo[id(value)]
        if all(new is old for new, old in zip(items, value)):
            out = value
        elif hasattr(value, "_fields"):  # namedtuple
            out = type(value)._make(items)
        elif type(value) is tuple:
            out = tuple(items)
        else:
            try:
                out = type(value)(items)
            except TypeError:
                out = None
            # A constructor taking positional fields can fail or build different contents.
            if (
                out is None
                or len(out) != len(items)
                or any(a is not b for a, b in zip(out, items))
            ):
                out = tuple.__new__(type(value), items)
        memo[id(value)] = out
        return out
    out = copy.copy(value)
    memo[id(value)] = out
    if isinstance(value, list):
        out[:] = [_detach_state(v, memo) for v in value]
    else:
        out.clear()
        for k, v in value.items():
            out[_detach_state(k, memo)] = _detach_state(v, memo)
    return out


class MemoryModule(nn.Module, StepModule):
    def __init__(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.__init__-cn>` | :ref:`English <MemoryModule.__init__-en>`

        ----

        .. _MemoryModule.__init__-cn:

        * **中文**

        SpikingJelly 中所有有状态模块的基类。

        ``MemoryModule`` 通过 ``register_memory`` 注册内部状态变量，并提供
        ``reset``、``detach``、显式 memory 提取与恢复等通用能力。

        ``Delay``、``MaskedPSN`` 和 ``SlidingPSN`` 的 ``queue`` 按从旧到新的顺序
        保存输入张量，默认在 ``reset()`` 时清空。队列及其重置值中的张量随模块
        转换设备和数据类型。自定义列表、元组和字典状态支持递归分离张量，
        不会随模块自动转换。

        ----

        .. _MemoryModule.__init__-en:

        * **English**

        Base class of all stateful modules in SpikingJelly.

        ``MemoryModule`` registers internal state variables via
        ``register_memory`` and provides common utilities such as ``reset``,
        ``detach``, and explicit memory extraction / restoration.

        The ``queue`` of ``Delay``, ``MaskedPSN`` and ``SlidingPSN`` holds input
        tensors from oldest to newest. By default, ``reset()`` empties the queue.
        Queued tensors and their reset values follow module device and dtype
        conversions. User-defined lists, tuples and dictionaries support
        recursive detachment but do not follow those conversions automatically.
        """
        super().__init__()
        self._memories = {}
        self._memories_rv = {}
        self._step_mode = "s"

    def materialize_states(
        self,
        inputs: tuple[object, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.materialize_states-cn>` | :ref:`English <MemoryModule.materialize_states-en>`

        ----

        .. _MemoryModule.materialize_states-cn:

        * **中文**

        默认实现原样返回 ``states``。需要将标量或空状态转换为输入相关张量的
        模块可以重写本方法。``inputs`` 是当前前向传播的完整输入；实现根据
        ``step_mode`` 选择合适的形状和设备参照。实现不得修改模块 memory 或
        传入的 ``states``。

        :param inputs: 当前前向传播的完整输入元组
        :type inputs: tuple[object, ...]
        :param states: 待物化的显式状态
        :type states: tuple[object, ...]
        :param step_mode: 当前前向传播的步进模式，取 ``"s"`` 或 ``"m"``
        :type step_mode: str
        :return: 可传入 functional forward 的状态
        :rtype: tuple[object, ...]

        ----

        .. _MemoryModule.materialize_states-en:

        * **English**

        The default implementation returns ``states`` unchanged. Modules that
        need to turn scalar or empty states into input-dependent tensors may
        override this method. ``inputs`` contains the complete inputs of the
        current forward pass; implementations select an appropriate shape and
        device reference according to ``step_mode``. Implementations must not
        mutate module memories or the supplied ``states``.

        :param inputs: Complete input tuple of the current forward pass
        :type inputs: tuple[object, ...]
        :param states: Explicit states to materialize
        :type states: tuple[object, ...]
        :param step_mode: Step mode of the current forward pass, ``"s"`` or ``"m"``
        :type step_mode: str
        :return: States ready for functional forward
        :rtype: tuple[object, ...]
        """
        return states

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.single_step_functional_forward-cn>` | :ref:`English <MemoryModule.single_step_functional_forward-en>`

        ----

        .. _MemoryModule.single_step_functional_forward-cn:

        * **中文**

        使用显式状态执行单步前向传播。实现不得修改本模块注册的 memory
        或传入的 ``states``。``states`` 的顺序与当前模块的
        ``self._memories`` 一致，不包含子模块状态。复合模块的完整状态由
        :func:`to_functional_forward` 负责展开。

        :param inputs: 单步输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块的显式状态元组
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: 当子类未实现单步 functional forward 时抛出

        ----

        .. _MemoryModule.single_step_functional_forward-en:

        * **English**

        Run a single-step forward pass with explicit state. The implementation
        must not mutate this module's registered memories or the supplied
        ``states``. State order follows ``self._memories`` and excludes states
        owned by child modules. Use :func:`to_functional_forward` to flatten the
        complete state of a composite module.

        :param inputs: Tuple of single-step input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Tuple of explicit states owned by this module
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: If the subclass does not implement single-step functional forward
        """
        raise NotImplementedError(
            f"{self._get_name()} does not implement single_step_functional_forward."
        )

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.multi_step_functional_forward-cn>` | :ref:`English <MemoryModule.multi_step_functional_forward-en>`

        ----

        .. _MemoryModule.multi_step_functional_forward-cn:

        * **中文**

        使用显式状态执行多步前向传播。输入张量的第 0 维为时间维。
        默认实现逐时间步调用 :meth:`single_step_functional_forward`；具有
        专用多步实现或 kernel 的子类可以重写本方法。实现不得修改本模块
        注册的 memory 或传入的 ``states``。

        :param inputs: 多步输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块的显式状态元组
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]

        ----

        .. _MemoryModule.multi_step_functional_forward-en:

        * **English**

        Run a multi-step forward pass with explicit state. Dimension 0 of each
        input tensor is the time dimension. The default implementation calls
        :meth:`single_step_functional_forward` at each time step. Subclasses with
        a specialized sequence implementation or kernel may override this method.
        The implementation must not mutate this module's registered memories or
        the supplied ``states``.

        :param inputs: Tuple of multi-step input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Tuple of explicit states owned by this module
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        """
        output_steps = []
        for t in range(inputs[0].shape[0]):
            outputs, states = self.single_step_functional_forward(
                tuple(x[t] for x in inputs), states, **kwargs
            )
            output_steps.append(outputs)

        return (
            tuple(
                torch.stack(output_seq)
                for output_seq in zip(*output_steps, strict=True)
            ),
            states,
        )

    def functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.functional_forward-cn>` | :ref:`English <MemoryModule.functional_forward-en>`

        ----

        .. _MemoryModule.functional_forward-cn:

        * **中文**

        先调用 :meth:`materialize_states`，再按当前 ``step_mode`` 调用单步或
        多步 functional forward。

        :param inputs: 输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块的显式状态元组
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 当 ``step_mode`` 不是 ``"s"`` 或 ``"m"`` 时抛出

        ----

        .. _MemoryModule.functional_forward-en:

        * **English**

        Call :meth:`materialize_states`, then dispatch to single-step or
        multi-step functional forward according to the current ``step_mode``.

        :param inputs: Tuple of input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Tuple of explicit states owned by this module
        :type states: tuple[object, ...]
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: If ``step_mode`` is neither ``"s"`` nor ``"m"``
        """
        if self.step_mode == "s":
            states = self.materialize_states(inputs, states, "s")
            return self.single_step_functional_forward(inputs, states, **kwargs)
        if self.step_mode == "m":
            states = self.materialize_states(inputs, states, "m")
            return self.multi_step_functional_forward(inputs, states, **kwargs)
        raise ValueError(self.step_mode)

    def single_step_forward(self, x: torch.Tensor, *args, **kwargs):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.single_step_forward-cn>` | :ref:`English <MemoryModule.single_step_forward-en>`

        ----

        .. _MemoryModule.single_step_forward-cn:

        * **中文**

        基于 :meth:`single_step_functional_forward` 执行单步前向传播：读取
        ``self._memories``，执行显式状态转移，再写回更新后的状态。

        :param x: 输入张量，约定 ``shape = [N, *]``，其中 ``N`` 通常为 batch 维
        :type x: torch.Tensor

        :return: 单步前向传播的输出
        :rtype: object
        :raises ValueError: 更新状态数量与已注册 memory 数量不一致时抛出

        ----

        .. _MemoryModule.single_step_forward-en:

        * **English**

        Run a single-step forward pass through
        :meth:`single_step_functional_forward`: read ``self._memories``, execute
        the explicit state transition, and write the updated states back.

        :param x: Input tensor, conventionally with ``shape = [N, *]`` where ``N`` is usually the batch dimension
        :type x: torch.Tensor

        :return: Output of the single-step forward pass
        :rtype: object
        :raises ValueError: If the number of updated states does not match the registered memories
        """
        inputs = (x, *args)
        memories = self._memories
        states = self.materialize_states(inputs, tuple(memories.values()), "s")
        outputs, updated_states = self.single_step_functional_forward(
            inputs, states, **kwargs
        )
        _commit_states(memories, updated_states)
        return outputs[0] if len(outputs) == 1 else outputs

    def multi_step_forward(self, x_seq: torch.Tensor, *args, **kwargs):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.multi_step_forward-cn>` | :ref:`English <MemoryModule.multi_step_forward-en>`

        ----

        .. _MemoryModule.multi_step_forward-cn:

        * **中文**

        基于 :meth:`multi_step_functional_forward` 执行多步前向传播：读取
        ``self._memories``，执行显式状态转移，再写回更新后的状态。

        :param x_seq: 输入序列张量，约定 ``shape = [T, N, *]``，其中第 0 维为时间维
        :type x_seq: torch.Tensor

        :return: 按时间堆叠的输出序列
        :rtype: torch.Tensor

        :raises ValueError: 更新状态数量与已注册 memory 数量不一致时抛出

        ----

        .. _MemoryModule.multi_step_forward-en:

        * **English**

        Run a multi-step forward pass through
        :meth:`multi_step_functional_forward`: read ``self._memories``, execute
        the explicit state transition, and write the updated states back.

        :param x_seq: Input sequence tensor, conventionally with ``shape = [T, N, *]`` and the time axis at dimension 0
        :type x_seq: torch.Tensor

        :return: Output sequence stacked along the time dimension
        :rtype: torch.Tensor

        :raises ValueError: If the number of updated states does not match the registered memories
        """
        inputs = (x_seq, *args)
        memories = self._memories
        states = self.materialize_states(inputs, tuple(memories.values()), "m")
        outputs, updated_states = self.multi_step_functional_forward(
            inputs, states, **kwargs
        )
        _commit_states(memories, updated_states)
        return outputs[0] if len(outputs) == 1 else outputs

    def forward(self, *args, **kwargs):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.forward-cn>` | :ref:`English <MemoryModule.forward-en>`

        ----

        .. _MemoryModule.forward-cn:

        * **中文**

        按 ``step_mode`` 调用 :meth:`single_step_forward` 或
        :meth:`multi_step_forward`。functional 状态读写由这两个方法负责。

        :return: 与当前 ``step_mode`` 对应的前向传播结果
        :rtype: object

        :raises ValueError: 当 ``self.step_mode`` 既不是 ``"s"`` 也不是 ``"m"`` 时抛出

        ----

        .. _MemoryModule.forward-en:

        * **English**

        Dispatch to :meth:`single_step_forward` or :meth:`multi_step_forward`
        according to ``step_mode``. Those methods own functional state loading
        and committing.

        :return: Forward result selected according to the current ``step_mode``
        :rtype: object

        :raises ValueError: Raised when ``self.step_mode`` is neither ``"s"`` nor ``"m"``
        """
        if self.step_mode == "s":
            return self.single_step_forward(*args, **kwargs)
        if self.step_mode == "m":
            return self.multi_step_forward(*args, **kwargs)
        raise ValueError(self.step_mode)

    def extra_repr(self):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.extra_repr-cn>` | :ref:`English <MemoryModule.extra_repr-en>`

        ----

        .. _MemoryModule.extra_repr-cn:

        * **中文**

        返回附加到 ``nn.Module.__repr__`` 输出中的摘要字符串。

        :return: 附加到模块字符串表示中的步进模式摘要。
        :rtype: str

        ----

        .. _MemoryModule.extra_repr-en:

        * **English**

        Return the summary string appended to ``nn.Module.__repr__``.

        :return: Step-mode summary appended to the module string representation.
        :rtype: str
        """
        return f"step_mode={self.step_mode}"

    def register_memory(self, name: str, value):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.register_memory-cn>` | :ref:`English <MemoryModule.register_memory-en>`

        ----

        .. _MemoryModule.register_memory-cn:

        * **中文**

        将变量存入用于保存有状态变量（例如脉冲神经元的膜电位）的字典中。这个变量将被初始化为 ``value`` 。
        每次调用 ``self.reset()`` 函数后， ``self.name`` 都会被重置为 ``value`` 。

        .. warning::

            若状态变量是个 ``torch.Tensor`` ，则 **不应对其做原地修改操作** 。

        :param name: 状态变量的名字
        :type name: str
        :param value: 状态变量的初始与重制值
        :type value: object

        :raises AssertionError: 当 ``name`` 已经是模块现有成员属性时抛出

        ----

        .. _MemoryModule.register_memory-en:

        * **English**

        Register the state variable to memory dict, which saves stateful variables (e.g.,
        the membrane potential of a spiking neuron). The variable will be initialized as
        ``value`` . ``self.name`` will be set to ``value`` after calling ``self.reset()`` .

        .. warning::

            **Do not modify the state variable in-place** if it's a ``torch.Tensor`` .

        :param name: state variable's name
        :type name: str
        :param value: state variable's initial and reset value
        :type value: object

        :raises AssertionError: Raised when ``name`` already exists as an attribute of the module
        """
        assert not hasattr(self, name), f"{name} has been set as a member variable!"
        self._memories[name] = value
        self.set_reset_value(name, value)

    def reset(self):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.reset-cn>` | :ref:`English <MemoryModule.reset-en>`

        ----

        .. _MemoryModule.reset-cn:

        * **中文**

        重置所有有状态变量为重制值。

        若当前状态与重制值均为同形状、同 dtype、同 device 的张量，则优先原地恢复；
        否则使用复制或重新赋值恢复。


        ----

        .. _MemoryModule.reset-en:

        * **English**

        Reset all stateful variables to their reset values.

        If both the current state and the reset value are tensors with the same
        shape, dtype, and device, the state is restored in-place whenever
        possible; otherwise it falls back to copy or reassignment.
        """
        for key in self._memories.keys():
            cur = self._memories[key]
            rv = self._memories_rv[key]
            if (
                isinstance(cur, torch.Tensor)
                and isinstance(rv, torch.Tensor)
                and cur.shape == rv.shape
                and cur.dtype == rv.dtype
                and cur.device == rv.device
            ):
                # detach_() breaks stale autograd graphs before in-place copy.
                # Falls back to deepcopy when cur is a view tensor
                # (detach_() raises RuntimeError on views).
                try:
                    cur.detach_()
                except RuntimeError:
                    self._memories[key] = rv.detach().clone()
                else:
                    cur.copy_(rv)
            elif isinstance(cur, torch.Tensor) and isinstance(rv, (int, float)):
                # Preserve Python-scalar sentinel semantics so the next forward
                # can materialize a fresh tensor with the new runtime shape.
                self._memories[key] = rv
            else:
                self._memories[key] = copy.deepcopy(rv)

    def set_reset_value(self, name: str, value: object) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.set_reset_value-cn>` | :ref:`English <MemoryModule.set_reset_value-en>`

        ----

        .. _MemoryModule.set_reset_value-cn:

        * **中文**

        深拷贝 ``value`` 作为状态变量 ``self.name`` 的重置值。

        :param name: 状态变量名称
        :type name: str
        :param value: 新的重置值。内置输入队列接受张量列表或元组。深拷贝的
            队列保留 ``requires_grad``，其中的张量是独立的叶张量。
        :type value: object

        ----

        .. _MemoryModule.set_reset_value-en:

        * **English**

        Store a deep copy of ``value`` as the reset value of ``self.name``.

        :param name: Name of the state variable
        :type name: str
        :param value: New reset value. Built-in input queues accept lists or
            tuples of tensors. A deep copy of a queue preserves ``requires_grad``
            and contains independent leaf tensors.
        :type value: object
        """
        if isinstance(self._memories.get(name), _TensorQueue):
            value = _TensorQueue(value)
        self._memories_rv[name] = copy.deepcopy(value)

    def get_reset_value(self, name: str) -> object:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.get_reset_value-cn>` | :ref:`English <MemoryModule.get_reset_value-en>`

        ----

        .. _MemoryModule.get_reset_value-cn:

        * **中文**

        获取状态变量 ``self.name`` 的重置值。

        :param name: 状态变量名称
        :type name: str
        :return: 状态变量的重置值
        :rtype: object
        :raises KeyError: 当 ``name`` 不是已注册的状态变量，或没有设置重置值时抛出

        ----

        .. _MemoryModule.get_reset_value-en:

        * **English**

        Get the reset value of state variable ``self.name``.

        :param name: Name of the state variable
        :type name: str
        :return: Reset value of the state variable
        :rtype: object
        :raises KeyError: Raised when ``name`` is not a registered state variable, or has no reset value
        """
        if name not in self._memories:
            raise KeyError(f"{name} is not a registered memory.")
        if name not in self._memories_rv:
            raise KeyError(f"{name} has no reset value. Call set_reset_value first.")
        return self._memories_rv[name]

    def __getattr__(self, name: str):
        #! use self.__dict__ instead of direct access to avoid infinite recursion
        if "_memories" in self.__dict__:
            memories = self.__dict__["_memories"]
            if name in memories:
                return memories[name]

        return super().__getattr__(name)

    def __setattr__(self, name: str, value) -> None:
        #! use self.__dict__ instead of direct access to avoid infinite recursion
        _memories = self.__dict__.get("_memories")
        if _memories is not None and name in _memories:
            if type(_memories[name]) is _TensorQueue:
                value = _TensorQueue(value)
            _memories[name] = value
        else:
            super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in self._memories:
            del self._memories[name]
            del self._memories_rv[name]
        else:
            return super().__delattr__(name)

    def __dir__(self):
        module_attrs = dir(self.__class__)
        attrs = list(self.__dict__.keys())
        parameters = list(self._parameters.keys())
        modules = list(self._modules.keys())
        buffers = list(self._buffers.keys())
        memories = list(self._memories.keys())
        keys = module_attrs + attrs + parameters + modules + buffers + memories

        # Eliminate attrs that are not legal Python variable names
        keys = [key for key in keys if not key[0].isdigit()]

        return sorted(keys)

    def memories(self) -> Generator:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.memories-cn>` | :ref:`English <MemoryModule.memories-en>`

        ----

        .. _MemoryModule.memories-cn:

        * **中文**

        :return: 返回一个所有状态变量的生成器
        :rtype: Generator

        ----

        .. _MemoryModule.memories-en:

        * **English**

        :return: a generator over all stateful variables
        :rtype: Generator
        """
        for value in self._memories.values():
            yield value

    def named_memories(self) -> Generator:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.named_memories-cn>` | :ref:`English <MemoryModule.named_memories-en>`

        ----

        .. _MemoryModule.named_memories-cn:

        * **中文**

        :return: 返回一个所有状态变量名称及其值的生成器
        :rtype: Generator

        ----

        .. _MemoryModule.named_memories-en:

        * **English**

        :return: a generator over all stateful variables' names and values
        :rtype: Generator
        """
        for name, value in self._memories.items():
            yield name, value

    def detach(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.detach-cn>` | :ref:`English <MemoryModule.detach-en>`

        ----

        .. _MemoryModule.detach-cn:

        * **中文**

        将状态张量与计算图分离，包括输入队列和自定义 ``list``、``tuple``、
        ``dict`` 状态中的张量。保留队列顺序和数值，不原地修改调用方的张量。

        .. tip::

            可以使用这个函数实现TBPTT (Truncated Back Propagation Through Time)。


        ----

        .. _MemoryModule.detach-en:

        * **English**

        Detach state tensors, including those in input queues and user-defined
        ``list``, ``tuple`` and ``dict`` memories. Queue order and values are preserved.
        Caller-owned tensors are left unchanged.

        .. admonition:: Tip
            :class: tip

            We can use this function to implement TBPTT (Truncated Back Propagation Through Time).
        """

        for key, value in self._memories.items():
            if isinstance(value, (torch.Tensor, _TensorQueue)):
                self._memories[key] = value.detach()
            elif isinstance(value, (list, tuple, dict)):
                self._memories[key] = _detach_state(value)

    def _apply(self, fn):
        for memories in (self._memories, self._memories_rv):
            for key, value in memories.items():
                if isinstance(value, torch.Tensor):
                    memories[key] = fn(value)
                elif isinstance(value, _TensorQueue):
                    memories[key] = value._apply(fn)
        return super()._apply(fn)

    def _replicate_for_data_parallel(self):
        replica = super()._replicate_for_data_parallel()
        replica._memories = self._memories.copy()
        replica._memories_rv = self._memories_rv.copy()
        for memories in (replica._memories, replica._memories_rv):
            for key, value in memories.items():
                if isinstance(value, _TensorQueue):
                    memories[key] = _TensorQueue(value)
        return replica


def named_memories(module: nn.Module, prefix: str = "") -> Generator:
    r"""
    **API Language** - :ref:`中文 <named_memories-cn>` | :ref:`English <named_memories-en>`

    ----

    .. _named_memories-cn:

    * **中文**

    递归地生成模块树中的所有状态变量。类似于 ``named_parameters()`` 方法。

    :param module: 目标模块
    :type module: torch.nn.Module

    :param prefix: 名称前缀
    :type prefix: str

    :return: 状态变量名称和值的生成器
    :rtype: Generator

    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _named_memories-en:

    * **English**

    Recursively yield all memory variables in a module tree. Similar to ``named_parameters()`` .

    :param module: the target module
    :type module: torch.nn.Module

    :param prefix: name prefix
    :type prefix: str

    :return: a generator of memory variable names and values
    :rtype: Generator

    :raises RecursionError: Raised if traversing the module tree exceeds Python recursion limits
    """
    if isinstance(module, MemoryModule):
        for name, value in module.named_memories():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, value

    for child_name, child in module.named_children():
        child_prefix = f"{prefix}.{child_name}" if prefix else child_name
        yield from named_memories(child, prefix=child_prefix)


def memories(module: nn.Module) -> Generator:
    r"""
    **API Language** - :ref:`中文 <memories-cn>` | :ref:`English <memories-en>`

    ----

    .. _memories-cn:

    * **中文**

    递归地生成模块树中的所有状态变量值。类似于 ``parameters()`` 方法。

    :param module: 目标模块
    :type module: nn.Module

    :return: 状态变量值的生成器
    :rtype: Generator

    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _memories-en:

    * **English**

    Recursively yield all memory variables in a module tree. Similar to ``parameters()`` .

    :param module: the target module
    :type module: nn.Module

    :return: a generator of memory variable values
    :rtype: Generator

    :raises RecursionError: Raised if traversing the module tree exceeds Python recursion limits
    """
    for _, value in named_memories(module):
        yield value


def extract_memories(module: nn.Module) -> list:
    r"""
    **API Language** - :ref:`中文 <extract_memories-cn>` | :ref:`English <extract_memories-en>`

    ----

    .. _extract_memories-cn:

    * **中文**

    提取模块中所有的状态变量值并返回列表。内置输入队列以张量元组返回，
    保留提取时的顺序和张量引用。后续入队和出队不会改变此元组。

    :param module: 目标模块
    :type module: torch.nn.Module

    :return: 状态变量值的列表
    :rtype: list

    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _extract_memories-en:

    * **English**

    Return all memory values as a list. Each built-in input queue is a tuple of
    tensor references in their current order. Later queue updates leave this
    tuple unchanged.

    :param module: the target module
    :type module: torch.nn.Module

    :return: a list of memory variable values
    :rtype: list

    :raises RecursionError: Raised if traversing the module tree exceeds Python recursion limits
    """
    return [
        tuple(value) if isinstance(value, _TensorQueue) else value
        for value in memories(module)
    ]


def load_memories(module: nn.Module, memory_list: list) -> None:
    r"""
    **API Language** - :ref:`中文 <load_memories-cn>` | :ref:`English <load_memories-en>`

    ----

    .. _load_memories-cn:

    * **中文**

    将状态变量列表加载到模块中。内置输入队列接受张量元组或列表。模块复制
    队列容器，保留张量引用及其计算图。

    :param module: 目标模块
    :type module: torch.nn.Module

    :param memory_list: 状态变量值列表
    :type memory_list: list

    :raises ValueError: 当 ``memory_list`` 的长度与 ``module`` 当前状态变量数量不一致时抛出

    ----

    .. _load_memories-en:

    * **English**

    Load memory variables from a list into the module. Built-in input queues
    accept tuples or lists of tensors. The module copies the queue container
    and preserves tensor references and their autograd history.

    :param module: the target module
    :type module: torch.nn.Module

    :param memory_list: list of memory variable values
    :type memory_list: list

    :raises ValueError: Raised when the length of ``memory_list`` does not match the number of current memory variables in ``module``
    """

    def _assign_memory_by_name(module: nn.Module, name: str, value):
        parts = name.split(".")
        obj = module
        for p in parts[:-1]:
            obj = getattr(obj, p)
        setattr(obj, parts[-1], value)

    named = list(named_memories(module))

    if len(named) != len(memory_list):
        raise ValueError(
            f"Memory length mismatch: model has {len(named)} memories "
            f"but list contains {len(memory_list)}"
        )

    for (name, _), value in zip(named, memory_list):
        _assign_memory_by_name(module, name, value)


def to_functional_forward(
    module: nn.Module, fn: Optional[Callable] = None
) -> Callable[..., tuple[tuple[torch.Tensor, ...], tuple[object, ...]]]:
    r"""
    **API Language** - :ref:`中文 <to_functional_forward-cn>` | :ref:`English <to_functional_forward-en>`

    ----

    .. _to_functional_forward-cn:

    * **中文**

    给定一个可能包含隐式状态变量（记忆，memory）的模块，获取其显式状态的前向传播函数。

    返回的函数签名为
    ``(inputs, states, **kwargs) -> (outputs, updated_states)`` ，
    其中：

    - ``inputs`` 为原始 ``forward`` 所需的常规输入参数；
    - ``states`` 为当前模块中所有状态变量的值，其顺序与 ``extract_memories(module)`` 一致；
    - ``outputs`` 为原始 ``forward`` 的输出结果；
    - ``new_states`` 为执行前向传播后更新得到的状态变量。

    单个输入和输出也使用 tuple 包装。状态顺序与
    ``extract_memories(module)`` 一致。

    .. note::

        转换优先直接使用 MemoryModule 的 functional 实现，并使用同一方式组合
        扁平的 ``nn.Sequential``。其他模块通过既有 memory 接口临时换入显式状态。

    .. warning::

        如果某个状态变量为 ``torch.Tensor`` ，则其不应在 ``module.forward`` 中被原地修改。否则，
        会导致输入给前向传播函数的状态变量被修改，导致意想不到的错误。

    :param module: 目标模块
    :type module: torch.nn.Module

    :param fn: 含隐式状态的前向传播函数。若为 ``None`` ，则默认使用 ``module.forward`` 。
           该参数可用于指定特殊的前向传播函数（如， ``module`` 的父类的 ``forward`` ）。默认值
           为 ``None`` 。
    :type fn: Optional[Callable]

    :return: 带有显式输入输出状态的前向传播函数
    :rtype: Callable

    :raises ValueError: 调用时的状态数量与模块的 memory 数量不一致

    ----

    .. _to_functional_forward-en:

    * **English**

    Given a module that may contain implicit state variables, get the forward function
    with explicit state variables.

    The returned function has the signature
    ``(inputs, states, **kwargs) -> (outputs, updated_states)``
    where:

    - ``inputs`` are the regular input arguments required by the original ``forward``;
    - ``states`` are the current memory variable values, in the same order as
      returned by ``extract_memories(module)``;
    - ``outputs`` are the outputs of the original ``forward`` method;
    - ``new_states`` are the updated memory variables after the forward pass.

    Single inputs and outputs are still wrapped in tuples. State order matches
    ``extract_memories(module)``.

    .. note::

        Conversion first uses a MemoryModule functional implementation directly and
        composes flat ``nn.Sequential`` modules in the same way. Other modules
        temporarily load explicit states through the existing memory interface.

    .. warning::

        If a state variable is a ``torch.Tensor``, it should not be modified in-place
        in ``module.forward``. Otherwise, the provided states will be modified,
        which may lead to unexpected errors.

    :param module: the target module
    :type module: torch.nn.Module

    :param fn: the forward function to be used. If ``None``, ``module.forward`` is used
           by default. This argument can be used to explicitly specify another forward
           function (e.g., the ``forward`` method of ``module``'s parent class).
           Defaults to ``None``.
    :type fn: Optional[Callable]

    :return: a functional-style forward function with grouped inputs and states
    :rtype: Callable
    :raises ValueError: If the state count differs from the module's memory count

    ----

    * **代码示例 | Example**

    .. code:: python

        import torch
        import torch.nn as nn
        from spikingjelly.activation_based import base

        class StatefulModule(base.MemoryModule):
            def __init__(self):
                super().__init__()
                self.register_memory("counter", torch.tensor(0.0))
                self.linear = nn.Linear(10, 5)

            def single_step_forward(self, x):
                self.counter = self.counter + 1.0
                return self.linear(x)

        module = StatefulModule()
        f_forward = base.to_functional_forward(module)
        x = torch.randn(3, 10)
        initial_state = torch.tensor(0.0)
        outputs, new_states = f_forward((x,), (initial_state,))

        assert torch.equal(outputs[0], module.linear(x))
        assert torch.equal(new_states[0], initial_state + 1.0)
    """
    memory_modules = [
        child for child in module.modules() if isinstance(child, MemoryModule)
    ]
    num_states = sum(len(child._memories) for child in memory_modules)

    def check_state_count(states: tuple[object, ...]) -> None:
        if len(states) != num_states:
            raise ValueError(
                f"{module.__class__.__name__} expected {num_states} states, "
                f"but got {len(states)}."
            )

    def has_functional_forward(memory_module: MemoryModule) -> bool:
        return (
            type(memory_module).functional_forward
            is not MemoryModule.functional_forward
            or type(memory_module).single_step_functional_forward
            is not MemoryModule.single_step_functional_forward
            or (
                memory_module.step_mode == "m"
                and type(memory_module).multi_step_functional_forward
                is not MemoryModule.multi_step_functional_forward
            )
        )

    if fn is None and isinstance(module, MemoryModule):
        if has_functional_forward(module) and len(memory_modules) == 1:

            def direct_forward(
                inputs: tuple[torch.Tensor, ...],
                states: tuple[object, ...],
                **kwargs: object,
            ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
                check_state_count(states)
                return module.functional_forward(inputs, states, **kwargs)

            return direct_forward

    if (
        fn is None
        and isinstance(module, nn.Sequential)
        and getattr(module.forward, "__func__", None) is nn.Sequential.forward
    ):
        children = list(module._modules.values())
        child_state_counts = [
            len(child._memories)
            if isinstance(child, MemoryModule) and has_functional_forward(child)
            else 0
            for child in children
        ]

        if sum(child_state_counts) == num_states:

            def sequential_forward(
                inputs: tuple[torch.Tensor, ...],
                states: tuple[object, ...],
                **kwargs: object,
            ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
                check_state_count(states)
                outputs = inputs
                updated_states = []
                offset = 0
                for index, (child, state_count) in enumerate(
                    zip(children, child_state_counts)
                ):
                    child_kwargs = kwargs if index == 0 else {}
                    if state_count:
                        child_states = states[offset : offset + state_count]
                        outputs, child_updated_states = child.functional_forward(
                            outputs, child_states, **child_kwargs
                        )
                        updated_states.extend(child_updated_states)
                        offset += state_count
                    else:
                        result = child(*outputs, **child_kwargs)
                        outputs = (
                            tuple(result)
                            if isinstance(result, (tuple, list))
                            else (result,)
                        )
                return outputs, tuple(updated_states)

            return sequential_forward

        def forward_fn(*inputs, **kwargs):
            outputs = inputs
            for index, child in enumerate(module._modules.values()):
                result = child(*outputs, **(kwargs if index == 0 else {}))
                outputs = (
                    tuple(result) if isinstance(result, (tuple, list)) else (result,)
                )
            return outputs[0] if len(outputs) == 1 else outputs

    else:
        forward_fn = module.forward if fn is None else fn

    def fallback_forward(
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        check_state_count(states)
        original_states = extract_memories(module)
        load_memories(module, list(states))
        try:
            outputs = forward_fn(*inputs, **kwargs)
            if isinstance(outputs, (tuple, list)):
                outputs = tuple(outputs)
            else:
                outputs = (outputs,)
            updated_states = tuple(extract_memories(module))
        finally:
            load_memories(module, original_states)
        return outputs, updated_states

    return fallback_forward
