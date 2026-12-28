import copy
from collections.abc import MutableSequence
from typing import Callable, Generator, Iterable, Iterator, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class StepModule:
    r"""
    **API Language** - :ref:`中文 <StepModule-cn>` | :ref:`English <StepModule-en>`

    ----

    .. _StepModule-cn:

    * **中文**

    ``step_mode`` 决定模块一次处理一个时间步（``"s"``）还是一段序列（``"m"``）。
    ``StepModule`` 默认使用单步模式。子类可以指定自己的默认模式，
    例如 :class:`MultiStepModule` 只支持多步模式。

    按照 ``StepModule`` 的默认实现，直接写 ``module.step_mode = "m"``
    只会修改 ``module`` 自身的模式。即使 ``set_step_mode_visits_children``
    为 ``True``，子模块的模式也保持不变。

    要同时切换多层的模式，请调用
    :func:`functional.set_step_mode <spikingjelly.activation_based.functional.net_config.set_step_mode>`。
    这个函数先设置当前模块的模式，再根据 ``set_step_mode_visits_children``
    决定是否继续访问子模块。

    * 默认值为 ``True``，函数会继续访问子模块。
    * 设为 ``False`` 时，函数会跳过子模块，继续处理网络的其他分支。

    例如，循环容器将这个属性设为 ``False``。调用
    ``functional.set_step_mode(container, "m")`` 后，容器接收整段序列，
    每次只把一个时间步传给内部神经元，因此神经元仍使用单步模式。

    容器在构造时检查单步模式，也遵循相同的遍历规则。

    ----

    .. _StepModule-en:

    * **English**

    ``step_mode`` determines whether a module processes one step (``"s"``) or
    a sequence (``"m"``) per call. ``StepModule`` defaults to single-step mode.
    Subclasses can set their own default. For example, :class:`MultiStepModule`
    supports only multi-step mode.

    With the default ``StepModule`` setter, ``module.step_mode = "m"`` changes
    only ``module``. Its children keep their modes even when
    ``set_step_mode_visits_children`` is ``True``.

    To switch several layers at once, call
    :func:`functional.set_step_mode <spikingjelly.activation_based.functional.net_config.set_step_mode>`.
    The function sets the current module's mode, then checks
    ``set_step_mode_visits_children`` to decide whether to visit the children.

    * ``True`` (default) means visit the children.
    * ``False`` means skip the children and continue with other branches.

    For example, a recurrent container sets this flag to ``False``. After
    ``functional.set_step_mode(container, "m")``, the container accepts a whole
    sequence and feeds its neuron one step at a time. The neuron stays in
    single-step mode.

    Containers follow the same traversal rules when checking for single-step
    layers at construction.
    """

    set_step_mode_visits_children = True
    _step_mode = "s"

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

        将本模块的步进模式设置为 ``value``，子模块的模式保持不变。

        :param value: 步进模式
        :type value: str

        :raises ValueError: 当 ``value`` 不在 ``self.supported_step_mode()`` 中时抛出

        ----

        .. _StepModule.step_mode-setter-en:

        * **English**

        Set this module's mode to ``value`` without changing its children.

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

    _step_mode = "m"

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


def _check_queue_items(items: Iterable[torch.Tensor]) -> None:
    for item in items:
        if not isinstance(item, torch.Tensor):
            raise TypeError(f"TensorQueue requires tensors, got {type(item).__name__}.")


def _checked_tensors(tensors: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    items = list(tensors)
    _check_queue_items(items)
    return items


class TensorQueue(MutableSequence[torch.Tensor]):
    __slots__ = ("_items",)

    def __init__(self, tensors: Iterable[torch.Tensor] = ()) -> None:
        r"""
        **API Language** - :ref:`中文 <base-TensorQueue-cn>` | :ref:`English <base-TensorQueue-en>`

        ----

        .. _base-TensorQueue-cn:

        * **中文**

        按从旧到新的顺序保存张量引用的可变序列。使用 ``append(x)`` 入队，
        使用 ``pop(0)`` 取出最旧的张量。索引赋值接受单个张量，切片赋值接受
        由张量组成的可迭代对象。将队列传给
        :meth:`MemoryModule.register_memory` 后，张量随模块转换设备和数据类型。
        :meth:`MemoryModule.reset` 恢复注册时的深拷贝，默认恢复为空队列。
        :meth:`detach` 返回新队列，不修改原队列中的张量。

        :param tensors: 初始张量的可迭代对象，默认空。张量的形状、设备和
            数据类型由使用队列的模块决定。
        :type tensors: Iterable[torch.Tensor]
        :raises TypeError: 任一元素不是张量时。

        ----

        .. _base-TensorQueue-en:

        * **English**

        A mutable sequence of tensor references ordered from oldest to newest.
        Use ``append(x)`` to enqueue and ``pop(0)`` to take the oldest tensor.
        Assign a single tensor to an index and an iterable of tensors to a slice.
        After :meth:`MemoryModule.register_memory`, queued tensors follow
        the module's device and dtype conversions. :meth:`MemoryModule.reset`
        restores a deep copy of the initial queue, empty by default.
        :meth:`detach` returns a new queue without changing the tensors in the
        original queue.

        :param tensors: Initial iterable of tensors, empty by default. The module
            using the queue determines shape, device and dtype requirements.
        :type tensors: Iterable[torch.Tensor]
        :raises TypeError: If any item is not a tensor.
        """
        self._items = _checked_tensors(tensors)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[torch.Tensor]:
        return iter(self._items)

    def __getitem__(self, index: int | slice) -> torch.Tensor | list[torch.Tensor]:
        return self._items[index]

    def __setitem__(
        self, index: int | slice, value: torch.Tensor | Iterable[torch.Tensor]
    ) -> None:
        if isinstance(index, slice):
            value = (
                value._items if type(value) is TensorQueue else _checked_tensors(value)
            )
        elif not isinstance(value, torch.Tensor):
            raise TypeError(
                f"TensorQueue requires tensors, got {type(value).__name__}."
            )
        self._items[index] = value

    def __delitem__(self, index: int | slice) -> None:
        del self._items[index]

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TensorQueue):
            other = other._items
        return self._items == other

    def insert(self, index: int, tensor: torch.Tensor) -> None:
        r"""
        **API Language** - :ref:`中文 <base-TensorQueue-insert-cn>` | :ref:`English <base-TensorQueue-insert-en>`

        ----

        .. _base-TensorQueue-insert-cn:

        * **中文**

        按列表索引在指定位置前插入张量引用。

        :param index: 插入位置，负值从队尾计数。
        :type index: int
        :param tensor: 要插入的张量。
        :type tensor: torch.Tensor
        :raises TypeError: 元素不是张量时。

        ----

        .. _base-TensorQueue-insert-en:

        * **English**

        Insert a tensor reference before the given list index.

        :param index: Insertion index. Negative indices count from the end.
        :type index: int
        :param tensor: Tensor to insert.
        :type tensor: torch.Tensor
        :raises TypeError: If the item is not a tensor.
        """
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"TensorQueue requires tensors, got {type(tensor).__name__}."
            )
        self._items.insert(index, tensor)

    def extend(self, tensors: Iterable[torch.Tensor]) -> None:
        r"""
        **API Language** - :ref:`中文 <base-TensorQueue-extend-cn>` | :ref:`English <base-TensorQueue-extend-en>`

        ----

        .. _base-TensorQueue-extend-cn:

        * **中文**

        检查所有元素后，按迭代顺序将张量引用追加到队尾。

        :param tensors: 要追加的张量序列。
        :type tensors: Iterable[torch.Tensor]
        :raises TypeError: 任一元素不是张量时，队列保持不变。

        ----

        .. _base-TensorQueue-extend-en:

        * **English**

        Check all items before appending tensor references in iteration order.

        :param tensors: Iterable of tensors to append.
        :type tensors: Iterable[torch.Tensor]
        :raises TypeError: If any item is not a tensor. The queue stays unchanged.
        """
        self._items.extend(_checked_tensors(tensors))

    def __copy__(self) -> "TensorQueue":
        return TensorQueue(self)

    def __deepcopy__(self, memo: dict) -> "TensorQueue":
        result = TensorQueue()
        for item in self:
            # PyTorch cannot deepcopy a non-leaf, including a converted reset value.
            if not item.is_leaf and id(item) not in memo:
                memo[id(item)] = (
                    item.detach().clone().requires_grad_(item.requires_grad)
                )
            result.append(copy.deepcopy(item, memo))
        return result

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> "TensorQueue":
        return TensorQueue(map(fn, self))

    def detach(self) -> "TensorQueue":
        r"""
        **API Language** - :ref:`中文 <base-TensorQueue-detach-cn>` | :ref:`English <base-TensorQueue-detach-en>`

        ----

        .. _base-TensorQueue-detach-cn:

        * **中文**

        将每个张量与计算图分离。原队列和调用方的张量保持不变。

        :return: 与原队列顺序相同的新队列。每个张量与原张量共享存储。
        :rtype: TensorQueue

        ----

        .. _base-TensorQueue-detach-en:

        * **English**

        Detach each tensor from autograd, leaving the original queue and its
        tensors unchanged.

        :return: A new queue in the same order. Each tensor shares storage with
            the original tensor.
        :rtype: TensorQueue
        """
        return self._apply(torch.Tensor.detach)


def _check_memory(name: str, value: object, current: object = None) -> None:
    if type(value) is torch.Tensor and (
        current is None or type(current) is torch.Tensor
    ):
        return
    if current is not None and isinstance(current, TensorQueue):
        if not isinstance(value, TensorQueue):
            raise TypeError(f"Memory {name!r} requires a TensorQueue.")
    elif (
        value is not None
        and type(value) not in (int, float)
        and not isinstance(value, torch.Tensor)
    ):
        raise TypeError(
            f"Memory {name!r} must be a tensor, int, float or None, "
            f"got {type(value).__name__}. Register tensor histories with TensorQueue()."
        )


def _memory_from_state(name: str, current: object, state: object) -> object:
    if isinstance(current, TensorQueue) and (
        type(state) in (list, tuple) or isinstance(state, TensorQueue)
    ):
        return TensorQueue(state)
    _check_memory(name, state, current)
    return state


def _commit_states(memories: dict, states: tuple[object, ...]) -> None:
    if len(memories) == 1:
        (name,) = memories
        (value,) = states
        current = memories[name]
        if type(value) is torch.Tensor and type(current) is torch.Tensor:
            memories[name] = value
            return
        if type(value) is list and isinstance(current, TensorQueue):
            current[:] = value
            return
    # Validate the complete update before replacing any state.
    updates = []
    for (name, current), value in zip(memories.items(), states, strict=True):
        if value is current:
            continue
        if type(value) is not torch.Tensor or (
            current is not None and type(current) is not torch.Tensor
        ):
            value = _memory_from_state(name, current, value)
        updates.append((name, value))
    for name, value in updates:
        if type(value) is TensorQueue:
            memories[name][:] = value
        else:
            memories[name] = value


class MemoryModule(nn.Module, StepModule):
    # Initialize these observations in __init__ so replay can restore their identities.
    _trace_attributes: tuple[str, ...] = ()

    def __init__(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.__init__-cn>` | :ref:`English <MemoryModule.__init__-en>`

        ----

        .. _MemoryModule.__init__-cn:

        * **中文**

        用 :meth:`register_memory` 注册需要在时间步之间保留的状态，例如神经元的
        膜电位。一个 ``MemoryModule`` 可以包含其他 ``MemoryModule``。
        ``module.reset()`` 和 ``module.detach()`` 只处理 ``module`` 自己注册的状态。
        要同时处理子模块，请用 ``functional.reset_net(module)`` 和
        ``functional.detach_net(module)``。

        自定义复合模块时，普通前向负责更新模块中的状态。显式前向从参数中读取
        本模块和子模块的状态，返回更新后的状态。切换步进模式时，请保持状态的
        注册位置、名称和顺序不变。

        ``Delay``、``MaskedPSN`` 和 ``SlidingPSN`` 的 ``queue`` 按从旧到新的顺序
        保存输入张量，默认在 ``reset()`` 时清空。队列及其重置值中的张量随模块
        转换设备和数据类型。自定义模块可用 :class:`TensorQueue` 保存张量历史，
        或将独立状态分别注册。

        ----

        .. _MemoryModule.__init__-en:

        * **English**

        Use :meth:`register_memory` for values that persist across steps, such as
        a neuron's voltage. A ``MemoryModule`` can contain other memory modules.
        ``module.reset()`` and ``module.detach()`` act only on states registered
        by ``module`` itself. Use ``functional.reset_net(module)`` and
        ``functional.detach_net(module)`` to include its children.

        In a custom composite, the ordinary forward updates the module's stored
        states. The explicit forward takes the module's and its children's states
        as arguments and returns the updated states. Keep the same state names,
        order and owners across step modes.

        The ``queue`` of ``Delay``, ``MaskedPSN`` and ``SlidingPSN`` holds input
        tensors from oldest to newest. By default, ``reset()`` empties the queue.
        Queued tensors and their reset values follow module device and dtype
        conversions. Custom modules can use :class:`TensorQueue` for tensor
        histories and register independent states separately.
        """
        super().__init__()
        self._memories = {}
        self._memories_rv = {}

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
        传入的 ``states``。复合模块只物化本层状态，原样保留后代状态。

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
        mutate module memories or the supplied ``states``. Materialize local
        slots only and leave the descendant slots in place.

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

        用已物化的本地状态和后代的输入状态执行单步转移。按
        :func:`extract_memories` 的顺序传入和返回完整状态。
        复合模块按实际数据流显式调用子层。不得读写实时状态或修改传入的张量。

        :param inputs: 单步输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块及后代的扁平显式状态元组
        :type states: tuple[object, ...]
        :param kwargs: 传给具体算子的额外关键字参数。
        :type kwargs: object
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises NotImplementedError: 当子类未实现单步 functional forward 时抛出

        ----

        .. _MemoryModule.single_step_functional_forward-en:

        * **English**

        Run one step with materialized local slots and incoming descendant states.
        Use :func:`extract_memories` order for the complete input and output state.
        Composites call each child transition explicitly. Do not read or write
        live memories or modify supplied tensors.

        :param inputs: Tuple of single-step input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Flat tuple of explicit states for this module and its descendants
        :type states: tuple[object, ...]
        :param kwargs: Additional keyword arguments for the operator.
        :type kwargs: object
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

        默认实现沿每个输入的第 0 维逐步调用 :meth:`single_step_functional_forward`
        并堆叠输出。复合模块和含静态输入的模块自行定义多步转移。
        保持整棵子树的状态顺序，不读写实时状态，也不修改传入的 ``states``。

        :param inputs: 多步输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块及后代的扁平显式状态元组
        :type states: tuple[object, ...]
        :param kwargs: 传给具体算子的额外关键字参数。
        :type kwargs: object
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]

        ----

        .. _MemoryModule.multi_step_functional_forward-en:

        * **English**

        The default implementation slices each input on dimension 0, calls
        :meth:`single_step_functional_forward` for each step and stacks the outputs.
        Composites and modules with static inputs define their own sequence
        transition. Preserve subtree state order. Do not read or write live
        memories or mutate the supplied ``states``.

        :param inputs: Tuple of multi-step input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Flat tuple of explicit states for this module and its descendants
        :type states: tuple[object, ...]
        :param kwargs: Additional keyword arguments for the operator.
        :type kwargs: object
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
        多步显式前向。按 :func:`extract_memories` 的扁平顺序传入并返回整棵子树
        的状态，每个队列占一项。此调用不更新登记的状态。
        自定义单步或多步方法时，队列状态可以是 ``TensorQueue``、列表或元组。
        普通前向默认直接传入模块内部的 ``TensorQueue``。更新队列时请返回新序列，
        例如 ``[*history, x]``。不要原地修改输入队列或张量。


        该接口不调用本模块的前向钩子。需要重放普通前向时使用 :func:`to_functional_forward`。

        :param inputs: 输入张量元组
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 当前模块及后代的扁平显式状态元组
        :type states: tuple[object, ...]
        :param kwargs: 传给具体算子的额外关键字参数。
        :type kwargs: object
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 步进模式无效、输入状态少于本层登记数量，或转移改变了状态数量。
        :raises TypeError: 状态类型与登记的队列或非队列类型不符。

        ----

        .. _MemoryModule.functional_forward-en:

        * **English**

        Call :meth:`materialize_states`, then dispatch to single-step or
        multi-step functional forward according to the current ``step_mode``.
        Pass and return the full subtree in the flat order of
        :func:`extract_memories`, one slot per queue. Registered states stay unchanged.

        A custom step method may receive a ``TensorQueue``, list or tuple.
        By default, an ordinary forward passes the module's own ``TensorQueue``.
        Return a new sequence such as ``[*history, x]`` when updating the queue.
        Leave the supplied queue and tensors untouched.

        This method bypasses the module's own forward
        hooks. Use :func:`to_functional_forward` to replay ordinary module calls.

        :param inputs: Tuple of input tensors
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Flat tuple of explicit states for this module and its descendants
        :type states: tuple[object, ...]
        :param kwargs: Additional keyword arguments for the operator.
        :type kwargs: object
        :return: ``(outputs, updated_states)``
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: If the mode is invalid, there are too few states for the local
            slots, or the transition changes the state count.
        :raises TypeError: If a state is incompatible with its queue or non-queue slot.
        """
        count = len(states)
        if count < len(self._memories):
            raise ValueError(
                f"{self._get_name()} expected {len(self._memories)} states, but got {count}."
            )
        for name, state in zip(self._memories, states):
            reset = self._memories_rv[name]
            if isinstance(reset, TensorQueue) and type(state) in (list, tuple):
                _check_queue_items(state)
            else:
                _check_memory(name, state, reset)
        mode = self.step_mode
        states = self.materialize_states(inputs, states, mode)
        if mode == "s":
            outputs, updated = self.single_step_functional_forward(
                inputs, states, **kwargs
            )
        elif mode == "m":
            outputs, updated = self.multi_step_functional_forward(
                inputs, states, **kwargs
            )
        else:
            raise ValueError(mode)
        if len(updated) != count:
            raise ValueError(
                f"{self._get_name()} expected {count} states, but got {len(updated)}."
            )
        return outputs, updated

    def single_step_forward(self, x: torch.Tensor, *args, **kwargs):
        r"""
        **API Language** - :ref:`中文 <MemoryModule.single_step_forward-cn>` | :ref:`English <MemoryModule.single_step_forward-en>`

        ----

        .. _MemoryModule.single_step_forward-cn:

        * **中文**

        默认将本层状态传给 :meth:`single_step_functional_forward`，再写回末态。
        复合模块须重写本方法，负责调用子层或传递并写回整棵子树的状态。

        :param x: 输入张量，约定 ``shape = [N, *]``，其中 ``N`` 通常为 batch 维
        :type x: torch.Tensor

        :return: 单步前向传播的输出
        :rtype: object
        :raises ValueError: 更新状态数量与已注册 memory 数量不一致时抛出
        :raises TypeError: 更新的状态类型不受支持，或队列含非张量元素时。

        ----

        .. _MemoryModule.single_step_forward-en:

        * **English**

        By default, pass local states to :meth:`single_step_functional_forward`
        and commit the result. Composites must override this method to call their
        children or supply and commit the full subtree state.

        :param x: Input tensor, conventionally with ``shape = [N, *]`` where ``N`` is usually the batch dimension
        :type x: torch.Tensor

        :return: Output of the single-step forward pass
        :rtype: object
        :raises ValueError: If the number of updated states does not match the registered memories
        :raises TypeError: If an updated state is unsupported or a queue contains
            a non-tensor item.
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

        默认将本层状态传给 :meth:`multi_step_functional_forward`，再写回末态。
        复合模块须重写本方法，明确子层在序列中如何推进状态。

        :param x_seq: 输入序列张量，约定 ``shape = [T, N, *]``，其中第 0 维为时间维
        :type x_seq: torch.Tensor

        :return: 按时间堆叠的输出序列
        :rtype: torch.Tensor

        :raises ValueError: 更新状态数量与已注册 memory 数量不一致时抛出
        :raises TypeError: 更新的状态类型不受支持，或队列含非张量元素时。

        ----

        .. _MemoryModule.multi_step_forward-en:

        * **English**

        By default, pass local states to :meth:`multi_step_functional_forward`
        and commit the result. Composites must override this method to specify
        how children advance through the sequence.

        :param x_seq: Input sequence tensor, conventionally with ``shape = [T, N, *]`` and the time axis at dimension 0
        :type x_seq: torch.Tensor

        :return: Output sequence stacked along the time dimension
        :rtype: torch.Tensor

        :raises ValueError: If the number of updated states does not match the registered memories
        :raises TypeError: If an updated state is unsupported or a queue contains
            a non-tensor item.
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

    def register_memory(self, name: str, value: object) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.register_memory-cn>` | :ref:`English <MemoryModule.register_memory-en>`

        ----

        .. _MemoryModule.register_memory-cn:

        * **中文**

        将 ``value`` 注册为可通过属性访问的状态，并保存深拷贝作为重置值。
        :meth:`reset` 恢复该值。每个状态单独注册，张量历史使用
        :class:`TensorQueue`。若首次前向时才加入张量，请注册空的
        ``TensorQueue()``，用 ``if not self.history:`` 判断名为 ``history`` 的队列是否为空。
        注册后，赋值、重置值和状态加载均不能在队列与非队列之间切换。
        注册和后续赋值均不接受普通容器或自定义复合对象。

        .. warning::

            若状态变量是个 ``torch.Tensor`` ，则 **不应对其做原地修改操作** 。

        :param name: 状态变量的名字
        :type name: str
        :param value: 张量或 :class:`TensorQueue`。张量可用 ``None`` 延迟初始化，
            标量初值或计数器可用 Python ``int`` 和 ``float``。
        :type value: object
        :raises AssertionError: 当 ``name`` 已经是模块现有成员属性时抛出。
        :raises TypeError: 状态类型不受支持时。

        ----

        .. _MemoryModule.register_memory-en:

        * **English**

        Register ``value`` as an attribute and store a deep copy for :meth:`reset`.
        Register independent states separately and use :class:`TensorQueue` for
        tensor histories. To add tensors on the first forward pass, register
        an empty ``TensorQueue()``. For a queue named ``history``, test
        ``if not self.history:`` for emptiness. Assignment, reset values and
        state loading cannot switch a registered memory between queue and
        non-queue values. Registration and subsequent assignment reject
        ordinary containers and custom composite objects.

        .. warning::

            **Do not modify the state variable in-place** if it's a ``torch.Tensor`` .

        :param name: state variable's name
        :type name: str
        :param value: A tensor or :class:`TensorQueue`. Use ``None`` for lazy
            tensor initialization and Python ``int`` or ``float`` for scalar
            initial values or counters.
        :type value: object
        :raises AssertionError: If the module already has an attribute called ``name``.
        :raises TypeError: If the state type is unsupported.
        """
        assert not hasattr(self, name), f"{name} has been set as a member variable!"
        self.set_reset_value(name, value)
        self._memories[name] = value

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryModule.reset-cn>` | :ref:`English <MemoryModule.reset-en>`

        ----

        .. _MemoryModule.reset-cn:

        * **中文**

        将本模块注册的状态恢复为重置值。要同时重置子模块，请使用
        ``functional.reset_net(module)``。队列恢复为重置值的独立深拷贝，
        标量和 ``None`` 保持原类型。

        若当前状态与重置值均为同形状、同 dtype、同 device 的张量，则优先原地恢复；
        否则使用复制或重新赋值恢复。


        ----

        .. _MemoryModule.reset-en:

        * **English**

        Restore the reset values registered by this module. To reset its children
        as well, use ``functional.reset_net(module)``. Each queue receives an
        independent deep copy of its reset value.
        Scalars and ``None`` keep their original types.

        If both the current state and the reset value are tensors with the same
        shape, dtype, and device, the state is restored in-place whenever
        possible; otherwise it falls back to copy or reassignment.
        """
        for key, cur in self._memories.items():
            rv = self._memories_rv[key]
            if rv is None or type(rv) in (int, float):
                self._memories[key] = rv
            elif (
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
        :param value: 新的重置值。队列状态须传入 :class:`TensorQueue`。
            深拷贝的队列保留 ``requires_grad``，其中的张量是独立的叶张量。
        :type value: object
        :raises TypeError: 重置值类型不受支持，或在队列与非队列之间切换时。

        ----

        .. _MemoryModule.set_reset_value-en:

        * **English**

        Store a deep copy of ``value`` as the reset value of ``self.name``.

        :param name: Name of the state variable
        :type name: str
        :param value: New reset value. Queue states require a :class:`TensorQueue`.
            Deep copies of queues preserve ``requires_grad`` and contain
            independent leaf tensors.
        :type value: object
        :raises TypeError: If the type is unsupported or the reset value switches
            between queue and non-queue states.
        """
        # The initial value determines whether this memory is a queue.
        _check_memory(name, value, self._memories.get(name, value))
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
            _check_memory(name, value, _memories[name])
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

        例如，``container.memories()`` 只列出循环容器的反馈。
        ``base.memories(container)`` 还会列出内部神经元的膜电位。

        :return: 按注册顺序生成本模块自己的状态值。
        :rtype: Generator

        ----

        .. _MemoryModule.memories-en:

        * **English**

        For example, ``container.memories()`` yields only the recurrent feedback.
        ``base.memories(container)`` also yields the wrapped neuron's voltage.

        :return: A generator over this module's own states in registration order.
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

        要同时获取子模块的状态及其完整路径，请使用 ``base.named_memories(module)``。

        :return: 按注册顺序生成本模块自己的 ``(名称, 状态值)`` 对。
        :rtype: Generator

        ----

        .. _MemoryModule.named_memories-en:

        * **English**

        Use ``base.named_memories(module)`` to include child states and their paths.

        :return: A generator of this module's own ``(name, value)`` pairs in
            registration order.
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

        将本模块的张量和 :class:`TensorQueue` 中的张量与之前的计算图断开，
        保留数值与队列顺序。
        新张量与原张量共享存储，不原地修改调用方的张量或视图。标量和
        ``None`` 保持不变。

        :raises TypeError: 已存储的状态类型不受支持时。

        .. tip::

            截断整个网络的时间反向传播时，请用 ``functional.detach_net(net)``，
            以免遗漏子模块的状态。


        ----

        .. _MemoryModule.detach-en:

        * **English**

        Detach this module's tensors and :class:`TensorQueue` histories from
        the previous graph, preserving values and order. The new tensors share
        storage with the originals. Caller-owned tensors and views, scalars
        and ``None`` are left unchanged.

        :raises TypeError: If a stored memory has an unsupported type.

        .. admonition:: Tip
            :class: tip

            Use ``functional.detach_net(net)`` to truncate backpropagation through
            time for the entire network, including child states.
        """

        for key, value in self._memories.items():
            if isinstance(value, (torch.Tensor, TensorQueue)):
                self._memories[key] = value.detach()
            else:
                _check_memory(key, value)

    def _apply(self, fn):
        for memories in (self._memories, self._memories_rv):
            for key, value in memories.items():
                if isinstance(value, torch.Tensor):
                    memories[key] = fn(value)
                elif isinstance(value, TensorQueue):
                    memories[key] = value._apply(fn)
        return super()._apply(fn)

    def _replicate_for_data_parallel(self):
        replica = super()._replicate_for_data_parallel()
        replica._memories = self._memories.copy()
        replica._memories_rv = self._memories_rv.copy()
        for memories in (replica._memories, replica._memories_rv):
            for key, value in memories.items():
                if isinstance(value, TensorQueue):
                    memories[key] = TensorQueue(value)
        return replica


def _memory_owners(module: nn.Module, prefix: str = "") -> dict[MemoryModule, str]:
    paths = {}
    for path, child in module.named_modules(prefix=prefix, remove_duplicate=False):
        if not isinstance(child, MemoryModule):
            continue
        if child in paths and child._memories:
            raise ValueError(
                f"Modules {paths[child]!r} and {path!r} share a MemoryModule. "
                "Use separate instances and share parameters instead."
            )
        paths[child] = path

    return paths


def _check_stateless(fn: object, name: str) -> None:
    # Tensor-only callbacks receive no state tuple.
    if isinstance(fn, nn.Module) and any(
        isinstance(m, MemoryModule) and m._memories for m in fn.modules()
    ):
        raise TypeError(
            f"{name} must not own temporal state. Use a composite MemoryModule."
        )


def named_memories(module: nn.Module, prefix: str = "") -> Generator:
    r"""
    **API Language** - :ref:`中文 <named_memories-cn>` | :ref:`English <named_memories-en>`

    ----

    .. _named_memories-cn:

    * **中文**

    按注册顺序深度优先遍历模块。每个持有状态的实例只能有一个路径。
    每个模块的状态按登记顺序列出。

    :param module: 目标模块
    :type module: torch.nn.Module

    :param prefix: 名称前缀
    :type prefix: str

    :return: 状态变量名称和值的生成器
    :rtype: Generator

    :raises ValueError: 同一个有状态实例通过多个路径登记。
    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _named_memories-en:

    * **English**

    Visit modules depth first in registration order. Each state owner must have
    a single path. Yield its states in registration order.

    :param module: the target module
    :type module: torch.nn.Module

    :param prefix: name prefix
    :type prefix: str

    :return: a generator of memory variable names and values
    :rtype: Generator

    :raises ValueError: If one state owner has multiple registration paths.
    :raises RecursionError: Raised if traversing the module tree exceeds Python recursion limits
    """
    for owner, path in _memory_owners(module, prefix).items():
        for name, value in owner.named_memories():
            yield (f"{path}.{name}" if path else name), value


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

    :raises ValueError: 同一个有状态实例通过多个路径登记。
    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _memories-en:

    * **English**

    Recursively yield all memory variables in a module tree. Similar to ``parameters()`` .

    :param module: the target module
    :type module: nn.Module

    :return: a generator of memory variable values
    :rtype: Generator

    :raises ValueError: If one state owner has multiple registration paths.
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

    提取模块中所有的状态变量值并返回列表。每个 :class:`TensorQueue` 以
    普通列表返回。列表保留原张量引用，增删列表元素不会修改模块的队列。

    :param module: 目标模块
    :type module: torch.nn.Module

    :return: 状态变量值的列表
    :rtype: list

    :raises ValueError: 同一个有状态实例通过多个路径登记。
    :raises RecursionError: 若模块树存在异常递归结构，Python 递归遍历时会抛出异常

    ----

    .. _extract_memories-en:

    * **English**

    Return all memory values as a list. Each :class:`TensorQueue` becomes a
    plain list of the original tensor references. Adding or removing items
    in that list leaves the module's queue unchanged.

    :param module: the target module
    :type module: torch.nn.Module

    :return: a list of memory variable values
    :rtype: list

    :raises ValueError: If one state owner has multiple registration paths.
    :raises RecursionError: Raised if traversing the module tree exceeds Python recursion limits
    """
    return _snapshot_memories(_memory_owners(module))


def _snapshot_memories(owners: Iterable[MemoryModule]) -> list:
    return [
        list(value) if isinstance(value, TensorQueue) else value
        for owner in owners
        for value in owner._memories.values()
    ]


def load_memories(module: nn.Module, memory_list: list) -> None:
    r"""
    **API Language** - :ref:`中文 <load_memories-cn>` | :ref:`English <load_memories-en>`

    ----

    .. _load_memories-cn:

    * **中文**

    将状态变量列表加载到模块中。只有注册为队列的状态才接受 :class:`TensorQueue`
    或由张量组成的列表或元组。加载时用新队列替换模块原有的队列，
    保留传入的张量引用及其计算图。

    :param module: 目标模块
    :type module: torch.nn.Module

    :param memory_list: 状态变量值列表
    :type memory_list: list

    :raises ValueError: 状态数量与模块不一致或同一个有状态实例存在多个路径。
    :raises TypeError: 状态类型不受支持、与注册的队列类型不匹配或队列含非张量元素时。

    ----

    .. _load_memories-en:

    * **English**

    Load memory values from a list. Only memories registered as queues accept a
    :class:`TensorQueue`, list or tuple of tensors. Loading replaces the old
    queue with a new one that preserves the supplied tensor references and
    their autograd history.

    :param module: the target module
    :type module: torch.nn.Module

    :param memory_list: list of memory variable values
    :type memory_list: list

    :raises ValueError: If the state count differs or one owner has multiple paths.
    :raises TypeError: If a state type is unsupported, a queue and a non-queue
        are interchanged, or a queue contains a non-tensor item.
    """

    _load_memories(tuple(_memory_owners(module)), memory_list)


def _load_memories(
    owners: Sequence[MemoryModule], memory_list: Sequence[object]
) -> None:
    prepared = _prepare_memories(owners, memory_list)
    for owner, values in zip(owners, prepared):
        owner._memories.update(values)


def _prepare_memories(
    owners: Sequence[MemoryModule], states: Sequence[object]
) -> list[dict]:
    count = sum(len(owner._memories) for owner in owners)
    if count != len(states):
        raise ValueError(
            f"Memory length mismatch: expected {count} states, but got {len(states)}."
        )
    values = iter(states)
    return [
        {
            name: _memory_from_state(name, current, next(values))
            for name, current in owner._memories.items()
        }
        for owner in owners
    ]


def _clone_memories(values: list, preserve_grad: bool) -> list:
    copies = {}
    keep_grad = (
        preserve_grad
        and torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled()
    )

    def clone(value):
        if not isinstance(value, torch.Tensor):
            return value
        key = id(value)
        if key not in copies:
            detached = value.detach()
            if keep_grad and value.requires_grad:
                # Clone last so the probe can update a differentiable copy in place.
                detached.requires_grad_(True)
            copies[key] = detached.clone()
        return copies[key]

    return [
        [clone(item) for item in value] if isinstance(value, list) else clone(value)
        for value in values
    ]


def _temporary_memories(
    module: nn.Module,
    memory_list: Optional[Sequence[object]] = None,
    *,
    preserve_grad: bool = False,
) -> "_MemoryBinding":
    """Bind explicit states by reference, or probe on copies of the current states."""
    if memory_list is not None and preserve_grad:
        raise ValueError("preserve_grad applies only to copies of current memories.")

    if memory_list is None:
        # A probe copies each live owner once. Only external state packs
        # require a unique registration path (FX diagnoses repeated calls).
        owners = tuple(m for m in module.modules() if isinstance(m, MemoryModule))
        memory_list = _clone_memories(_snapshot_memories(owners), preserve_grad)
    else:
        owners = tuple(_memory_owners(module))
    return _MemoryBinding(owners, memory_list)


class _MemoryBinding:
    # A generator context manager breaks full-graph tracing on PyTorch 2.6.
    def __init__(self, owners: Sequence[MemoryModule], states: Sequence[object]):
        self.owners = owners
        self.values = _prepare_memories(owners, states)

    def __enter__(self):
        self.originals = [owner._memories.copy() for owner in self.owners]
        self.traces = [
            (owner, name, getattr(owner, name))
            for owner in self.owners
            for name in owner._trace_attributes
        ]
        for owner, values in zip(self.owners, self.values):
            owner._memories.update(values)

    def __exit__(self, *exc):
        # Reloading snapshots would reconstruct queues and break external references.
        for owner, memories in zip(self.owners, self.originals):
            owner._memories.update(memories)
        for owner, name, trace in self.traces:
            if getattr(owner, name) is not trace:
                setattr(owner, name, trace)


def to_functional_forward(
    module: nn.Module, fn: Optional[Callable] = None
) -> Callable[..., tuple[tuple[torch.Tensor, ...], tuple[object, ...]]]:
    r"""
    **API Language** - :ref:`中文 <to_functional_forward-cn>` | :ref:`English <to_functional_forward-en>`

    ----

    .. _to_functional_forward-cn:

    * **中文**

    用显式状态重放普通前向。返回的函数签名为
    ``(inputs, states, **kwargs) -> (outputs, updated_states)``。
    ``inputs`` 是原调用的位置参数元组，无参数时传 ``()``。
    ``states`` 的顺序与 :func:`extract_memories` 一致。
    单个输出也包装成元组。

    默认调用 ``module(*inputs, **kwargs)``，保留自定义前向和钩子。
    因此，在 ``nn.Sequential`` 中，上一层返回的元组会作为一个参数传给下一层。
    如果旧代码依赖自动拆包，请在自定义 ``forward`` 中显式调用 ``next_layer(*outputs)``。

    调用结束或抛出异常时，函数会恢复原状态对象（包括队列）和内置神经元记录的
    轨迹，例如 ``v_seq`` 和 ``state_seqs``。自定义缓存、随机数生成器、
    训练缓冲区和钩子的其他副作用不会自动恢复。

    .. warning::

        重放期间需独占该模块。状态张量按引用传递，原地操作会改写调用方的状态。
        改变模块结构或登记项后，需重新调用本函数。

    :param module: 要重放的模块。每个登记了状态的实例只能有一条路径。
    :type module: torch.nn.Module
    :param fn: 替代调用，例如绑定到当前实例的父类 ``forward`` 方法。
        默认为 ``None``，即直接调用 ``module``。
    :type fn: Optional[Callable]

    :return: 返回输出元组和更新后状态元组的函数。
    :rtype: Callable

    :raises ValueError: 有状态实例被重复注册，或调用时的状态数量与登记数量不一致。
    :raises TypeError: 显式状态与登记的队列或非队列类型不符。

    ----

    .. _to_functional_forward-en:

    * **English**

    Replay a module with explicit states. The returned function has signature
    ``(inputs, states, **kwargs) -> (outputs, updated_states)``. Pass the original
    positional arguments as a tuple, or ``()`` for a call without arguments.
    Supply states in :func:`extract_memories` order. A single output is wrapped
    in a tuple.

    By default, replay calls ``module(*inputs, **kwargs)``, including custom
    forward methods and hooks. In ``nn.Sequential``, the next layer therefore
    receives a tuple as one argument. If you relied on automatic unpacking,
    call ``next_layer(*outputs)`` in a custom ``forward``.

    On return or exception, replay restores the original state objects
    (including queues) and built-in traces such as ``v_seq`` and ``state_seqs``.
    Changes to custom caches, random generators and training buffers persist,
    as do other hook effects.

    .. warning::

        Use the module exclusively during replay. In-place operations on state
        tensors change the caller's values because replay binds them by reference.
        Convert again after changing the topology or registered states.

    :param module: Module to replay. Each state owner must have a single path.
    :type module: torch.nn.Module
    :param fn: Alternative callable, such as a parent class's ``forward`` bound
        to this instance. With ``None`` (default), replay calls ``module`` directly.
    :type fn: Optional[Callable]

    :return: A callable that returns the output tuple and updated state tuple.
    :rtype: Callable
    :raises ValueError: If a stateful instance has multiple paths or the state
        count differs from the registered count.
    :raises TypeError: If a state is incompatible with its queue or non-queue slot.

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

            def single_step_functional_forward(self, inputs, states, **kwargs):
                (counter,) = states
                return (self.linear(inputs[0]),), (counter + 1.0,)

        module = StatefulModule()
        f_forward = base.to_functional_forward(module)
        x = torch.randn(3, 10)
        initial_state = torch.tensor(0.0)
        outputs, new_states = f_forward((x,), (initial_state,))

        assert torch.equal(outputs[0], module.linear(x))
        assert torch.equal(new_states[0], initial_state + 1.0)
    """
    owners = tuple(_memory_owners(module))
    forward = module if fn is None else fn

    def functional_forward(
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        with _MemoryBinding(owners, states):
            outputs = forward(*inputs, **kwargs)
            updated = tuple(_snapshot_memories(owners))
        if isinstance(outputs, (tuple, list)):
            return tuple(outputs), updated
        return (outputs,), updated

    return functional_forward
