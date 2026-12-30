from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
from torch.autograd.graph import register_multi_grad_hook
from torch.nn.modules.module import register_module_forward_pre_hook
from torch.overrides import TorchFunctionMode, resolve_name
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.utils.module_tracker import ModuleTracker

from spikingjelly.logger import logger

from ..layer.online_learning import DPETProjLIF, OTTTProjLIF
from ._aten import _BIAS_ADD_OPS, _PROJECTION_OPS

_arrow = chr(0x2937)

__all__ = [
    "ActiveModuleTracker",
    "BaseCounter",
    "ModuleCounter",
    "EnergyModelInfo",
    "is_binary_tensor",
    "DispatchCounterMode",
    "FunctionCounterMode",
    "ModuleCounterMode",
]


@dataclass(frozen=True)
class EnergyModelInfo:
    r"""
    **API Language** - :ref:`中文 <EnergyModelInfo-cn>` |
    :ref:`English <EnergyModelInfo-en>`

    ----

    .. _EnergyModelInfo-cn:

    * **中文**

    描述能耗模型的来源、复刻程度和适用口径。

    :param model_id: 稳定模型标识
    :type model_id: str
    :param fidelity: 复刻类别，例如 ``paper`` 或 ``reference-code``
    :type fidelity: str
    :param source_urls: 论文或作者代码链接
    :type source_urls: tuple[str, ...]
    :param technology_nm: 工艺节点；未知时为 ``None``
    :type technology_nm: Optional[int]
    :param precision: 算术与存储精度说明
    :type precision: str
    :param scope: 模型覆盖的硬件和执行范围
    :type scope: str

    ----

    .. _EnergyModelInfo-en:

    * **English**

    Describes an energy model's source, fidelity, and applicability.

    :param model_id: Stable model identifier
    :type model_id: str
    :param fidelity: Fidelity category such as ``paper`` or ``reference-code``
    :type fidelity: str
    :param source_urls: Paper or author-code URLs
    :type source_urls: tuple[str, ...]
    :param technology_nm: Technology node, or ``None`` when unspecified
    :type technology_nm: Optional[int]
    :param precision: Arithmetic and storage precision
    :type precision: str
    :param scope: Covered hardware and execution scope
    :type scope: str
    """

    model_id: str
    fidelity: str
    source_urls: tuple[str, ...]
    technology_nm: Optional[int]
    precision: str
    scope: str


_OPTIMIZER_HINTS = (
    "add_.",
    "sub_.",
    "mul_.",
    "div_.",
    "addcmul",
    "addcdiv",
    "lerp_",
    "copy_",
)


def _exclude_dispatch():
    if not torch._C._len_torch_dispatch_stack():
        return nullcontext()
    return torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.Python)
    )


def _tensor_bits(x: Any) -> int:
    if not torch.is_tensor(x):
        return 0
    return int(x.numel() * x.element_size() * 8)


def _collect_tensors(tree: Any) -> list[torch.Tensor]:
    flat, _ = tree_flatten(tree)
    return [x for x in flat if torch.is_tensor(x)]


def call_model(model: nn.Module, inputs: Any) -> Any:
    r"""
    **API Language** - :ref:`中文 <call_model-cn>` | :ref:`English <call_model-en>`

    ----

    .. _call_model-cn:

    * **中文**

    根据 ``inputs`` 的容器类型，以位置参数、关键字参数或单参数调用模型。

    :param model: 要调用的模型。
    :type model: torch.nn.Module
    :param inputs: 单个输入，或要展开的 tuple、list、dict。
    :type inputs: Any
    :return: 模型输出。
    :rtype: Any

    ----

    .. _call_model-en:

    * **English**

    Call ``model`` with one argument, expanded positional arguments, or expanded
    keyword arguments according to the container type of ``inputs``.

    :param model: Model to call.
    :type model: torch.nn.Module
    :param inputs: One input, or a tuple, list, or dict to expand.
    :type inputs: Any
    :return: Model output.
    :rtype: Any
    """
    if isinstance(inputs, (tuple, list)):
        return model(*inputs)
    if isinstance(inputs, dict):
        return model(**inputs)
    return model(inputs)


def _infer_stage(func, args, kwargs, out) -> str:
    op_name = resolve_name(func)
    if "backward" in op_name:
        return "backward"
    if torch.is_grad_enabled():
        return "forward"

    tensors = _collect_tensors((args, kwargs, out))
    if any(t.requires_grad for t in tensors) and any(
        hint in op_name for hint in _OPTIMIZER_HINTS
    ):
        return "optimizer"
    return "forward"


def is_binary_tensor(x: torch.Tensor) -> bool:
    r"""
    **API Language** - :ref:`中文 <is_binary_tensor-cn>` | :ref:`English <is_binary_tensor-en>`

    ----

    .. _is_binary_tensor-cn:

    * **中文**

    判断输入张量 ``x`` 是否为二元张量（即所有元素都在 {0, 1} 中或 ``dtype`` 为 ``bool``）。

    :param x: 输入张量
    :type x: torch.Tensor

    :return: 如果 ``x`` 是二元张量或 bool 张量则返回 ``True``
    :rtype: bool

    ----

    .. _is_binary_tensor-en:

    * **English**

    Check if the input tensor ``x`` is a binary tensor (all elements are in {0, 1} or its ``dtype`` is ``bool``).

    :param x: input tensor
    :type x: torch.Tensor

    :return: ``True`` if ``x`` is a binary tensor or a bool tensor
    :rtype: bool
    """
    if x.dtype == torch.bool:
        return True
    value = bool((x.eq(0) | x.eq(1)).all().item())
    return value


class ActiveModuleTracker(ModuleTracker):
    def __init__(self):
        r"""
        **API Language** - :ref:`中文 <ActiveModuleTracker.__init__-cn>` | :ref:`English <ActiveModuleTracker.__init__-en>`

        ----

        .. _ActiveModuleTracker.__init__-cn:

        * **中文**

        模块追踪器，用于在 PyTorch 的前向和反向传播过程中追踪模块的调用层次结构。
        它通过在模块的前向和反向钩子上进行回调来记录当前活跃的模块 :attr:`active_modules` 。

        :attr:`active_modules` 和 :attr:`parents` 的区别在于：前者是 ``nn.Module`` 的集合，
        后者是 ``str`` （模块名）的集合。

        ----

        .. _ActiveModuleTracker.__init__-en:

        * **English**

        Module tracker that tracks the module call hierarchy during PyTorch forward and backward passes.
        It records the currently executing module instances to :attr:`active_modules`
        through callbacks on module forward and backward hooks.

        Attributes :attr:`active_modules` and :attr:`parents` are different: the former
        is a set of ``nn.Module`` instances, while the latter is a set of ``str`` (module names).
        """
        super().__init__()
        self._depths: dict[int, Counter[nn.Module]] = {-1: Counter()}
        self._task = -1
        self._post_hooks = {}

    @property
    def active_modules(self) -> set[nn.Module]:
        depth, _ = self._current_scopes()
        return set(depth)

    def __enter__(self):
        self._fw_pre_handle = register_module_forward_pre_hook(self._fw_pre_hook)
        return self

    def __exit__(self, *args):
        self._fw_pre_handle.remove()
        for handle in self._post_hooks.values():
            handle.remove()
        self._post_hooks.clear()
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._depths = {-1: Counter()}
        self._select_task(-1)

    def _select_task(self, task):
        self._task = task
        self.parents = {"Global", *(self._get_mod_name(m) for m in self._depths[task])}

    def _current_scopes(self):
        task = torch._C._current_graph_task_id()
        if task == -1 and len(self._depths) > 1:
            # An aborted backward skips its completion callback.
            self._depths = {-1: self._depths[-1]}
        elif task not in self._depths:
            # Each nested backward starts in the enclosing forward scope.
            self._depths[task] = self._depths[-1].copy()

            def finish():
                self._depths.pop(task, None)
                self._select_task(-1)

            torch.autograd.Variable._execution_engine.queue_callback(finish)
        if task != self._task:
            self._select_task(task)
        return self._depths[task], self.parents

    def _enter_scope(self, mod, name):
        depth, parents = self._current_scopes()
        depth[mod] += 1
        parents.add(name)

    def _leave_scope(self, mod, name):
        depth, parents = self._current_scopes()
        if depth[mod] > 1:
            depth[mod] -= 1
        else:
            depth.pop(mod, None)
            parents.discard(name)

    def _fw_pre_hook(self, mod, input) -> None:
        # A global post-hook runs before user forward hooks. Close the scope last.
        if mod not in self._post_hooks:
            self._post_hooks[mod] = mod.register_forward_hook(
                self._fw_post_hook, with_kwargs=True, always_call=True
            )
        name = self._get_mod_name(mod)
        self._enter_scope(mod, name)

    def _fw_post_hook(self, mod, args, kwargs, output) -> None:
        name = self._get_mod_name(mod)
        self._leave_scope(mod, name)
        if not torch.is_grad_enabled() or output is None:
            return
        outputs = [t for t in _collect_tensors(output) if t.requires_grad]
        if not outputs:
            return
        inputs = [t for t in _collect_tensors((args, kwargs)) if t.requires_grad]
        nonleaves = [t for t in inputs if not t.is_leaf]
        input_count = len(inputs)
        remaining = 0

        def enter(grad):
            nonlocal remaining
            remaining = input_count
            self._enter_scope(mod, name)

        def leave(grad):
            nonlocal remaining
            remaining -= 1
            if remaining == 0:
                self._leave_scope(mod, name)

        if len(outputs) == 1:
            self._hooks.append(outputs[0].register_hook(enter))
        else:
            self._hooks.append(register_multi_grad_hook(outputs, enter, mode="any"))
        # Only non-leaves have upstream work. The "all" hook can identify which
        # of those gradients were requested, but rejects leaves in autograd.grad.
        if nonleaves and input_count > 1:
            self._hooks.append(
                register_multi_grad_hook(
                    nonleaves, lambda grads: self._leave_scope(mod, name)
                )
            )
        else:
            for tensor in inputs:
                self._hooks.append(tensor.register_hook(leave))


class BaseCounter:
    def __init__(self):
        r"""
        **API Language** - :ref:`中文 <BaseCounter.__init__-cn>` | :ref:`English <BaseCounter.__init__-en>`

        ----

        .. _BaseCounter.__init__-cn:

        * **中文**

        操作计数器的基类。所有具体的计数器实现都继承自此类。

        该基类提供了计数器的核心属性：

        - :attr:`records`: 存储计数记录，结构为 ``dict[scope][operation] = count``
        - :attr:`rules`: 定义如何计算各个操作的计数的函数
        - :attr:`ignore_modules`: 需要忽略的模块类型列表，这些模块中的操作不会被计数

        子类需要实现具体的规则 ``rules`` 来定义如何计算特定操作的计数。

        ----

        .. _BaseCounter.__init__-en:

        * **English**

        Base class for operation counters.
        All concrete counter implementations inherit from this class.

        This base class provides core attributes for counters:

        - :attr:`records`: stores count records, structured as ``dict[scope][operation] = count``
        - :attr:`rules`: functions that define how to calculate counts for each operation
        - :attr:`ignore_modules`: module types to ignore. Operations within these modules will not be counted

        Subclasses need to implement specific rule functions in :attr:`rules` to define
        how to calculate counts for particular operations.
        """
        self.records: dict[str, dict[Any, int]] = defaultdict(lambda: defaultdict(int))
        self.rules: dict[Any, Callable] = {}
        self.ignore_modules: list[type[nn.Module]] = []

    def has_rule(self, func: Any) -> bool:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.has_rule-cn>` | :ref:`English <BaseCounter.has_rule-en>`

        ----

        .. _BaseCounter.has_rule-cn:

        * **中文**

        :param func: 待判断的函数。其类型应与 :attr:`rules` 的键类型一致
        :type func: Any

        :return: ``func`` 是否有对应的计数规则
        :rtype: bool

        ----

        .. _BaseCounter.has_rule-en:

        * **English**

        :param func: the function or operation to be checked. Its type should be the
            same as the keys in :attr:`rules`
        :type func: Any

        :return: whether ``func`` has a corresponding counting rule
        :rtype: bool
        """
        return func in self.rules

    def count(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: Optional[set[nn.Module]] = None,
        parent_names: Optional[set[str]] = None,
    ) -> int:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.count-cn>` | :ref:`English <BaseCounter.count-en>`

        ----

        .. _BaseCounter.count-cn:

        * **中文**

        根据 :attr:`rules` ，计算一次函数或操作调用所产生的计数值。

        :param func: 待计算的函数或操作。其类型应与 :attr:`rules` 的键类型一致
        :type func: Any

        :param args: `func` 的位置参数
        :type args: tuple

        :param kwargs: `func` 的关键字参数
        :type kwargs: dict

        :param out: `func` 输出
        :type out: Any

        :param active_modules: 当前处于活跃状态的模块集合。大多数计数器可忽略该参数，
            但需要结合模块上下文做语义统计的计数器可以使用它
        :type active_modules: Optional[set[nn.Module]]

        :param parent_names: 当前活跃模块名称集合。大多数计数器可忽略该参数
        :type parent_names: Optional[set[str]]

        :return: 计算得到的计数值
        :rtype: int

        ----

        .. _BaseCounter.count-en:

        * **English**

        Calculate the count for a function or operation call according to :attr:`rules`.

        :param func: the function or operation to be calculated. Its type should be the
            same as the keys in :attr:`rules`
        :type func: Any

        :param args: positional arguments of `func`
        :type args: tuple

        :param kwargs: keyword arguments of `func`
        :type kwargs: dict

        :param out: output of `func`
        :type out: Any

        :param active_modules: currently active module instances. Most counters can
            ignore it, while context-aware counters may use it for semantic counting
        :type active_modules: Optional[set[nn.Module]]

        :param parent_names: names of the currently active parent modules. Most
            counters can ignore it
        :type parent_names: Optional[set[str]]

        :return: the calculated count
        :rtype: int
        """
        return int(self.rules[func](args, kwargs, out))

    def record(self, scope: str, func: Any, value: int) -> None:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.record-cn>` | :ref:`English <BaseCounter.record-en>`

        ----

        .. _BaseCounter.record-cn:

        * **中文**

        向 :attr:`records` 中添加记录。

        :param scope: 模块作用域字符串，如 ``"SimpleNet.lif1"``
        :type scope: str

        :param func: 待记录的函数或操作。其类型应与 :attr:`rules` 的键类型一致
        :type func: Any

        :param value: 计数值
        :type value: int

        ----

        .. _BaseCounter.record-en:

        * **English**

        Record the calculated count to :attr:`records`.

        :param scope: the module scope, e.g., ``"SimpleNet.lif1"``
        :type scope: str

        :param func: the function or operation to be recorded. Its type should be the
            same as the keys in :attr:`rules`
        :type func: Any

        :param value: the calculated count
        :type value: int
        """
        self.records[scope][func] += value

    def get_counts(self) -> dict[str, dict[Any, int]]:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.get_counts-cn>` | :ref:`English <BaseCounter.get_counts-en>`

        ----

        .. _BaseCounter.get_counts-cn:

        * **中文**

        :return: 所有计数记录 :attr:`records`
        :rtype: dict[str, dict[Any, int]]

        ----

        .. _BaseCounter.get_counts-en:

        * **English**

        :return: all count records in :attr:`records`
        :rtype: dict[str, dict[Any, int]]
        """
        return {k: dict(v) for k, v in self.records.items()}

    def get_total(self) -> int:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.get_total-cn>` | :ref:`English <BaseCounter.get_total-en>`

        ----

        .. _BaseCounter.get_total-cn:

        * **中文**

        :return: 顶层作用域 ``"Global"`` 下所有计数的总和。
        :rtype: int

        ----

        .. _BaseCounter.get_total-en:

        * **English**

        :return: the total count of all records in the ``"Global"`` scope.
        :rtype: int
        """
        return sum(self.records["Global"].values())

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.reset-cn>` | :ref:`English <BaseCounter.reset-en>`

        ----

        .. _BaseCounter.reset-cn:

        * **中文**

        重置计数器，清空所有已记录的计数。

        此方法会将 :attr:`records` 重新初始化为空的嵌套字典，移除之前累积的全部计数结果。
        适用于开始新的计数会话之前显式清零计数器状态。


        ----

        .. _BaseCounter.reset-en:

        * **English**

        Reset the counter and clear all recorded counts.

        This method reinitializes :attr:`records` to an empty nested dictionary,
        removing all previously accumulated count results. Call it before starting
        a new counting session when a counter instance is reused.
        """
        self.records = defaultdict(lambda: defaultdict(int))


class ModuleCounter(BaseCounter):
    def __init__(self) -> None:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.__init__-cn>` | :ref:`English <ModuleCounter.__init__-en>`

        ----

        .. _ModuleCounter.__init__-cn:

        * **中文**

        基于实际 ``nn.Module`` 调用的计数器基类。规则键为
        ``("forward" | "backward", module_type)``，规则函数接收
        ``(module, args, kwargs, out)`` 并返回整数计数。

        ----

        .. _ModuleCounter.__init__-en:

        * **English**

        Base counter for executed ``nn.Module`` calls. Rule keys are
        ``("forward" | "backward", module_type)``. Each rule receives
        ``(module, args, kwargs, out)`` and returns an integer count.
        """
        super().__init__()

    def _rule_key(self, event: tuple[str, nn.Module]) -> tuple[str, type[nn.Module]]:
        phase, module = event
        for module_type in type(module).__mro__:
            key = (phase, module_type)
            if key in self.rules:
                return key
        raise KeyError(event)

    def has_rule(self, event: Any) -> bool:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.has_rule-cn>` |
        :ref:`English <ModuleCounter.has_rule-en>`

        ----

        .. _ModuleCounter.has_rule-cn:

        * **中文**

        判断 module event 是否匹配当前类型或其基类规则。

        :param event: ``(phase, module)`` event
        :type event: Any
        :return: 是否存在匹配规则
        :rtype: bool

        ----

        .. _ModuleCounter.has_rule-en:

        * **English**

        Check whether a module event matches a rule for its type or a base type.

        :param event: ``(phase, module)`` event
        :type event: Any
        :return: Whether a matching rule exists
        :rtype: bool
        """
        if not (
            isinstance(event, tuple)
            and len(event) == 2
            and event[0] in {"forward", "backward"}
            and isinstance(event[1], nn.Module)
        ):
            return False
        try:
            self._rule_key(event)
        except KeyError:
            return False
        return True

    def count(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: Optional[set[nn.Module]] = None,
        parent_names: Optional[set[str]] = None,
    ) -> int:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.count-cn>` |
        :ref:`English <ModuleCounter.count-en>`

        ----

        .. _ModuleCounter.count-cn:

        * **中文**

        调用与 module event 匹配的最具体规则。

        :param func: ``(phase, module)`` event
        :type func: Any
        :param args: module hook 的位置参数
        :type args: tuple
        :param kwargs: module hook 的关键字参数
        :type kwargs: dict
        :param out: forward 输出或 backward gradient 输出
        :type out: Any
        :param active_modules: 当前 module 作用域；基础实现不使用
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: 当前作用域名称；基础实现不使用
        :type parent_names: Optional[set[str]]
        :return: 本次 event 的整数计数
        :rtype: int

        ----

        .. _ModuleCounter.count-en:

        * **English**

        Invoke the most specific rule matching a module event.

        :param func: ``(phase, module)`` event
        :type func: Any
        :param args: Positional module-hook arguments
        :type args: tuple
        :param kwargs: Keyword module-hook arguments
        :type kwargs: dict
        :param out: Forward output or backward gradient output
        :type out: Any
        :param active_modules: Active module scope; unused by the base implementation
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: Active scope names; unused by the base implementation
        :type parent_names: Optional[set[str]]
        :return: Integer count for this event
        :rtype: int
        """
        phase, module = func
        rule = self.rules[self._rule_key((phase, module))]
        return int(rule(module, args, kwargs, out))

    def record(self, scope: str, func: Any, value: int) -> None:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.record-cn>` |
        :ref:`English <ModuleCounter.record-en>`

        ----

        .. _ModuleCounter.record-cn:

        * **中文**

        按匹配后的 ``(phase, module_type)`` 规则键记录计数。

        :param scope: module 作用域名称
        :type scope: str
        :param func: ``(phase, module)`` event
        :type func: Any
        :param value: 本次 event 的计数
        :type value: int

        ----

        .. _ModuleCounter.record-en:

        * **English**

        Record a count under the resolved ``(phase, module_type)`` rule key.

        :param scope: Module scope name
        :type scope: str
        :param func: ``(phase, module)`` event
        :type func: Any
        :param value: Count for this event
        :type value: int
        """
        self.records[scope][self._rule_key(func)] += value


class _CounterMode:
    def __init__(self, counters: list[BaseCounter], strict: bool = False):
        super().__init__()
        self.counters = counters
        self.strict = strict
        self._unsupported: dict[BaseCounter, dict[str, int]] = {}

    def __enter__(self):
        self._unsupported = {counter: {} for counter in self.counters}
        self.module_tracker.__enter__()
        try:
            super().__enter__()
        except BaseException:
            self.module_tracker.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self.module_tracker.__exit__(*args)

    def get_unsupported(self, counter: BaseCounter) -> dict[str, int]:
        r"""
        **API Language** - :ref:`中文 <CounterMode.get_unsupported-cn>` |
        :ref:`English <CounterMode.get_unsupported-en>`

        ----

        .. _CounterMode.get_unsupported-cn:

        * **中文**

        返回指定计数器在最近一次 context 中跳过的目标及调用次数。

        :param counter: 已传入本 context 的计数器
        :type counter: BaseCounter
        :return: 以算子、函数或 module event 名称为键的调用次数
        :rtype: dict[str, int]
        :raises ValueError: 当 ``counter`` 不属于本 context 时抛出

        ----

        .. _CounterMode.get_unsupported-en:

        * **English**

        Return subjects skipped by ``counter`` in the latest context and their
        call counts.

        :param counter: A counter passed to this mode
        :type counter: BaseCounter
        :return: Call counts keyed by operator, function, or module-event name
        :rtype: dict[str, int]
        :raises ValueError: Raised when ``counter`` does not belong to this mode
        """
        if counter not in self._unsupported:
            raise ValueError("counter does not belong to this counter mode")
        return dict(self._unsupported[counter])

    @staticmethod
    def _subject_name(subject: Any) -> str:
        if (
            isinstance(subject, tuple)
            and len(subject) == 2
            and isinstance(subject[1], nn.Module)
        ):
            phase, module = subject
            module_type = type(module)
            return f"{phase}:{module_type.__module__}.{module_type.__qualname__}"
        return resolve_name(subject)

    @staticmethod
    def _is_ignored(
        counter: BaseCounter,
        active_modules: set[nn.Module],
        func: Any = None,
        args: tuple = (),
    ) -> bool:
        if not counter.ignore_modules:
            return False
        ignored = tuple(counter.ignore_modules)
        for module in active_modules:
            if isinstance(module, ignored):
                return True
            # Training pairs run their projection outside its module scope.
            if (
                isinstance(module, (OTTTProjLIF, DPETProjLIF))
                and module.training
                and isinstance(module.projection, ignored)
            ):
                if func in _PROJECTION_OPS:
                    return True
                if func in _BIAS_ADD_OPS and any(
                    t is module.projection.bias for t in args[:2]
                ):
                    return True
        return False

    def _should_skip(
        self,
        counter: BaseCounter,
        func: Any,
        args: tuple,
        active_modules: set[nn.Module],
    ) -> bool:
        if counter.ignore_modules and self._is_ignored(
            counter, active_modules, func, args
        ):
            logger.debug("{} ignored by {}", _arrow, counter.__class__.__name__)
            return True
        if counter.has_rule(func):
            return False
        subject_name = self._subject_name(func)
        unsupported = self._unsupported[counter]
        unsupported[subject_name] = unsupported.get(subject_name, 0) + 1
        if self.strict:
            raise NotImplementedError(
                f"{type(self).__name__}: {subject_name} not defined by "
                f"{counter.__class__.__name__}. "
                "To disable this error, set strict=False."
            )
        logger.debug("{} not defined by {}", _arrow, counter.__class__.__name__)
        return True

    def _record_counts(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: Optional[set[nn.Module]] = None,
        parent_names: Optional[set[str]] = None,
        counters: Optional[list[BaseCounter]] = None,
    ) -> None:
        active_modules = (
            self.module_tracker.active_modules
            if active_modules is None
            else active_modules
        )
        parent_names = (
            set(self.module_tracker.parents) if parent_names is None else parent_names
        )
        for counter in self.counters if counters is None else counters:
            if self._should_skip(counter, func, args, active_modules):
                continue
            value = counter.count(
                func,
                args,
                kwargs,
                out,
                active_modules=active_modules,
                parent_names=parent_names,
            )
            logger.debug("{} + {} [{}]", _arrow, value, counter.__class__.__name__)
            for parent in parent_names:
                counter.record(parent, func, value)
            if hasattr(counter, "finalize_record"):
                counter.finalize_record()


class ModuleCounterMode(_CounterMode):
    def __init__(
        self,
        counters: list[ModuleCounter],
        *,
        model: nn.Module,
        strict: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <ModuleCounterMode.__init__-cn>` | :ref:`English <ModuleCounterMode.__init__-en>`

        ----

        .. _ModuleCounterMode.__init__-cn:

        * **中文**

        将计数器绑定到模型。自定义模块规则由前向或完整反向钩子触发。
        神经形态逻辑访存按模型前向执行的 ATen 算子计数。

        :param counters: module 计数器列表
        :type counters: list[ModuleCounter]
        :param model: 被统计模型
        :type model: torch.nn.Module
        :param strict: 已匹配的模块事件缺少规则，或逻辑访存无法识别投影时是否报错
        :type strict: bool

        ----

        .. _ModuleCounterMode.__init__-en:

        * **English**

        Bind counters to a model. Forward and full backward hooks invoke custom
        module rules. Logical neuromorphic memory uses the ATen operations
        executed during the model's forward pass.

        :param counters: Module counters
        :type counters: list[ModuleCounter]
        :param model: Model to profile
        :type model: torch.nn.Module
        :param strict: Whether to raise for a missing rule on a matched module event or an unresolved projection in logical memory
        :type strict: bool
        """
        super().__init__(counters, strict)
        self.model = model
        self._handles: list[Any] = []
        self._contexts = ExitStack()
        self._hook_counters = [
            c for c in counters if not hasattr(c, "_dispatch_context")
        ]
        self._scopes: dict[nn.Module, tuple[set[nn.Module], set[str]]] = {}
        self._active = False

    def _build_scopes(self) -> None:
        named_modules = dict(self.model.named_modules())
        root_name = type(self.model).__name__
        for name, module in named_modules.items():
            active_modules = {self.model}
            parent_names = {"Global", root_name}
            if name:
                parts = name.split(".")
                for end in range(1, len(parts) + 1):
                    parent_name = ".".join(parts[:end])
                    parent_names.add(f"{root_name}.{parent_name}")
                    active_modules.add(named_modules[parent_name])
            self._scopes[module] = active_modules, parent_names

    def _record_module(self, phase, module, args, kwargs, out):
        active_modules, parent_names = self._scopes[module]
        with _exclude_dispatch():
            self._record_counts(
                (phase, module),
                args,
                kwargs,
                out,
                active_modules=active_modules,
                parent_names=parent_names,
                counters=self._hook_counters,
            )

    def _forward_hook(self, module, args, kwargs, out) -> None:
        self._record_module("forward", module, args, kwargs, out)

    def _backward_hook(self, module, grad_input, grad_output) -> None:
        self._record_module("backward", module, grad_input, {}, grad_output)

    def __enter__(self) -> "ModuleCounterMode":
        if self._active:
            raise RuntimeError("ModuleCounterMode is already active.")
        self._active = True
        self._unsupported = {counter: {} for counter in self.counters}
        try:
            for counter in self.counters:
                if counter not in self._hook_counters:
                    self._contexts.enter_context(
                        counter._dispatch_context(
                            self.model, self.strict, self._unsupported[counter]
                        )
                    )
            if not self._hook_counters:
                return self
            self._build_scopes()
            for module in self.model.modules():
                if any(
                    counter.has_rule(("forward", module))
                    for counter in self._hook_counters
                ):
                    self._handles.append(
                        module.register_forward_hook(
                            self._forward_hook,
                            with_kwargs=True,
                        )
                    )
                if any(
                    counter.has_rule(("backward", module))
                    for counter in self._hook_counters
                ):
                    self._handles.append(
                        module.register_full_backward_hook(self._backward_hook)
                    )
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            for handle in self._handles:
                handle.remove()
        finally:
            self._handles.clear()
            self._active = False
            self._contexts.__exit__(exc_type, exc, tb)


class DispatchCounterMode(_CounterMode, TorchDispatchMode):
    def __init__(self, counters: list[BaseCounter], strict: bool = False):
        r"""
        **API Language** - :ref:`中文 <DispatchCounterMode.__init__-cn>` | :ref:`English <DispatchCounterMode.__init__-en>`

        ----

        .. _DispatchCounterMode.__init__-cn:

        * **中文**

        基于 PyTorch 的 Dispatch 机制的 **上下文管理器** ，用于计算aten操作对应计数。

        该类通过重写 ``__torch_dispatch__`` 方法来捕捉所有 PyTorch aten 操作的调用，并使用注册的计数器
        来统计这些操作的某些计数。

        **机制：**

        1. 通过 :class:`ActiveModuleTracker` 追踪当前执行所在的模块层级
        2. 对于每个被拦截的操作，检查是否有对应的计数规则
        3. 如果存在规则且不在被忽略的模块中，则调用规则函数计算计数值
        4. 将计数值记录到每一个父模块作用域中。

        :param counters: 计数器列表
        :type counters: list[BaseCounter]

        :param strict: 如果为 ``True`` ，当遇到未定义规则的操作时会报错；否则，未定义的操作将被跳过。
            默认为 ``False``
        :type strict: bool

        :return: 上下文管理器对象
        :rtype: DispatchCounterMode

        ----

        .. _DispatchCounterMode.__init__-en:

        * **English**

        **Context manager** based on PyTorch's Dispatch mechanism for counting aten operations.
        It intercepts all PyTorch aten operations through overriding `__torch_dispatch__`
        and uses registered counters to track these operations.

        **Working Mechanism:**

        1. Tracks the current module hierarchy using :class:`ActiveModuleTracker`
        2. For each intercepted operation, checks if there's a corresponding counting rule
        3. If a rule exists and the operation is not in an ignored module, calls the rule function to calculate the count
        4. Records the count to the parent module scope

        :param counters: list of counters
        :type counters: list[BaseCounter]

        :param strict: if ``True``, raises ``NotImplementedError`` when encountering
            operations without defined rules; if ``False``, skip the operations without
            defined rules. Default to ``False``.
        :type strict: bool

        :return: Context manager object
        :rtype: DispatchCounterMode

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                FlopCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn


            class SimpleNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear = nn.Linear(100, 50)

                def forward(self, x):
                    return self.linear(x)


            model = SimpleNet()
            x = torch.randn(32, 100)

            # Initialize counter
            flop_counter = FlopCounter()
            with DispatchCounterMode([flop_counter]):
                output = model(x)

            # Get and print results
            print("FLOP counts:", flop_counter.get_total())
        """
        super().__init__(counters, strict)
        self.module_tracker = ActiveModuleTracker()

    def __torch_dispatch__(self, func, types, args, kwargs):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        # Probes belong to the observer and must not reach an enclosing dispatch mode.
        with _exclude_dispatch():
            self._record_counts(func, args, kwargs, out)
        return out


class FunctionCounterMode(_CounterMode, TorchFunctionMode):
    def __init__(self, counters: list[BaseCounter], strict: bool = False):
        r"""
        **API Language** - :ref:`中文 <FunctionCounterMode.__init__-cn>` | :ref:`English <FunctionCounterMode.__init__-en>`

        ----

        .. _FunctionCounterMode.__init__-cn:

        * **中文**

        基于 PyTorch ``__torch_function__`` 机制的计数上下文。计数器必须为
        当前被拦截的 PyTorch 函数注册对应规则。

        :param counters: 计数器列表
        :type counters: list[BaseCounter]
        :param strict: 遇到未注册规则时是否抛出异常
        :type strict: bool

        ----

        .. _FunctionCounterMode.__init__-en:

        * **English**

        Counting context based on PyTorch's ``__torch_function__`` mechanism.
        Counters must register rules for the intercepted PyTorch functions.

        :param counters: Counter list
        :type counters: list[BaseCounter]
        :param strict: Whether to raise for an unregistered rule
        :type strict: bool
        """
        super().__init__(counters, strict)
        self.module_tracker = ActiveModuleTracker()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        out = func(*args, **kwargs)
        with _exclude_dispatch():
            self._record_counts(func, args, kwargs, out)
        return out
