from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from copy import copy
from dataclasses import dataclass
from threading import get_ident
from typing import Any, Callable, ClassVar, Generic, Optional, TypeVar, cast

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
from ..neuron.base_node import BaseNode, SimpleBaseNode
from ._aten import (
    _BIAS_ADD_OPS,
    _CONVOLUTION_OPS,
    _MATRIX_OPS,
    _PROJECTION_OPS,
    _LinearContext,
)

_arrow = chr(0x2937)
_NEURON_BASES = (BaseNode, SimpleBaseNode)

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
    :param source_urls: 论文或作者代码链接。对于项目自定义模型，链接标明单价或系数的出处。
    :type source_urls: tuple[str, ...]
    :param technology_nm: 估计所用的工艺节点，单位为 nm。未知时为 ``None``。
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
    :param source_urls: Papers or author code. For SpikingJelly-defined models,
        the links identify the sources of unit costs or coefficients.
    :type source_urls: tuple[str, ...]
    :param technology_nm: Process node assumed by the estimate in nm, or
        ``None`` when unspecified.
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


def _exclude_dispatch():
    if not torch._C._len_torch_dispatch_stack():
        return nullcontext()
    return torch._C._ExcludeDispatchKeyGuard(
        torch._C.DispatchKeySet(torch._C.DispatchKey.Python)
    )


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
    return bool((x.eq(0) | x.eq(1)).all().item())


class ActiveModuleTracker(ModuleTracker):
    def __init__(self):
        r"""
        **API Language** - :ref:`中文 <ActiveModuleTracker.__init__-cn>` | :ref:`English <ActiveModuleTracker.__init__-en>`

        ----

        .. _ActiveModuleTracker.__init__-cn:

        * **中文**

        追踪进入上下文的线程调用的模块。前向和反向传播期间，
        :attr:`active_modules` 返回活跃模块，:attr:`parents` 返回它们的名称和 ``"Global"``。

        ----

        .. _ActiveModuleTracker.__init__-en:

        * **English**

        Track modules called on the thread that entered the context. During
        forward and backward passes, :attr:`active_modules` returns the active
        modules and :attr:`parents` returns their names and ``"Global"``.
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
        self._thread_id = get_ident()
        self._fw_pre_handle = register_module_forward_pre_hook(self._fw_pre_hook)
        return self

    def _on_profile_thread(self):
        # PyTorch module hooks are process-wide, but dispatch modes are thread-local.
        return get_ident() == self._thread_id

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
        if not self._on_profile_thread():
            return
        # A global post-hook runs before user forward hooks. Close the scope last.
        if mod not in self._post_hooks:
            self._post_hooks[mod] = mod.register_forward_hook(
                self._fw_post_hook, with_kwargs=True, always_call=True
            )
        name = self._get_mod_name(mod)
        self._enter_scope(mod, name)

    def _fw_post_hook(self, mod, args, kwargs, output) -> None:
        if not self._on_profile_thread():
            return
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


_Count = TypeVar("_Count", bound=int | float | Mapping[str, int | float])


def _pair_projection(module, func, args):
    if not isinstance(module, (OTTTProjLIF, DPETProjLIF)):
        return False
    return func in _PROJECTION_OPS or (
        func in _BIAS_ADD_OPS and any(t is module.projection.bias for t in args[:2])
    )


def _is_neuron_update(active_modules, func, args, linear):
    for module in active_modules:
        if not isinstance(module, _NEURON_BASES) or _pair_projection(
            module, func, args
        ):
            continue
        # A hook can project spikes. A bare matrix product can update state.
        if func in _MATRIX_OPS:
            if linear.weight is not None or func is torch.ops.aten.linear.default:
                return False
            if not linear.grad_nodes:
                return True
            node = torch._C._current_autograd_node()
            return node is None or id(node.metadata) not in linear.grad_nodes
        if func in _BIAS_ADD_OPS and linear.bias is not None:
            return all(t is not linear.bias for t in args[:2])
        return func not in _CONVOLUTION_OPS
    return False


class BaseCounter(Generic[_Count]):
    metric_names: ClassVar[tuple[str, ...]] = ()

    def __init__(self) -> None:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.__init__-cn>` | :ref:`English <BaseCounter.__init__-en>`

        ----

        .. _BaseCounter.__init__-cn:

        * **中文**

        在 ``rules`` 中注册计数规则，在 ``ignore_modules`` 中指定要跳过的模块类型。
        ``records[scope][operation]`` 保存每个作用域中各算子的累计值。
        延迟注册的自定义算子可以用完整名称（如 ``"sj_if.forward.default"``）作为键。
        直接以算子重载为键的规则优先。

        类属性 ``metric_names`` 默认为 ``()``，此时规则返回整数或浮点数。
        即使子类只声明一个指标，如 ``("calls",)``，规则也要返回字典。
        各指标分别累加，省略的项按零计算。

        :raises TypeError: ``metric_names`` 不是字符串元组。
        :raises ValueError: 指标名为空或重复。

        ----

        .. _BaseCounter.__init__-en:

        * **English**

        Register rules in ``rules`` and list module types to skip in ``ignore_modules``.
        ``records[scope][operation]`` stores the running count for each operation.
        A lazily registered custom operator can use its full name as the rule
        key, e.g. ``"sj_if.forward.default"``. An explicit overload takes precedence.

        With the default ``metric_names = ()``, rules return an integer or a float.
        If a subclass declares any names, even just ``("calls",)``, its rules
        must return dictionaries. Each metric accumulates separately.
        Omitted keys add zero.

        :raises TypeError: ``metric_names`` is not a tuple of strings.
        :raises ValueError: A metric name is empty or repeated.
        """
        names = self.metric_names
        if not isinstance(names, tuple) or not all(isinstance(k, str) for k in names):
            raise TypeError("metric_names must be a tuple of strings")
        if "" in names or len(set(names)) != len(names):
            raise ValueError("metric_names must contain distinct, nonempty strings")
        new_count = cast(
            "Callable[[], _Count]", dict.fromkeys(names, 0).copy if names else int
        )
        self.records: dict[str, dict[Any, _Count]] = defaultdict(
            lambda: defaultdict(new_count)
        )
        self.rules: dict[Any, Callable[..., _Count]] = {}
        self.ignore_modules: list[type[nn.Module]] = []

    def _rule_key(self, event: Any) -> Any:
        return event

    def _is_ignored(self, active_modules, func=None, args=(), linear=None):
        if not self.ignore_modules:
            return False
        ignored = tuple(self.ignore_modules)
        for module in active_modules:
            if isinstance(module, ignored):
                return True
            # Training pairs run their projection outside its module scope.
            if (
                module.training
                and _pair_projection(module, func, args)
                and isinstance(module.projection, ignored)
            ):
                return True
        return False

    def _lookup_rule(self, func):
        rule = self.rules.get(func)
        # Custom operators can register after the counter is constructed.
        if (
            rule is None
            and isinstance(func, torch._ops.OpOverload)
            and func.namespace != "aten"
        ):
            return self.rules.get(str(func))
        return rule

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
        return self._lookup_rule(func) is not None

    def count(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: Optional[set[nn.Module]] = None,
        parent_names: Optional[set[str]] = None,
    ) -> _Count:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.count-cn>` | :ref:`English <BaseCounter.count-en>`

        ----

        .. _BaseCounter.count-cn:

        * **中文**

        执行一次 ``func`` 对应的规则。``record()`` 负责检查并累加结果。

        :param func: 在 ``rules`` 中注册的算子或函数。
        :type func: Any
        :param args: 位置参数。
        :type args: tuple
        :param kwargs: 关键字参数。
        :type kwargs: dict
        :param out: 算子或函数的输出。
        :type out: Any
        :param active_modules: 活跃模块，默认 ``None``，供子类使用。
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: 活跃作用域名称，默认 ``None``，供子类使用。
        :type parent_names: Optional[set[str]]
        :return: 本次调用的标量或指标字典。
        :rtype: int | float | dict[str, int | float]
        :raises KeyError: 未给 ``func`` 注册规则。

        ----

        .. _BaseCounter.count-en:

        * **English**

        Run the rule for ``func`` once. ``record()`` checks and adds the result.

        :param func: Operator or function registered in ``rules``.
        :type func: Any
        :param args: Positional arguments.
        :type args: tuple
        :param kwargs: Keyword arguments.
        :type kwargs: dict
        :param out: Operator or function output.
        :type out: Any
        :param active_modules: Active modules for subclasses. Defaults to ``None``.
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: Active scopes for subclasses. Defaults to ``None``.
        :type parent_names: Optional[set[str]]
        :return: A number or a dictionary of named increments.
        :rtype: int | float | dict[str, int | float]
        :raises KeyError: No rule is registered for ``func``.
        """
        rule = self._lookup_rule(func)
        if rule is None:
            raise KeyError(func)
        return rule(args, kwargs, out)

    def record(self, scope: str, func: Any, value: _Count) -> None:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.record-cn>` | :ref:`English <BaseCounter.record-en>`

        ----

        .. _ModuleCounter.record-cn:
        .. _BaseCounter.record-cn:

        * **中文**

        将一次调用的增量计入指定作用域。所有指标通过检查后才更新记录。

        :param scope: 模块作用域，例如 ``"SimpleNet.lif1"``。
        :type scope: str
        :param func: 算子、函数或模块事件。模块事件按匹配到的 ``(phase, module_type)`` 记录。
        :type func: Any
        :param value: 整数、浮点数或按 ``metric_names`` 命名的数值字典。
        :type value: int | float | dict[str, int | float]
        :raises TypeError: 计数的结构或数值类型与声明不符。
        :raises KeyError: 模块事件缺少匹配规则或指标名未声明。

        ----

        .. _ModuleCounter.record-en:
        .. _BaseCounter.record-en:

        * **English**

        Add one increment to a scope after checking all its metrics.

        :param scope: Module scope, e.g. ``"SimpleNet.lif1"``.
        :type scope: str
        :param func: Operator, function or module event. Module events use
            the matching ``(phase, module_type)`` key.
        :type func: Any
        :param value: An integer, a float or a dictionary keyed by ``metric_names``.
        :type value: int | float | dict[str, int | float]
        :raises TypeError: The result does not match ``metric_names`` or
            contains a value other than an integer or float.
        :raises KeyError: No module rule matches or a metric name is undeclared.
        """
        func = self._rule_key(func)
        if not self.metric_names:
            if not isinstance(value, (int, float)):
                raise TypeError(f"{func}: expected an int or float")
            record = cast("dict[Any, int | float]", self.records[scope])
            record[func] += value
            return

        if not isinstance(value, dict):
            raise TypeError(f"{func}: expected a dictionary of named counts")
        for name, amount in value.items():
            if name not in self.metric_names:
                raise KeyError(f"{func}: unknown metric {name!r}")
            if not isinstance(amount, (int, float)):
                raise TypeError(f"{func}: expected an int or float for {name!r}")

        self._add_metrics(scope, func, value)

    def _add_metrics(self, scope, func, value):
        # Reports supply fixed keys. User rules pass through record() first.
        counts = cast("dict[str, int | float]", self.records[scope][func])
        for name, amount in value.items():
            counts[name] += amount

    def get_counts(self) -> dict[str, dict[Any, _Count]]:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.get_counts-cn>` | :ref:`English <BaseCounter.get_counts-en>`

        ----

        .. _BaseCounter.get_counts-cn:

        * **中文**

        :return: 按作用域、算子分组的计数快照。每个指标字典都包含全部声明的名称。
            修改快照不会改变计数器。
        :rtype: dict[str, dict[Any, int | float | dict[str, int | float]]]

        ----

        .. _BaseCounter.get_counts-en:

        * **English**

        :return: A snapshot by scope and operation. Each metric dictionary includes
            all declared names. Editing the snapshot leaves the counter unchanged.
        :rtype: dict[str, dict[Any, int | float | dict[str, int | float]]]
        """
        if not self.metric_names:
            return {scope: dict(ops) for scope, ops in self.records.items()}
        return {
            scope: {op: copy(counts) for op, counts in ops.items()}
            for scope, ops in self.records.items()
        }

    def get_total(self, scope: str = "Global") -> _Count:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.get_total-cn>` | :ref:`English <BaseCounter.get_total-en>`

        ----

        .. _BaseCounter.get_total-cn:

        * **中文**

        :param scope: 模块作用域名称，默认 ``"Global"`` 表示整个执行过程。
        :type scope: str
        :return: 该作用域内各算子的总和。命名指标逐项求和。没有记录时各项为零。
        :rtype: int | float | dict[str, int | float]

        ----

        .. _BaseCounter.get_total-en:

        * **English**

        :param scope: Module scope. The default ``"Global"`` covers the full execution.
        :type scope: str
        :return: The sum over operations in this scope, or one sum per named metric.
            Each sum starts at zero.
        :rtype: int | float | dict[str, int | float]
        """
        values = self.records.get(scope, {}).values()
        if not self.metric_names:
            scalars = cast("Iterable[int | float]", values)
            return cast(_Count, sum(scalars))
        metrics = cast("Iterable[dict[str, int | float]]", values)
        totals = {key: sum(v[key] for v in metrics) for key in self.metric_names}
        return cast(_Count, totals)

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <BaseCounter.reset-cn>` | :ref:`English <BaseCounter.reset-en>`

        ----

        .. _BaseCounter.reset-cn:

        * **中文**

        清空所有作用域的计数，保留规则、指标名和要跳过的模块类型。

        ----

        .. _BaseCounter.reset-en:

        * **English**

        Clear counts in all scopes. Keep the rules, metric names and ignored
        module types.
        """
        self.records.clear()


class _NetworkCounter(BaseCounter[int | float]):
    def _is_ignored(self, active_modules, func, args, linear):
        return _is_neuron_update(
            active_modules, func, args, linear
        ) or super()._is_ignored(active_modules, func, args)


class ModuleCounter(BaseCounter[_Count]):
    def __init__(self) -> None:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.__init__-cn>` | :ref:`English <ModuleCounter.__init__-en>`

        ----

        .. _ModuleCounter.__init__-cn:

        * **中文**

        用 ``("forward", module_type)`` 或 ``("backward", module_type)`` 注册模块规则。
        规则接收 ``(module, args, kwargs, out)``，返回值格式与 :class:`BaseCounter` 相同。

        :raises TypeError: ``metric_names`` 不是字符串元组。
        :raises ValueError: 指标名为空或重复。

        ----

        .. _ModuleCounter.__init__-en:

        * **English**

        Register rules under ``("forward", module_type)`` or
        ``("backward", module_type)``. Each rule takes ``(module, args, kwargs, out)``.
        Rules use the same return format as :class:`BaseCounter`.

        :raises TypeError: ``metric_names`` is not a tuple of strings.
        :raises ValueError: A metric name is empty or repeated.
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
    ) -> _Count:
        r"""
        **API Language** - :ref:`中文 <ModuleCounter.count-cn>` |
        :ref:`English <ModuleCounter.count-en>`

        ----

        .. _ModuleCounter.count-cn:

        * **中文**

        按模块类型的继承顺序调用第一个匹配的规则。

        :param func: ``(phase, module)``，其中 ``phase`` 为 ``"forward"`` 或 ``"backward"``。
        :type func: Any
        :param args: 模块钩子的位置参数。
        :type args: tuple
        :param kwargs: 模块钩子的关键字参数。
        :type kwargs: dict
        :param out: 前向输出或反向的输出梯度。
        :type out: Any
        :param active_modules: 活跃模块，默认 ``None``，供子类使用。
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: 活跃作用域名称，默认 ``None``，供子类使用。
        :type parent_names: Optional[set[str]]
        :return: 本次调用的标量或指标字典。
        :rtype: int | float | dict[str, int | float]
        :raises KeyError: 当前阶段没有匹配的模块规则。

        ----

        .. _ModuleCounter.count-en:

        * **English**

        Run the first matching rule in the module type's method resolution order.

        :param func: ``(phase, module)`` with phase ``"forward"`` or ``"backward"``.
        :type func: Any
        :param args: Positional module-hook arguments.
        :type args: tuple
        :param kwargs: Keyword module-hook arguments.
        :type kwargs: dict
        :param out: Forward output or output gradients during backward.
        :type out: Any
        :param active_modules: Active modules for subclasses. Defaults to ``None``.
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: Active scopes for subclasses. Defaults to ``None``.
        :type parent_names: Optional[set[str]]
        :return: The scalar or named increments for this call.
        :rtype: int | float | dict[str, int | float]
        :raises KeyError: No module rule matches this phase.
        """
        _, module = func
        rule = self.rules[self._rule_key(func)]
        return rule(module, args, kwargs, out)


class _CounterMode:
    def __init__(self, counters: Sequence[BaseCounter], strict: bool = False):
        super().__init__()
        self.counters = counters
        self.strict = strict
        self._unsupported: dict[BaseCounter, dict[str, int]] = {}
        self._linear = None

    def __enter__(self):
        self._unsupported = {counter: {} for counter in self.counters}
        with ExitStack() as stack:
            stack.enter_context(self.module_tracker)
            if any(isinstance(c, _NetworkCounter) for c in self.counters):
                self._linear = stack.enter_context(_LinearContext())
                self._linear.grad_nodes = {}
            super().__enter__()
            self._contexts = stack.pop_all()
        return self

    def __exit__(self, *args):
        try:
            return super().__exit__(*args)
        finally:
            self._linear = None
            self._contexts.__exit__(*args)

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

    def _should_skip(
        self,
        counter: BaseCounter,
        func: Any,
        args: tuple,
        active_modules: set[nn.Module],
    ) -> bool:
        if counter._is_ignored(active_modules, func, args, self._linear):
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
        linear = self._linear
        if linear is not None and linear.weight is not None:
            # Bind before an in-place squeeze changes the product's grad_fn.
            linear.bind_product()
            if (
                func in _MATRIX_OPS
                and torch.is_grad_enabled()
                and any(isinstance(m, _NEURON_BASES) for m in active_modules)
            ):
                linear.product = out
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

        将计数器绑定到模型。前向和完整反向钩子触发自定义模块规则。
        只有同一上下文内的反向传播才会计数。逻辑访存只统计前向执行的 ATen 算子。
        退出上下文会移除钩子，保留计数。

        :param counters: 模块计数器列表
        :type counters: list[ModuleCounter]
        :param model: 被统计模型
        :type model: torch.nn.Module
        :param strict: 默认 ``False``，记录缺少规则的事件和无法识别的参数访问。
            设为 ``True`` 时抛出 ``NotImplementedError``。
        :type strict: bool

        ----

        .. _ModuleCounterMode.__init__-en:

        * **English**

        Bind counters to a model. Forward and full backward hooks invoke custom
        module rules. A backward pass counts only in the context that observed
        its forward. Logical memory counts forward ATen operations only.
        Exiting the context removes the hooks and preserves counts.

        :param counters: Module counters
        :type counters: list[ModuleCounter]
        :param model: Model to profile
        :type model: torch.nn.Module
        :param strict: By default (``False``), record missing rules for matched
            events and unresolved parameter accesses. Set to ``True`` to raise
            ``NotImplementedError``.
        :type strict: bool
        """
        super().__init__(counters, strict)
        self.model = model
        self._contexts: ExitStack | None = None

    def _register_hooks(self, stack, counters):
        scopes = {}
        stack.callback(scopes.clear)

        def record(phase, module, args, kwargs, out):
            active, parents = scopes[module]
            with _exclude_dispatch():
                self._record_counts(
                    (phase, module),
                    args,
                    kwargs,
                    out,
                    active_modules=active,
                    parent_names=parents,
                    counters=counters,
                )

        def forward(module, args, kwargs, out):
            record("forward", module, args, kwargs, out)

        def backward(module, grad_input, grad_output):
            # A retained autograd graph can outlive its module hook.
            if scopes:
                record("backward", module, grad_input, {}, grad_output)

        root = type(self.model).__name__
        for path, module in self.model.named_modules():
            if path:
                parent = self.model.get_submodule(path.rpartition(".")[0])
                active, parents = scopes[parent]
                scopes[module] = active | {module}, parents | {f"{root}.{path}"}
            else:
                scopes[module] = {module}, {"Global", root}
            if any(c.has_rule(("forward", module)) for c in counters):
                stack.enter_context(
                    module.register_forward_hook(forward, with_kwargs=True)
                )
            if any(c.has_rule(("backward", module)) for c in counters):
                stack.enter_context(module.register_full_backward_hook(backward))

    def __enter__(self) -> "ModuleCounterMode":
        if self._contexts is not None:
            raise RuntimeError("ModuleCounterMode is already active.")
        self._unsupported = {counter: {} for counter in self.counters}
        with ExitStack() as stack:
            module_counters = []
            for counter in self.counters:
                if hasattr(counter, "_dispatch_context"):
                    stack.enter_context(
                        counter._dispatch_context(
                            self.model, self.strict, self._unsupported[counter]
                        )
                    )
                    # Explicit rules on a dispatch counter have their own coverage.
                    if counter.rules:
                        self._register_hooks(stack, [counter])
                else:
                    module_counters.append(counter)
            if module_counters:
                self._register_hooks(stack, module_counters)
            self._contexts = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self._contexts.__exit__(exc_type, exc, tb)
        finally:
            self._contexts = None


class DispatchCounterMode(_CounterMode, TorchDispatchMode):
    def __init__(self, counters: list[BaseCounter], strict: bool = False):
        r"""
        **API Language** - :ref:`中文 <DispatchCounterMode.__init__-cn>` | :ref:`English <DispatchCounterMode.__init__-en>`

        ----

        .. _DispatchCounterMode.__init__-cn:

        * **中文**

        在上下文中，每个 ATen 算子执行成功后，各计数器按自己的规则计数。
        :class:`ActiveModuleTracker` 跟踪活跃模块。每次计数同时记入
        ``Global`` 和各层模块作用域，读取总数时只需查看 ``Global``。

        :param counters: 参与统计的计数器。每个计数器可单独忽略模块。
        :type counters: list[BaseCounter]
        :param strict: 默认 ``False``，用 ``get_unsupported(counter)`` 查看缺少规则的算子。
            设为 ``True`` 时，任一计数器缺少规则都会抛出 ``NotImplementedError``。
        :type strict: bool

        ----

        .. _DispatchCounterMode.__init__-en:

        * **English**

        After each ATen operation succeeds, each counter applies its own rules.
        :class:`ActiveModuleTracker` tracks the active modules. Counts appear in
        ``Global`` and in every enclosing module. Read ``Global`` for the total.

        :param counters: Counters to run. Each can exclude different modules.
        :type counters: list[BaseCounter]
        :param strict: By default (``False``), inspect missing rules with
            ``get_unsupported(counter)``. With ``True``, a missing rule in any counter
            raises ``NotImplementedError``.
        :type strict: bool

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
