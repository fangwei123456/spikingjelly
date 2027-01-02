from __future__ import annotations

import weakref
from collections import defaultdict
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.overrides import resolve_name

from ._aten import (
    _ADD_SUB_OPS,
    _COMPARISON_OPS,
    _MUL_DIV_OPS,
    _REGISTERED_NEURON_STATES,
    _TO_OPS,
    _is_identity,
)
from ._sparse_memory import active_element_count, dense_bytes, is_sparse_access_tensor
from .base import _NEURON_BASES, BaseCounter, _collect_tensors

__all__ = ["NeuronStateCounter"]

aten = torch.ops.aten

_IGNORED_OP_PREFIXES = (
    "aten.detach",
    "aten.view",
    "aten.alias",
    "aten._unsafe_view",
    "aten.as_strided",
    "aten.expand",
    "aten.slice",
    "aten.select.int",
    "aten.select_copy",
    "aten.unsqueeze",
    "aten.squeeze",
    "aten.transpose",
    "aten.permute",
    "aten.lift_fresh",
)

_INPLACE_NONLINEAR_OPS = {
    aten.sigmoid_.default,
    aten.sqrt_.default,
    aten.exp_.default,
    aten.tanh_.default,
}
_NONLINEAR_OPS = _INPLACE_NONLINEAR_OPS | {
    aten.sigmoid.default,
    aten.rsqrt.default,
    aten.sqrt.default,
    aten.exp.default,
    aten.tanh.default,
}

_SELECT_OPS = {
    aten.where.self,
    aten.where.ScalarOther,
    aten.where.ScalarSelf,
}

_STATE_COPY_OPS = {
    aten.clone.default,
    aten.copy_.default,
    aten._to_copy.default,
    *_TO_OPS,
}


def _storage_key(x: torch.Tensor) -> tuple[Any, ...]:
    if x.is_meta:
        # Meta tensors do not own real storage; use object identity as a proxy.
        storage_ptr = id(x)
    else:
        try:
            storage_ptr = x.untyped_storage().data_ptr()
        except (RuntimeError, AttributeError):
            storage_ptr = id(x)
    return (
        x.device.type,
        x.device.index,
        x.dtype,
        storage_ptr,
    )


class NeuronStateCounter(BaseCounter[dict[str, int | float]]):
    metric_names = (
        "state_reads",
        "state_writes",
        "state_adds",
        "state_muls",
        "state_comps",
        "state_nonlinear_ops",
        "state_reset_ops",
        "state_select_ops",
        "spike_triggered_ops",
        "timestep_dense_ops",
        "neuron_logical_steps",
    )
    _ignore_functional_forward = True

    def __init__(
        self,
        *,
        strict: bool = False,
        extra_state_rules: dict[type[nn.Module], Callable] | None = None,
        zero_ratio_threshold: float = 0.5,
        enable_sparse_memory_estimation: bool = True,
    ) -> None:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter-cn>` |
        :ref:`English <NeuronStateCounter-en>`

        ----

        .. _NeuronStateCounter-cn:

        * **中文**

        统计 ``BaseNode``、``SimpleBaseNode`` 和 ``ActivationAwareIFNode`` 在常规
        前向调用 ``node(x)`` 期间的状态读写字节数和各类操作次数。反向传播和显式状态
        调用 ``node.functional_forward(...)`` 不计入（返回零）。``get_total()``
        逐项求和。
        ``get_projection_counts()`` 给出每个作用域的等效计算量、膜电位读写量和
        缓冲区峰值。多次前向传播的读写量相加，缓冲区容量取最大值。

        注册神经元算子隐藏了内部算术操作。计数器按每步读取和写回状态各一次
        估算访存量，用输入元素数作为 ``neuron_logical_steps``。

        计数器通过 ``full_like`` 识别从标量初始化的膜电位。如果自定义神经元还用
        ``full_like`` 分配临时张量，可用 ``extra_state_rules`` 覆盖该类的计数。

        :param strict: 默认为 ``False``。此设置不改变内置规则的计数行为。
        :type strict: bool
        :param extra_state_rules: 额外的状态规则，格式为
          ``{module_type: callable}``。其中 ``callable`` 的签名为
          ``(module, func, args, kwargs, out, state_tensor_keys) -> dict | None``。
          ``state_tensor_keys`` 是由 ``_storage_key(tensor)`` 生成的键集合。
          返回非 ``None`` 时覆盖默认规则，包括已注册的神经元算子。
          规则返回的键必须在 ``metric_names`` 中声明，省略项按零计。
        :type extra_state_rules: Optional[dict[type[nn.Module], Callable]]
        :param zero_ratio_threshold: 非二元输入按稀疏方式计数的最小零值比例，默认 0.5。
        :type zero_ratio_threshold: float
        :param enable_sparse_memory_estimation: 默认启用稀疏访存估算，关闭时按完整张量计。
        :type enable_sparse_memory_estimation: bool
        :raises TypeError: 自定义规则不可调用。

        ----

        .. _NeuronStateCounter-en:

        * **English**

        Track state reads and writes in bytes and count operations by type
        for ``BaseNode``, ``SimpleBaseNode``, and ``ActivationAwareIFNode``
        during ordinary ``node(x)`` forward calls. Backward operations and
        explicit-state ``node.functional_forward(...)`` calls are excluded
        (returning zero). ``get_total()`` sums each metric.
        ``get_projection_counts()`` reports equivalent operations, membrane
        potential reads and writes, and peak buffer size per scope. Across
        forward passes, bytes add up and buffer size takes the maximum.

        For registered neuron operators, count one state read and write per
        step and set ``neuron_logical_steps`` to the input element count.
        The operator hides its internal arithmetic.

        The counter recognizes ``full_like`` as voltage initialization from a
        scalar. If a custom neuron also allocates scratch tensors this way,
        override its counts with ``extra_state_rules``.

        :param strict: Defaults to ``False``. This setting has no effect on
            the built-in rules.
        :type strict: bool
        :param extra_state_rules: additional rules in the form
          ``{module_type: callable}``. The callable signature is
          ``(module, func, args, kwargs, out, state_tensor_keys) -> dict | None``.
          ``state_tensor_keys`` is a set of ``_storage_key(tensor)`` tuples.
          A non-``None`` result overrides the default, including for registered
          neuron operators. Return keys declared in ``metric_names``.
          Omitted metrics add zero.
        :type extra_state_rules: Optional[dict[type[nn.Module], Callable]]
        :param zero_ratio_threshold: Minimum fraction of zeros for treating a
            non-binary input as sparse. Defaults to 0.5.
        :type zero_ratio_threshold: float
        :param enable_sparse_memory_estimation: Estimate sparse accesses by
            default. Set to ``False`` to count full tensors.
        :type enable_sparse_memory_estimation: bool
        :raises TypeError: A custom rule is not callable.
        """
        super().__init__()
        self.strict = strict
        self.zero_ratio_threshold = zero_ratio_threshold
        self.enable_sparse_memory_estimation = enable_sparse_memory_estimation
        rules = extra_state_rules or {}
        for module_type, rule in rules.items():
            if not callable(rule):
                raise TypeError(
                    "extra_state_rules values must be callable, "
                    f"got {type(rule).__name__} for {module_type.__name__}."
                )
        self.extra_state_rules = dict(rules)
        self._buffer_bytes: dict[str, int] = defaultdict(int)
        self.warnings: list[str] = []
        self._functional_state_refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def has_rule(self, func: Any) -> bool:
        return True

    def _observe_buffer(self, scopes, size):
        for scope in scopes if scopes is not None else ("Global",):
            self._buffer_bytes[scope] = max(self._buffer_bytes[scope], size)

    def count(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: set[nn.Module] | None = None,
        parent_names: set[str] | None = None,
    ) -> dict[str, int | float]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.count-cn>` |
        :ref:`English <NeuronStateCounter.count-en>`

        ----

        .. _NeuronStateCounter.count-cn:

        * **中文**

        计算一个 ATen 或注册神经元算子的状态读写量和操作次数。内置规则更新缓冲区峰值。
        ``DispatchCounterMode`` 将返回的增量交给 ``record()``，按作用域累加。

        :param func: 已执行的算子。
        :type func: Any
        :param args: func 的位置参数
        :type args: tuple
        :param kwargs: func 的关键字参数
        :type kwargs: dict
        :param out: func 的输出
        :type out: Any
        :param active_modules: 活跃模块集合。默认 ``None`` 时返回空字典。
        :type active_modules: Optional[set[nn.Module]]
        :param parent_names: 记录状态缓冲区峰值的作用域，默认 ``None`` 表示 ``Global``。
        :type parent_names: Optional[set[str]]
        :return: 本次操作的指标增量。未触及状态时返回空字典。
        :rtype: dict[str, int | float]

        ----

        .. _NeuronStateCounter.count-en:

        * **English**

        Compute state traffic and operation counts for one ATen or registered
        neuron operator. Built-in rules update the peak buffer size here.
        ``DispatchCounterMode`` passes the increments to ``record()`` for each scope.

        :param func: The operator that ran.
        :type func: Any
        :param args: positional arguments of func
        :type args: tuple
        :param kwargs: keyword arguments of func
        :type kwargs: dict
        :param out: output of func
        :type out: Any
        :param active_modules: Active modules. If omitted or ``None``, the
            counter returns an empty dictionary.
        :type active_modules: Optional[set[nn.Module]]
        :param parent_names: Scopes for the peak buffer size. ``None`` uses ``Global``.
        :type parent_names: Optional[set[str]]
        :return: Metric increments for this operation, empty if it touches no state.
        :rtype: dict[str, int | float]
        """
        if torch._C._current_autograd_node() is not None:
            return {}
        neurons = [m for m in active_modules or () if isinstance(m, _NEURON_BASES)]
        if not neurons:
            return {}

        op_name = resolve_name(func)
        state_positions = _REGISTERED_NEURON_STATES.get(op_name)
        state_tensor_keys: set[tuple[Any, ...]] = set()
        for module in neurons:
            for value in module._memories.values():
                if torch.is_tensor(value):
                    state_tensor_keys.add(_storage_key(value))

        live_refs = []
        for state_ref in self._functional_state_refs:
            tensor = state_ref()
            if tensor is not None:
                live_refs.append(state_ref)
                state_tensor_keys.add(_storage_key(tensor))
        self._functional_state_refs = live_refs

        # BaseNode initializes scalar voltages with full_like.
        if func is aten.full_like.default and (
            not state_tensor_keys
            or any(isinstance(m._memories.get("v"), float) for m in neurons)
        ):
            materialized_state = _collect_tensors(out)[0]
            self._functional_state_refs.append(weakref.ref(materialized_state))
            state_tensor_keys.add(_storage_key(materialized_state))

        if state_positions is not None and self.extra_state_rules:
            state_tensor_keys.update(_storage_key(args[i]) for i in state_positions)

        if not state_tensor_keys and state_positions is None:
            return {}

        for module in neurons:
            rule = self.extra_state_rules.get(type(module))
            if rule is None:
                continue
            breakdown = rule(module, func, args, kwargs, out, state_tensor_keys)
            if breakdown is not None:
                return breakdown

        if state_positions is not None:
            x_seq = args[0]
            steps = int(x_seq.shape[0])
            state_bytes = sum(dense_bytes(args[index]) for index in state_positions)
            self._observe_buffer(parent_names, state_bytes)
            return {
                "state_reads": state_bytes * steps,
                "state_writes": state_bytes * steps,
                "neuron_logical_steps": x_seq.numel(),
            }

        if op_name.startswith(_IGNORED_OP_PREFIXES) or _is_identity(func, args, out):
            return {}

        state_inputs, drivers = [], []
        for tensor in _collect_tensors((args, kwargs)):
            if _storage_key(tensor) in state_tensor_keys:
                state_inputs.append(tensor)
            else:
                drivers.append(tensor)
        if not state_inputs:
            return {}

        state_buffer_bytes = max(dense_bytes(t) for t in state_inputs)
        # copy_ overwrites its first operand without reading it.
        copying_to_state = func is aten.copy_.default and state_inputs[0] is args[0]
        output_tensors = (
            [state_inputs.pop(0)] if copying_to_state else _collect_tensors(out)
        )
        out_numel = sum(t.numel() for t in output_tensors)
        active = None
        if self.enable_sparse_memory_estimation:
            active = max(
                (
                    active_element_count(t)
                    for t in drivers
                    if is_sparse_access_tensor(
                        t, zero_ratio_threshold=self.zero_ratio_threshold
                    )
                ),
                default=None,
            )
        if active is None or copying_to_state:
            state_reads = sum(dense_bytes(t) for t in state_inputs)
            out_bytes = sum(dense_bytes(t) for t in output_tensors)
        else:
            state_reads = sum(
                min(active, t.numel()) * t.element_size() for t in state_inputs
            )
            out_bytes = sum(
                min(active, t.numel()) * t.element_size() for t in output_tensors
            )

        metrics = {"state_reads": state_reads}
        writes_state = False
        if func is aten.addcmul.default:
            metrics["state_adds"] = out_numel
            metrics["state_muls"] = out_numel * (
                1 if kwargs.get("value", 1) == 1 else 2
            )
            writes_state = True
        elif func in _ADD_SUB_OPS:
            metrics["state_adds"] = out_numel
            writes_state = True
        elif func in _MUL_DIV_OPS:
            metrics["state_muls"] = out_numel
            writes_state = True
        elif func in _COMPARISON_OPS:
            metrics["state_comps"] = out_numel
        elif func in _NONLINEAR_OPS:
            metrics["state_nonlinear_ops"] = out_numel
            writes_state = func in _INPLACE_NONLINEAR_OPS
        elif func in _SELECT_OPS:
            metrics["state_select_ops"] = out_numel
            writes_state = True
        elif func in _STATE_COPY_OPS:
            writes_state = True

        if writes_state and output_tensors:
            metrics["state_writes"] = out_bytes
            self._functional_state_refs.extend(
                weakref.ref(tensor) for tensor in output_tensors
            )
            if active is not None:
                metrics["state_reset_ops"] = out_numel
                metrics["spike_triggered_ops"] = out_numel
            else:
                metrics["timestep_dense_ops"] = out_numel

        if not any(metrics.values()):
            return {}

        self._observe_buffer(parent_names, state_buffer_bytes)
        return metrics

    def record(self, scope: str, func: Any, value: dict[str, int | float]) -> None:
        if isinstance(value, dict) and not value:
            return
        super().record(scope, func, value)

    def get_metric_counts(self) -> dict[str, dict[str, int | float]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_metric_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_metric_counts-en>`

        ----

        .. _NeuronStateCounter.get_metric_counts-cn:

        * **中文**

        :return: 按 scope 聚合的细粒度状态统计
        :rtype: dict[str, dict[str, int | float]]

        ----

        .. _NeuronStateCounter.get_metric_counts-en:

        * **English**

        :return: fine-grained state metrics aggregated by scope
        :rtype: dict[str, dict[str, int | float]]
        """
        return {scope: self.get_total(scope) for scope in self.records}

    def get_projection_counts(self) -> dict[str, dict[str, int | float]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_projection_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_projection_counts-en>`

        ----

        .. _NeuronStateCounter.get_projection_counts-cn:

        * **中文**

        :return: 各作用域的状态更新估算。``state_mac_like`` 和 ``state_acc_like``
            只描述状态运算，不计入网络 MAC、AC 或 Simple Energy 的计算成本。
        :rtype: dict[str, dict[str, int | float]]

        ----

        .. _NeuronStateCounter.get_projection_counts-en:

        * **English**

        :return: State estimates per scope. ``state_mac_like`` and ``state_acc_like``
            describe state arithmetic only. They contribute no network MACs,
            ACs or Simple Energy compute cost.
        :rtype: dict[str, dict[str, int | float]]
        """
        return {
            scope: {
                "read_potential": counts["state_reads"],
                "write_potential": counts["state_writes"],
                "state_mac_like": counts["state_muls"],
                "state_acc_like": counts["state_adds"]
                + counts["state_comps"]
                + counts["state_nonlinear_ops"]
                + counts["state_select_ops"],
                "potential_buffer_bytes": self._buffer_bytes.get(scope, 0),
            }
            for scope, counts in self.get_metric_counts().items()
        }

    def get_extra_counts(self) -> dict[str, dict[str, int | float]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_extra_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_extra_counts-en>`

        ----

        .. _NeuronStateCounter.get_extra_counts-cn:

        * **中文**

        :return: 返回与 :meth:`get_projection_counts` 相同的结果
        :rtype: dict[str, dict[str, int | float]]

        ----

        .. _NeuronStateCounter.get_extra_counts-en:

        * **English**

        :return: returns the same result as :meth:`get_projection_counts`
        :rtype: dict[str, dict[str, int | float]]
        """
        return self.get_projection_counts()

    def reset(self) -> None:
        super().reset()
        self._buffer_bytes.clear()
        self.warnings.clear()
        self._functional_state_refs.clear()
