from __future__ import annotations

import sys
import warnings
import weakref
from collections import defaultdict
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.overrides import resolve_name

from ..neuron.base_node import BaseNode
from ._sparse_memory import active_element_count, dense_bytes, is_sparse_access_tensor
from .base import BaseCounter, _collect_tensors

__all__ = ["NeuronStateCounter"]

aten = torch.ops.aten


def _in_state_materialization(active_nodes: list[BaseNode]) -> bool:
    # The ATen signature alone cannot distinguish voltage from scratch tensors.
    frame = sys._getframe(1)
    try:
        while frame is not None:
            if (
                frame.f_code.co_name == "materialize_states"
                and frame.f_locals.get("self") in active_nodes
            ):
                return True
            frame = frame.f_back
        return False
    finally:
        del frame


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

_ADD_OPS = {
    aten.add.Tensor,
    aten.add_.Tensor,
    aten.add.Scalar,
    aten.add_.Scalar,
    aten.sub.Tensor,
    aten.sub_.Tensor,
    aten.sub.Scalar,
    aten.sub_.Scalar,
    aten.rsub.Tensor,
    aten.rsub.Scalar,
}

_MUL_OPS = {
    aten.mul.Tensor,
    aten.mul_.Tensor,
    aten.mul.Scalar,
    aten.mul_.Scalar,
    aten.div.Tensor,
    aten.div_.Tensor,
    aten.div.Scalar,
    aten.div_.Scalar,
}

_COMP_OPS = {
    aten.eq.Tensor,
    aten.eq.Scalar,
    aten.ne.Tensor,
    aten.ne.Scalar,
    aten.lt.Tensor,
    aten.lt.Scalar,
    aten.le.Tensor,
    aten.le.Scalar,
    aten.gt.Tensor,
    aten.gt.Scalar,
    aten.ge.Tensor,
    aten.ge.Scalar,
}

_NONLINEAR_OPS = {
    aten.sigmoid.default,
    aten.sigmoid_.default,
    aten.rsqrt.default,
    aten.sqrt.default,
    aten.sqrt_.default,
    aten.exp.default,
    aten.exp_.default,
    aten.tanh.default,
    aten.tanh_.default,
}

_INPLACE_NONLINEAR_OPS = {
    aten.sigmoid_.default,
    aten.sqrt_.default,
    aten.exp_.default,
    aten.tanh_.default,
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
}

_REGISTERED_NEURON_STATES = {
    "sj_if": (1,),
    "sj_lif": (1,),
    "sj_plif": (1,),
    "sj_qif": (1,),
    "sj_eif": (1,),
    "sj_izhikevich": (1, 2),
    "sj_ilif": (1,),
    "sj_activation_aware_if": (1,),
    "sj_stbif": (1, 2),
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


def _numel_tree(tree: Any) -> int:
    return sum(int(x.numel()) for x in _collect_tensors(tree))


def _bytes_tree(tree: Any) -> int:
    return sum(dense_bytes(x) for x in _collect_tensors(tree))


class NeuronStateCounter(BaseCounter):
    def __init__(
        self,
        *,
        strict: bool = False,
        extra_state_rules: dict[type[nn.Module], Callable] | None = None,
        zero_ratio_threshold: float = 0.5,
        enable_sparse_memory_estimation: bool = True,
    ):
        """
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter-cn>` |
        :ref:`English <NeuronStateCounter-en>`

        ----

        .. _NeuronStateCounter-cn:

        * **中文**

        神经元内部状态计数器，用于统计 ``BaseNode`` 及其子类在运行时的状态读写和原语操作。

        该计数器会输出两类结果：

        - ``metric_records``：细粒度状态统计，如 ``state_reads``、``state_writes``、
          ``state_adds``、``state_nonlinear_ops`` 等
        - ``projection_records``：较粗粒度投影，如 ``read_potential``、
          ``write_potential``、``state_mac_like``、``state_acc_like``

        注册神经元算子不暴露内部原语。此时 ``state_reads`` 和
        ``state_writes`` 按每步状态字节数乘以时间步数估算，
        ``neuron_logical_steps`` 等于输入元素数；不会推断内部原语分解。

        :param strict: 是否在遇到不支持的状态操作时直接抛异常
        :type strict: bool
        :param extra_state_rules: 额外的状态规则，格式为
          ``{module_type: callable}``。其中 ``callable`` 的签名为
          ``(module, func, args, kwargs, out, state_tensor_keys) -> dict | None``；
          其中 ``state_tensor_keys`` 为 ``_storage_key(tensor)`` 形式的键集合；
          若返回非 ``None``，则覆盖默认统计逻辑
        :type extra_state_rules: Optional[dict[type[nn.Module], Callable]]

        ----

        .. _NeuronStateCounter-en:

        * **English**

        Counter for tracking runtime state reads/writes and primitive operations
        inside ``BaseNode`` and its subclasses.

        It exposes two result families:

        - ``metric_records``: fine-grained state metrics such as ``state_reads``,
          ``state_writes``, ``state_adds``, and ``state_nonlinear_ops``
        - ``projection_records``: coarser projections such as ``read_potential``,
          ``write_potential``, ``state_mac_like``, and ``state_acc_like``

        Registered neuron operators do not expose their internal primitives.
        For them, ``state_reads`` and ``state_writes`` estimate state bytes
        per step multiplied by the number of steps, and
        ``neuron_logical_steps`` equals the input element count. The counter
        does not infer a primitive-operation breakdown.

        :param strict: whether to raise immediately on unsupported state operations
        :type strict: bool
        :param extra_state_rules: additional rules in the form
          ``{module_type: callable}``. The callable signature is
          ``(module, func, args, kwargs, out, state_tensor_keys) -> dict | None``;
          ``state_tensor_keys`` contains ``_storage_key(tensor)`` tuples, and a
          custom rule should compare against those keys rather than ``id(tensor)``.
          When it returns non-``None``, the default counting logic is overridden
        :type extra_state_rules: Optional[dict[type[nn.Module], Callable]]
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
        self.metric_records: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.projection_records: dict[str, dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.warnings: list[str] = []
        self._warned_modules: set[int] = set()
        self._pending_metrics: dict[str, int] | None = None
        self._pending_projection: dict[str, int] | None = None
        self._functional_state_refs: list[weakref.ReferenceType[torch.Tensor]] = []

    def has_rule(self, func) -> bool:
        return True

    def _warn_or_raise(self, module: BaseNode, message: str):
        if self.strict:
            raise ValueError(message)
        module_id = id(module)
        if module_id in self._warned_modules:
            return
        self._warned_modules.add(module_id)
        self.warnings.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def count(
        self,
        func,
        args: tuple,
        kwargs: dict,
        out,
        active_modules: set[nn.Module] | None = None,
        parent_names: set[str] | None = None,
    ) -> int:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.count-cn>` |
        :ref:`English <NeuronStateCounter.count-en>`

        ----

        .. _NeuronStateCounter.count-cn:

        * **中文**

        统计一次 Aten 操作或注册神经元算子对神经元内部状态的影响。

        该函数会判断当前操作是否涉及 ``BaseNode`` 子类的内部状态张量，
        并根据操作类型（加法、乘法、比较、非线性、选择等）记录对应的
        细粒度状态统计。如果启用了稀疏内存估计，还会根据输入张量的
        稀疏度调整计数方式。

        对注册神经元算子，状态读写按状态字节数乘以时间步数估算，并记录
        ``neuron_logical_steps``；不将不透明实现拆解为虚构的原语操作数。

        :param func: 待计算的 aten 操作
        :type func: Any
        :param args: func 的位置参数
        :type args: tuple
        :param kwargs: func 的关键字参数
        :type kwargs: dict
        :param out: func 的输出
        :type out: Any
        :param active_modules: 当前活跃模块集合
        :type active_modules: Optional[set[nn.Module]]
        :param parent_names: 当前活跃父模块名称集合
        :type parent_names: Optional[set[str]]
        :return: 所有状态相关操作数之和（非零计数的总和）
        :rtype: int

        ----

        .. _NeuronStateCounter.count-en:

        * **English**

        Count the impact of an ATen operation or registered neuron operator on
        internal neuron state.

        This function checks whether the current operation involves internal
        state tensors of ``BaseNode`` subclasses, and records fine-grained
        state metrics according to the operation type (addition, multiplication,
        comparison, nonlinear, selection, etc.). When sparse memory estimation
        is enabled, the counting is adjusted based on the sparsity of input
        tensors.

        For registered neuron operators, state reads and writes are estimated
        from state bytes multiplied by time steps, and ``neuron_logical_steps``
        is recorded. Opaque implementations are not assigned an invented
        primitive-operation breakdown.

        :param func: the aten operation to be calculated
        :type func: Any
        :param args: positional arguments of func
        :type args: tuple
        :param kwargs: keyword arguments of func
        :type kwargs: dict
        :param out: output of func
        :type out: Any
        :param active_modules: currently active module instances
        :type active_modules: Optional[set[nn.Module]]
        :param parent_names: names of currently active parent modules
        :type parent_names: Optional[set[str]]
        :return: total count of all state-related operations
        :rtype: int
        """
        active_modules = set() if active_modules is None else active_modules
        active_base_nodes = [m for m in active_modules if isinstance(m, BaseNode)]
        if not active_base_nodes:
            self._pending_metrics = None
            self._pending_projection = None
            return 0

        op_name = resolve_name(func)
        namespace = op_name.split(".", 1)[0]
        state_positions = _REGISTERED_NEURON_STATES.get(namespace)
        if (
            state_positions is not None
            and op_name.endswith(".forward.default")
            and args[0].device.type == "cuda"
        ):
            x_seq = args[0]
            steps = int(x_seq.shape[0])
            state_bytes = sum(dense_bytes(args[index]) for index in state_positions)
            logical_steps = int(x_seq.numel())
            return self._store_breakdown(
                {
                    "state_reads": state_bytes * steps,
                    "state_writes": state_bytes * steps,
                    "neuron_logical_steps": logical_steps,
                    "state_adds": 0,
                    "state_muls": 0,
                    "state_comps": 0,
                    "state_nonlinear_ops": 0,
                    "state_reset_ops": 0,
                    "state_select_ops": 0,
                    "spike_triggered_ops": 0,
                    "timestep_dense_ops": 0,
                },
                state_buffer_bytes=state_bytes,
            )

        state_tensor_keys: set[tuple[Any, ...]] = set()
        for module in active_base_nodes:
            for value in module._memories.values():
                if torch.is_tensor(value):
                    state_tensor_keys.add(_storage_key(value))

        live_refs = []
        live_states = []
        for state_ref in self._functional_state_refs:
            tensor = state_ref()
            if tensor is not None:
                live_refs.append(state_ref)
                live_states.append(tensor)
        self._functional_state_refs = live_refs
        state_tensor_keys.update(_storage_key(tensor) for tensor in live_states)

        if func is aten.full_like.default and _in_state_materialization(
            active_base_nodes
        ):
            materialized_state = _collect_tensors(out)[0]
            self._functional_state_refs.append(weakref.ref(materialized_state))
            state_tensor_keys.add(_storage_key(materialized_state))

        if not state_tensor_keys:
            self._pending_metrics = None
            self._pending_projection = None
            return 0

        for module in active_base_nodes:
            rule = self.extra_state_rules.get(type(module))
            if rule is None:
                continue
            breakdown = rule(module, func, args, kwargs, out, state_tensor_keys)
            if breakdown is not None:
                return self._store_breakdown(breakdown)

        if op_name.startswith(_IGNORED_OP_PREFIXES):
            self._pending_metrics = None
            self._pending_projection = None
            return 0

        tensors_in = _collect_tensors((args, kwargs))
        if (
            func is aten.copy_.default
            and len(args) > 0
            and torch.is_tensor(args[0])
            and _storage_key(args[0]) in state_tensor_keys
        ):
            state_source_tensors = [
                x
                for x in _collect_tensors((args[1:], kwargs))
                if _storage_key(x) in state_tensor_keys
            ]
            state_target_tensors = [args[0]]
        else:
            state_source_tensors = [
                x for x in tensors_in if _storage_key(x) in state_tensor_keys
            ]
            state_target_tensors = []

        state_related_tensors = state_source_tensors + state_target_tensors
        if not state_related_tensors:
            self._pending_metrics = None
            self._pending_projection = None
            return 0

        output_tensors = _collect_tensors(out)
        if func is aten.copy_.default and state_target_tensors:
            output_tensors = state_target_tensors
        out_numel = _numel_tree(out)
        non_state_tensors = [
            x for x in tensors_in if _storage_key(x) not in state_tensor_keys
        ]
        sparse_driver_tensors = [
            x
            for x in non_state_tensors
            if self.enable_sparse_memory_estimation
            and is_sparse_access_tensor(
                x, zero_ratio_threshold=self.zero_ratio_threshold
            )
        ]
        sparse_driver_count = max(
            (active_element_count(x) for x in sparse_driver_tensors),
            default=0,
        )
        sparse_state_access = bool(sparse_driver_tensors)
        state_buffer_bytes = max(
            (dense_bytes(x) for x in state_related_tensors),
            default=0,
        )
        if func is aten.copy_.default and state_target_tensors:
            state_reads = sum(dense_bytes(x) for x in state_source_tensors)
            out_bytes = sum(dense_bytes(x) for x in state_target_tensors)
        elif sparse_state_access:
            state_reads = sum(
                min(sparse_driver_count, int(x.numel())) * int(x.element_size())
                for x in state_source_tensors
            )
            out_bytes = sum(
                min(sparse_driver_count, int(x.numel())) * int(x.element_size())
                for x in output_tensors
            )
        else:
            out_bytes = _bytes_tree(out)
            state_reads = sum(dense_bytes(x) for x in state_source_tensors)
        metrics = {
            "state_reads": state_reads,
            "state_writes": 0,
            "state_adds": 0,
            "state_muls": 0,
            "state_comps": 0,
            "state_nonlinear_ops": 0,
            "state_reset_ops": 0,
            "state_select_ops": 0,
            "spike_triggered_ops": 0,
            "timestep_dense_ops": 0,
        }

        writes_state = False
        if func is aten.addcmul.default:
            metrics["state_adds"] += out_numel
            metrics["state_muls"] += out_numel * (
                1 if kwargs.get("value", 1) == 1 else 2
            )
            writes_state = True
        elif func in _ADD_OPS:
            metrics["state_adds"] += out_numel
            writes_state = True
        elif func in _MUL_OPS:
            metrics["state_muls"] += out_numel
            writes_state = True
        elif func in _COMP_OPS:
            metrics["state_comps"] += out_numel
        elif func in _NONLINEAR_OPS:
            metrics["state_nonlinear_ops"] += out_numel
            writes_state = func in _INPLACE_NONLINEAR_OPS
        elif func in _SELECT_OPS:
            metrics["state_select_ops"] += out_numel
            writes_state = True
        elif func in _STATE_COPY_OPS:
            writes_state = True

        if writes_state and output_tensors:
            metrics["state_writes"] += out_bytes
            self._functional_state_refs.extend(
                weakref.ref(tensor) for tensor in output_tensors
            )
            has_spike_gate = sparse_state_access
            if has_spike_gate:
                metrics["state_reset_ops"] += out_numel
                metrics["spike_triggered_ops"] += out_numel
            else:
                metrics["timestep_dense_ops"] += out_numel

        if not any(metrics.values()):
            self._pending_metrics = None
            self._pending_projection = None
            return 0

        return self._store_breakdown(metrics, state_buffer_bytes=state_buffer_bytes)

    def _store_breakdown(
        self, metrics: dict[str, int], *, state_buffer_bytes: int = 0
    ) -> int:
        projection = {
            "read_potential": metrics.get("state_reads", 0),
            "write_potential": metrics.get("state_writes", 0),
            "state_mac_like": metrics.get("state_muls", 0),
            "potential_buffer_bytes": state_buffer_bytes,
            "state_acc_like": metrics.get("state_adds", 0)
            + metrics.get("state_comps", 0)
            + metrics.get("state_nonlinear_ops", 0)
            + metrics.get("state_select_ops", 0),
        }
        self._pending_metrics = metrics
        self._pending_projection = projection
        return sum(metrics.values())

    def record(self, scope, func, value):
        super().record(scope, func, value)
        if self._pending_metrics is not None:
            for key, item in self._pending_metrics.items():
                self.metric_records[scope][key] += int(item)
        if self._pending_projection is not None:
            for key, item in self._pending_projection.items():
                if key == "potential_buffer_bytes":
                    self.projection_records[scope][key] = max(
                        self.projection_records[scope][key], int(item)
                    )
                else:
                    self.projection_records[scope][key] += int(item)

    def finalize_record(self):
        self._pending_metrics = None
        self._pending_projection = None

    def get_metric_counts(self) -> dict[str, dict[str, int]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_metric_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_metric_counts-en>`

        ----

        .. _NeuronStateCounter.get_metric_counts-cn:

        * **中文**

        :return: 按 scope 聚合的细粒度状态统计
        :rtype: dict[str, dict[str, int]]

        ----

        .. _NeuronStateCounter.get_metric_counts-en:

        * **English**

        :return: fine-grained state metrics aggregated by scope
        :rtype: dict[str, dict[str, int]]
        """
        return {scope: dict(items) for scope, items in self.metric_records.items()}

    def get_projection_counts(self) -> dict[str, dict[str, int]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_projection_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_projection_counts-en>`

        ----

        .. _NeuronStateCounter.get_projection_counts-cn:

        * **中文**

        :return: 按 scope 聚合的状态投影统计
        :rtype: dict[str, dict[str, int]]

        ----

        .. _NeuronStateCounter.get_projection_counts-en:

        * **English**

        :return: projected state statistics aggregated by scope
        :rtype: dict[str, dict[str, int]]
        """
        return {scope: dict(items) for scope, items in self.projection_records.items()}

    def get_extra_counts(self) -> dict[str, dict[str, int]]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuronStateCounter.get_extra_counts-cn>` |
        :ref:`English <NeuronStateCounter.get_extra_counts-en>`

        ----

        .. _NeuronStateCounter.get_extra_counts-cn:

        * **中文**

        :return: 返回与 :meth:`get_projection_counts` 相同的结果
        :rtype: dict[str, dict[str, int]]

        ----

        .. _NeuronStateCounter.get_extra_counts-en:

        * **English**

        :return: returns the same result as :meth:`get_projection_counts`
        :rtype: dict[str, dict[str, int]]
        """
        return self.get_projection_counts()

    def reset(self):
        super().reset()
        self.metric_records = defaultdict(lambda: defaultdict(int))
        self.projection_records = defaultdict(lambda: defaultdict(int))
        self.warnings = []
        self._warned_modules = set()
        self._pending_metrics = None
        self._pending_projection = None
        self._functional_state_refs = []
