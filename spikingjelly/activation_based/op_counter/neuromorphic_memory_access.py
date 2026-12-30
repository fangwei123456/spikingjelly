from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..neuron.base_node import BaseNode
from ._aten import (
    _BIAS_ADD_OPS,
    _CONVOLUTION_OPS,
    _FORWARD_PROJECTIONS,
    _SIGNAL_OPS,
    _is_identity,
    _LinearContext,
)
from ._projection import _Projection
from ._sparse_memory import dense_bytes
from .base import DispatchCounterMode, ModuleCounter

__all__ = ["NeuromorphicMemoryAccessCounter"]


_MEMORY_METRICS = (
    "weight_read_bytes",
    "bias_read_bytes",
    "neuron_state_read_bytes",
    "neuron_state_write_bytes",
)


@dataclass
class _StateCall:
    scopes: set[str]
    steps: int
    op: Any = None
    tensor_bytes: tuple[int, ...] | None = None


def _state_updates(events):
    # A snapshot taken inside forward must keep unfinished ATen events.
    pending = []
    for call in events:
        if call.tensor_bytes is None:
            pending.append(call)
        elif call.tensor_bytes:
            size = call.steps * sum(call.tensor_bytes)
            counts = {"neuron_state_read_bytes": size, "neuron_state_write_bytes": size}
            for scope in call.scopes:
                yield scope, call.op, counts
    events[:] = pending


def _parameter_reads(linear, func, args, kwargs, out):
    bias = linear.observe(func, args, out)
    if func in _FORWARD_PROJECTIONS:
        projection = _Projection(func, args, kwargs, out)
        return projection, projection.reads(linear)
    if bias is not None:
        return None, {"bias_read_bytes": out.numel() * bias.element_size()}
    return None, {}


class _MemoryMode(DispatchCounterMode):
    def __init__(self, counter, *, strict=False):
        super().__init__([counter], strict)
        self.counter = counter
        self._active_states: list[tuple[BaseNode, _StateCall | None]] = []

    @contextmanager
    def profile(self, model, *, bound_only=True):
        self._modules = set(model.modules()) if bound_only else None
        self.module_tracker._get_mod_name(model)
        with self, self.counter._linear, ExitStack() as stack:
            for module in model.modules():
                if isinstance(module, BaseNode):
                    stack.enter_context(
                        module.register_forward_pre_hook(
                            self._enter_state, with_kwargs=True
                        )
                    )
                    stack.enter_context(
                        module.register_forward_hook(self._exit_state, always_call=True)
                    )
            try:
                yield self
            finally:
                self.counter._resolve_state_events()

    def _enter_state(self, module, args, kwargs):
        if self.module_tracker.is_bw or self._is_ignored(
            self.counter, self.module_tracker.active_modules
        ):
            self._active_states.append((module, None))
            return
        x = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        call = _StateCall(
            self.module_tracker.parents.copy(),
            x.shape[0] if module.step_mode == "m" else 1,
        )
        self._active_states.append((module, call))

    def _exit_state(self, module, args, out):
        if not self._active_states or self._active_states[-1][0] is not module:
            return
        _, call = self._active_states.pop()
        if call is None:
            return
        if out is None:
            call.tensor_bytes = ()
            self._missing(
                type(module).__name__, "interrupted state update", call.scopes
            )
            return
        call.tensor_bytes = tuple(
            dense_bytes(t) for t in module.memories() if torch.is_tensor(t)
        )
        if call.tensor_bytes and call.op is None:
            self._missing(
                type(module).__name__,
                "state memory: no observable operation",
                call.scopes,
            )

    def _missing(self, op, reason, scopes=None):
        name = str(op)
        skipped = self._unsupported[self.counter]
        skipped[name] = skipped.get(name, 0) + 1
        if self.strict:
            raise NotImplementedError(f"{name}: missing {reason}")

    def _record_counts(self, func, args, kwargs, out):
        if (
            func in _SIGNAL_OPS
            or _is_identity(func, args, out)
            or self.module_tracker.is_bw
        ):
            return
        active = self.module_tracker.active_modules
        if self._modules is not None and self._modules.isdisjoint(active):
            return
        if self._is_ignored(self.counter, active, func, args):
            return
        if self._active_states:
            _, call = self._active_states[-1]
            if call is not None and call.op is None:
                call.op = func
                self.counter._state_events.append(call)

        counts = self._observe(func, args, kwargs, out)
        if func in _FORWARD_PROJECTIONS and "weight_read_bytes" not in counts:
            reason = (
                "transposed convolution"
                if func in _CONVOLUTION_OPS
                else "operand roles are not established"
            )
            self._missing(func, f"parameter memory: {reason}")
        elif (
            func in _BIAS_ADD_OPS
            and self.counter._linear.bias is not None
            and "bias_read_bytes" not in counts
        ):
            self._missing(func, "parameter memory: unresolved linear bias")

    def _observe(self, func, args, kwargs, out):
        _, counts = _parameter_reads(self.counter._linear, func, args, kwargs, out)
        if counts:
            for scope in self.module_tracker.parents:
                self.counter._record_bytes(scope, counts)
        return counts


class NeuromorphicMemoryAccessCounter(ModuleCounter[int]):
    def __init__(
        self,
        *,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ):
        r"""
        .. rubric:: API Language

        :ref:`中文 <NeuromorphicMemoryAccessCounter-cn>` |
        :ref:`English <NeuromorphicMemoryAccessCounter-en>`

        ----

        .. _NeuromorphicMemoryAccessCounter-cn:

        * **中文**

        用 ``ModuleCounterMode`` 绑定模型。前向传播时，按 ATen 算子统计线性层和卷积层
        读取的权重与偏置，包括函数式调用和 OTTT、DPET 的训练路径。无法确定权重时，
        计数器记录该操作，严格模式下抛出 ``NotImplementedError``。

        二元输入按脉冲触发的连接计算权重读取量，其他输入按全部连接计算。
        :class:`BaseNode` 注册的状态张量每步读取和写回各一次。字节数取决于运行时
        数据类型。输入电流、输出脉冲、FIFO、路由、寻址、中间张量和缓存流量不计入。

        子类在 ``rules`` 中注册的模块回调仍会执行。访存总量只包含上述四类字节数。

        :param extra_ignore_modules: 额外忽略的模块类型。默认 ``None``，不额外忽略模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _NeuromorphicMemoryAccessCounter-en:

        * **English**

        Bind a model with ``ModuleCounterMode``. Forward ATen operations determine
        weight and bias reads for linear and convolutional projections, including
        functional calls and OTTT and DPET training paths. If the weight cannot
        be identified, the counter records an unsupported operation or raises
        ``NotImplementedError`` in strict mode.

        Binary inputs read weights along active connections. Other inputs use all
        connections. Each tensor state registered by :class:`BaseNode` incurs one
        read and write per step. Runtime dtype determines bytes. The count excludes
        input currents, output spikes, FIFOs, routing, addressing, intermediate
        tensors and cache traffic.

        Subclasses can register callbacks in ``rules``. Only the four byte metrics
        above contribute to the memory total.

        :param extra_ignore_modules: Additional module types to exclude.
            The default ``None`` excludes no additional modules.
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]
        """
        super().__init__()
        self.ignore_modules.extend(extra_ignore_modules or [])
        self._state_events: list[_StateCall] = []
        self._linear = _LinearContext()

    @contextmanager
    def _dispatch_context(self, model, strict, unsupported):
        mode = _MemoryMode(self, strict=strict)
        with mode.profile(model):
            mode._unsupported[self] = unsupported
            yield

    def _record_bytes(self, scope, counts):
        for key, amount in counts.items():
            self.records[scope][key] += amount

    def _resolve_state_events(self):
        for scope, _, counts in _state_updates(self._state_events):
            self._record_bytes(scope, counts)

    def reset(self) -> None:
        r"""重置全部计数。Reset all counts."""
        super().reset()
        self._state_events.clear()

    def get_counts(self) -> dict[str, dict[str, int]]:
        r"""
        返回按模块作用域聚合的访存字节数。

        Return memory-access bytes aggregated by module scope.

        :return: 每个作用域的四类访存字节数 / Four byte-count metrics per scope
        :rtype: dict[str, dict[str, int]]
        """
        self._resolve_state_events()
        return {
            scope: {metric: values.get(metric, 0) for metric in _MEMORY_METRICS}
            for scope, values in self.records.items()
        }

    def get_total(self) -> int:
        r"""
        返回全局访存字节总数。Return the global total memory-access bytes.

        :return: 全局访存字节总数 / Global total bytes
        :rtype: int
        """
        self._resolve_state_events()
        # Explicit module rules may record other units. Only byte metrics belong here.
        totals = self.records.get("Global", {})
        return sum(totals.get(key, 0) for key in _MEMORY_METRICS)
