from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from ..base import _observe_functional_forward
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
from .base import _NEURON_BASES, DispatchCounterMode, ModuleCounter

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


def _resolve_state_events(counter):
    # A snapshot taken inside forward must keep unfinished ATen events.
    pending = []
    for call in counter._state_events:
        if call.tensor_bytes is None:
            pending.append(call)
        elif call.tensor_bytes:
            size = call.steps * sum(call.tensor_bytes)
            counts = {"neuron_state_read_bytes": size, "neuron_state_write_bytes": size}
            for scope in call.scopes:
                counter.record(scope, call.op, counts)
    counter._state_events = pending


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
        self._active_states: list[tuple[nn.Module, _StateCall | None]] = []

    @contextmanager
    def profile(self, model, *, bound_only=True):
        self._modules = set(model.modules()) if bound_only else None
        self.module_tracker._get_mod_name(model)
        neurons = {m for m in model.modules() if isinstance(m, _NEURON_BASES)}

        def observe_state(module, inputs):
            if not self.module_tracker._on_profile_thread() or module not in neurons:
                return None
            nested = bool(self._active_states and self._active_states[-1][0] is module)
            if not nested:
                self._enter_state(module, inputs, {})
            call = self._active_states[-1][1]

            def finish(result):
                outputs, states = result if result is not None else (None, None)
                local = states[: len(module._memories)] if states is not None else None
                if nested:
                    if call is not None and local is not None:
                        call.tensor_bytes = tuple(
                            dense_bytes(t) for t in local if torch.is_tensor(t)
                        )
                    return
                self._exit_state(module, inputs, outputs, local)

            return finish

        with self, self.counter._linear, ExitStack() as stack:
            for module in neurons:
                stack.enter_context(
                    module.register_forward_pre_hook(
                        self._enter_state, with_kwargs=True
                    )
                )
                stack.enter_context(
                    module.register_forward_hook(self._exit_state, always_call=True)
                )
            if neurons:
                stack.enter_context(_observe_functional_forward(observe_state))
            try:
                yield self
            finally:
                _resolve_state_events(self.counter)

    def _enter_state(self, module, args, kwargs):
        if not self.module_tracker._on_profile_thread():
            return
        if self.module_tracker.is_bw or self.counter._is_ignored(
            self.module_tracker.active_modules
        ):
            self._active_states.append((module, None))
            return
        x = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        call = _StateCall(
            self.module_tracker.parents.copy(),
            x.shape[0] if module.step_mode == "m" else 1,
        )
        self._active_states.append((module, call))

    def _exit_state(self, module, args, out, states=None):
        if not self.module_tracker._on_profile_thread():
            return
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
        if call.tensor_bytes is None:
            state_values = module.memories() if states is None else states
            call.tensor_bytes = tuple(
                dense_bytes(t) for t in state_values if torch.is_tensor(t)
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
        if self.counter._is_ignored(active, func, args):
            return
        if self.counter._linear.track_bias_copy(func, args, out):
            return
        if self._active_states:
            _, call = self._active_states[-1]
            if call is not None and call.op is None:
                call.op = func
                self.counter._state_events.append(call)

        counts = self._observe(func, args, kwargs, out)
        if counts:
            for scope in self.module_tracker.parents:
                self.counter.record(scope, func, counts)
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
        return counts


class NeuromorphicMemoryAccessCounter(ModuleCounter[dict[str, int | float]]):
    metric_names = _MEMORY_METRICS

    def __init__(
        self,
        *,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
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
        ``BaseNode`` 和 ``SimpleBaseNode`` 注册的状态张量每步读取和写回各一次。
        字节数取决于运行时数据类型。输入电流、输出脉冲、FIFO、路由、寻址、
        中间张量和缓存流量不计入。

        ``get_total()`` 分别返回四项字节数。``get_counts()[scope][op]`` 返回
        该作用域内某个 ATen 算子的明细。子类注册的模块规则也须返回指标字典。
        只观察调用时返回 ``{}``，新增指标须在 ``metric_names`` 中声明。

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
        connections. Each tensor state registered by ``BaseNode`` or
        ``SimpleBaseNode`` incurs one read and write per step. Runtime dtype
        determines the byte count. The estimate excludes
        input currents, output spikes, FIFOs, routing, addressing, intermediate
        tensors and cache traffic.

        ``get_total()`` returns the four byte counts separately.
        ``get_counts()[scope][op]`` gives the counts for one ATen operator
        in a scope. Subclass module rules also return dictionaries. Return
        ``{}`` to observe a call or declare extra metrics in ``metric_names``.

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

    def _rule_key(self, event):
        # Only explicit module callbacks need the registered class as their key.
        return super()._rule_key(event) if isinstance(event, tuple) else event

    def reset(self) -> None:
        super().reset()
        self._state_events.clear()

    def get_counts(self) -> dict[str, dict[Any, dict[str, int | float]]]:
        _resolve_state_events(self)
        return super().get_counts()

    def get_total(self, scope: str = "Global") -> dict[str, int | float]:
        _resolve_state_events(self)
        return super().get_total(scope)
