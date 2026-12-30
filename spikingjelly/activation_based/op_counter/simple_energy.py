from __future__ import annotations

import copy
import math
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from spikingjelly.logger import logger

from ..neuron.base_node import BaseNode
from .ac import ACCounter
from .base import (
    _CONVOLUTION_OPS,
    _MATRIX_OPS,
    _PROJECTION_OPS,
    DispatchCounterMode,
    EnergyModelInfo,
    call_model,
    is_binary_tensor,
)
from .mac import MACCounter
from .neuromorphic_memory_access import (
    NeuromorphicMemoryAccessCounter,
    _linear_weight_uses,
    _spike_conv_weight_uses_from_tensors,
)
from .synop import SynOpCounter


__all__ = [
    "SimpleEnergyCostConfig",
    "SimpleEnergyConfig",
    "SimpleEnergyProfiler",
    "SimpleEnergyReport",
    "estimate_simple_energy",
]

_SIMPLE_MODEL_INFO = EnergyModelInfo(
    model_id="simple_horowitz_step_composite_v1",
    fidelity="spikingjelly-defined",
    source_urls=(
        "https://doi.org/10.1109/ISSCC.2014.6757323",
        "https://openreview.net/pdf?id=SzwU2XrXIS",
    ),
    technology_nm=45,
    precision="configurable comparison regime; runtime bytes use observed dtype",
    scope="runtime MAC/AC plus SpikingJelly logical parameter and neuron-state traffic",
)


aten = torch.ops.aten

# Exclude only known layout, allocation, padding and signal movement operations.
_EXCLUDED_ATEN = {
    aten._unsafe_view.default,
    aten.alias.default,
    aten.as_strided.default,
    aten.as_strided_.default,
    aten.cat.default,
    aten.chunk.default,
    aten.clone.default,
    aten.constant_pad_nd.default,
    aten.contiguous.default,
    aten.detach.default,
    aten.empty.memory_format,
    aten.empty_like.default,
    aten.empty_strided.default,
    aten.expand.default,
    aten.expand_as.default,
    aten.flatten.using_ints,
    aten.full.default,
    aten.full_like.default,
    aten.lift_fresh.default,
    aten.movedim.int,
    aten.movedim.intlist,
    aten.narrow.default,
    aten.new_empty.default,
    aten.new_empty_strided.default,
    aten.new_ones.default,
    aten.new_zeros.default,
    aten.ones.default,
    aten.ones_like.default,
    aten.permute.default,
    aten.ravel.default,
    aten.reflection_pad1d.default,
    aten.reflection_pad2d.default,
    aten.reflection_pad3d.default,
    aten.replication_pad1d.default,
    aten.replication_pad2d.default,
    aten.replication_pad3d.default,
    aten.reshape.default,
    aten.reshape_as.default,
    aten.select.int,
    aten.slice.Tensor,
    aten.split.Tensor,
    aten.split_with_sizes.default,
    aten.squeeze.default,
    aten.squeeze.dim,
    aten.squeeze.dims,
    aten.squeeze_.default,
    aten.squeeze_.dim,
    aten.squeeze_.dims,
    aten.stack.default,
    aten.swapaxes.default,
    aten.swapdims.default,
    aten.t.default,
    aten.t_.default,
    aten.transpose.int,
    aten.transpose_.default,
    aten.unbind.int,
    aten.unflatten.int,
    aten.unfold.default,
    aten.unsqueeze.default,
    aten.unsqueeze_.default,
    aten.view.default,
    aten.view.dtype,
    aten.view_as.default,
    aten.zeros.default,
    aten.zeros_like.default,
}


class _LinearContext(TorchFunctionMode):
    # None outside F.linear, otherwise whether this call supplies a bias.
    has_bias: bool | None = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.linear:
            return func(*args, **kwargs)
        previous = self.has_bias
        self.has_bias = (args[2] if len(args) > 2 else kwargs.get("bias")) is not None
        try:
            return func(*args, **kwargs)
        finally:
            self.has_bias = previous


@dataclass
class _StateCall:
    scopes: set[str]
    steps: int
    op: Any = None
    tensors: tuple[tuple[int, int], ...] | None = None


class _SimpleDispatchMode(DispatchCounterMode):
    def __init__(self, profiler):
        super().__init__(
            [profiler.mac_counter, profiler.ac_counter, profiler.synop_counter]
        )
        self.profiler = profiler
        self.memory = profiler.memory_counter
        self.linear = _LinearContext()
        self._active_states: dict[BaseNode, _StateCall] = {}

    def _missing(self, op, reason, scopes=None):
        if scopes is None:
            scopes = self.module_tracker.parents
        scope = max(scopes, key=lambda s: (s != "Global", s.count("."), len(s), s))
        self.profiler._issues[(scope, str(op), reason)] += 1

    def _mark_execution(self, module, args, out):
        if out is None and sys.exception() is not None:
            self._missing(type(module).__name__, "interrupted model call")
        else:
            self.profiler._seen_execution = True

    def _enter_state(self, module, args, kwargs):
        if self._is_ignored(self.memory, self.module_tracker.active_modules):
            return
        x = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        steps = x.shape[0] if module.step_mode == "m" else 1
        self._active_states[module] = _StateCall(
            self.module_tracker.parents.copy(), steps
        )

    def _exit_state(self, module, args, out):
        call = self._active_states.pop(module, None)
        if call is None:
            return
        if out is None and sys.exception() is not None:
            call.tensors = ()
            self._missing(
                type(module).__name__, "interrupted state update", call.scopes
            )
            return
        call.tensors = tuple(
            (t.numel(), t.element_size())
            for t in module.memories()
            if torch.is_tensor(t)
        )
        if call.tensors and call.op is None:
            self._missing(
                type(module).__name__,
                "state memory: no observable operation",
                call.scopes,
            )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        try:
            out = func(*args, **kwargs)
            # An enclosing dispatch counter must see the model, not our probes.
            with torch._C._ExcludeDispatchKeyGuard(
                torch._C.DispatchKeySet(torch._C.DispatchKey.Python)
            ):
                self._observe(func, args, kwargs, out)
            return out
        except Exception:
            self._missing(func, "interrupted operation")
            raise

    def _observe(self, func, args, kwargs, out):
        self.profiler._seen_execution = True
        in_linear = self.linear.has_bias is not None
        if self._is_ignored(
            self.memory,
            self.module_tracker.active_modules,
            projection=in_linear or func in _PROJECTION_OPS,
        ):
            return
        for call in self._active_states.values():
            if call.op is None:
                call.op = func
                self.profiler._state_events.append(call)

        if func in _EXCLUDED_ATEN:
            return
        mac, ac = self.profiler.mac_counter, self.profiler.ac_counter
        if mac.has_rule(func) or ac.has_rule(func):
            self._record_counts(func, args, kwargs, out)
            if kwargs.get("alpha", 1) != 1 or kwargs.get("beta", 1) not in (0, 1):
                self._missing(func, "compute: unsupported alpha/beta")
        elif func in (aten.copy_.default, aten._to_copy.default):
            self._missing(func, "copy or precision conversion")
        else:
            self._missing(func, "compute")

        if func in _CONVOLUTION_OPS:
            x, weight = args[:2]
            bias = args[2] if len(args) > 2 else None
            if func is aten.convolution.default:
                stride, padding, dilation, transposed, _, groups = args[3:9]
                if transposed:
                    self._missing(func, "parameter memory: transposed convolution")
                    return
            else:
                stride = args[3] if len(args) > 3 else 1
                padding = args[4] if len(args) > 4 else 0
                dilation = args[5] if len(args) > 5 else 1
                groups = args[6] if len(args) > 6 else 1
            if is_binary_tensor(x):
                uses = _spike_conv_weight_uses_from_tensors(
                    x, weight, stride, padding, dilation, groups
                )
            else:
                uses = out.numel() * math.prod(weight.shape[1:])
        elif func in _MATRIX_OPS:
            if func is aten.linear.default:
                x, weight = args[:2]
                bias = args[2] if len(args) > 2 else None
                fanout = weight.shape[0] if weight.ndim == 2 else 1
            elif in_linear:
                if func in (aten.addmm.default, aten.baddbmm.default):
                    bias, x, weight = args[:3]
                else:
                    x, weight = args[:2]
                    bias = None
                fanout = weight.shape[-1] if weight.ndim > 1 else 1
            else:
                self._missing(
                    func, "parameter memory: operand roles are not established"
                )
                return
            uses = _linear_weight_uses(x, out, fanout)
        elif self.linear.has_bias and func in (aten.add.Tensor, aten.add_.Tensor):
            # Non-contiguous inputs can lower to mm followed by a separate bias add.
            weight, bias, uses = None, args[1], 0
        else:
            if func is aten.native_batch_norm.default:
                if any(t is not None for t in args[1:3]):
                    self._missing(func, "parameter memory")
                if any(t is not None for t in args[3:5]):
                    self._missing(func, "persistent buffer memory")
            elif func is aten.embedding.default or any(
                isinstance(t, nn.Parameter) for t in args
            ):
                self._missing(func, "parameter memory")
            return
        value = self.memory._parameter_reads(weight, bias, out, uses)
        self.profiler._record_memory(self.module_tracker.parents, func, value)


@dataclass
class SimpleEnergyCostConfig:
    r"""
    .. rubric:: API Language

    :ref:`中文 <SimpleEnergyCostConfig-cn>` |
    :ref:`English <SimpleEnergyCostConfig-en>`

    ----

    .. _SimpleEnergyCostConfig-cn:

    * **中文**

    基于运行时 MAC、AC 和神经形态逻辑访存量的简单能耗模型成本配置。

    默认值采用 SNN 文献中常见的 Horowitz 2014 口径：45nm、32-bit 浮点
    ``E_MAC = 4.6 pJ``，``E_AC = 0.9 pJ``。默认访存成本为
    ``24.96 pJ/byte``，对应 STEP 所引用的 ``3.12 pJ/bit``。

    这是一个基于真实运行时计数的归一化模型。访存计数包括实际使用的权重、
    bias 读取，以及持久神经元状态每时间步的一次读取和一次写回；模型不会
    根据运行时 ``dtype`` 自动改变单位能耗，但字节数会随实际 dtype 改变。

    ----

    .. _SimpleEnergyCostConfig-en:

    * **English**

    Cost configuration for the simple runtime MAC/AC/neuromorphic-memory model.

    Defaults follow the widely used Horowitz 2014 reference costs for 45nm,
    32-bit floating-point arithmetic: ``E_MAC = 4.6 pJ`` and
    ``E_AC = 0.9 pJ``. The default memory cost is ``24.96 pJ/byte``,
    corresponding to the ``3.12 pJ/bit`` reference used by STEP.

    This is a normalized runtime model. Memory traffic consists of reads for
    weights and biases that are actually used, plus one read and one write per
    timestep for persistent neuron states. The cost per byte is not inferred
    from runtime ``dtype``; the measured byte count already reflects it.
    """

    e_mac_pj: float = 4.6
    e_ac_pj: float = 0.9
    e_memory_pj_per_byte: float = 24.96

    def __post_init__(self) -> None:
        for name in ("e_mac_pj", "e_ac_pj", "e_memory_pj_per_byte"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")

    @classmethod
    def fp32(cls) -> "SimpleEnergyCostConfig":
        r"""
        Return the Horowitz 2014 45nm FP32 preset.
        """
        return cls(e_mac_pj=4.6, e_ac_pj=0.9, e_memory_pj_per_byte=24.96)

    @classmethod
    def fp16(cls) -> "SimpleEnergyCostConfig":
        r"""
        Return the Horowitz 2014 45nm FP16 preset.

        Uses ``FMult16 = 1.1 pJ`` and ``FAdd16 = 0.4 pJ``, so
        ``E_MAC = 1.5 pJ`` and ``E_AC = 0.4 pJ``.
        """
        return cls(e_mac_pj=1.5, e_ac_pj=0.4, e_memory_pj_per_byte=24.96)

    @classmethod
    def int8(cls) -> "SimpleEnergyCostConfig":
        r"""
        Return the Horowitz 2014 45nm INT8 preset.

        Uses ``Mult8 = 0.2 pJ`` and ``Add8 = 0.03 pJ``, so
        ``E_MAC = 0.23 pJ`` and ``E_AC = 0.03 pJ``.
        """
        return cls(e_mac_pj=0.23, e_ac_pj=0.03, e_memory_pj_per_byte=24.96)


@dataclass
class SimpleEnergyConfig:
    r"""
    .. rubric:: API Language

    :ref:`中文 <SimpleEnergyConfig-cn>` |
    :ref:`English <SimpleEnergyConfig-en>`

    ----

    .. _SimpleEnergyConfig-cn:

    * **中文**

    Simple Energy 检查每个可见算子的计算和访存成本。若存在缺项，
    默认返回已统计的能耗，并在 ``report.warnings`` 中列出缺项。

    :param strict: 默认 ``False``，返回部分估计并告警；``True`` 时
        ``get_report()`` 对未覆盖或中断的执行抛出 ``RuntimeError``。
    :type strict: bool
    :param cost_config: MAC、AC 和每字节访存的单位成本，默认使用
        ``SimpleEnergyCostConfig.fp32()``。单价为零时仍会检查缺项。
    :type cost_config: SimpleEnergyCostConfig
    :param extra_ignore_modules: 默认 ``None``；按实际执行上下文忽略额外模块子树。
    :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

    ----

    .. _SimpleEnergyConfig-en:

    * **English**

    Simple Energy checks compute and memory costs for each visible operation.
    By default it returns the costs it can estimate and lists omissions in
    ``report.warnings``.

    :param strict: Defaults to ``False``, returning partial estimates with warnings.
        If ``True``, ``get_report()`` raises ``RuntimeError`` for uncovered or
        interrupted execution.
    :type strict: bool
    :param cost_config: Costs per MAC, AC and byte of logical memory traffic.
        Defaults to ``SimpleEnergyCostConfig.fp32()``. Coverage checks still
        apply when a unit cost is zero.
    :type cost_config: SimpleEnergyCostConfig
    :param extra_ignore_modules: Additional module subtrees ignored according to
        executed context; defaults to ``None``.
    :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]
    """

    strict: bool = False
    cost_config: SimpleEnergyCostConfig = field(default_factory=SimpleEnergyCostConfig)
    extra_ignore_modules: list[type[nn.Module]] | None = None


@dataclass
class SimpleEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <SimpleEnergyReport-cn>` |
    :ref:`English <SimpleEnergyReport-en>`

    ----

    .. _SimpleEnergyReport-cn:

    * **中文**

    Simple Energy 运行时能耗报告。

    主结果 ``energy_total_pj`` 由 MAC、AC、参数读取和持久神经元状态读写组成。
    访存计数表示简单神经形态推理假设下的逻辑访问，不表示宿主 GPU 的
    cache load/store 次数。

    ``SynOps`` 作为 AC 中脉冲突触操作的辅助统计返回，但不参与主能耗计算。

    该估计器面向“统一比较口径”，而不是对真实 kernel、混合精度累加路径或
    特定硬件微架构做精确建模。

    :param energy_total_pj: 总能耗，单位为 pJ
    :type energy_total_pj: float
    :param energy_compute_pj: MAC 与 AC 的计算能耗，单位为 pJ
    :type energy_compute_pj: float
    :param energy_mac_pj: MAC 能耗，单位为 pJ
    :type energy_mac_pj: float
    :param energy_ac_pj: AC 能耗，单位为 pJ
    :type energy_ac_pj: float
    :param energy_memory_pj: 参数和神经元状态访存能耗，单位为 pJ
    :type energy_memory_pj: float
    :param breakdown_pj: 分项能耗
    :type breakdown_pj: dict[str, float]
    :param counts: 运行时操作数和逻辑访存字节数
    :type counts: dict[str, int]
    :param warnings: 未覆盖事件、缺失分量或中断执行的告警
    :type warnings: list[str]
    :param model_info: 模型来源与适用范围
    :type model_info: EnergyModelInfo
    :param config: 生成本报告的配置副本
    :type config: SimpleEnergyConfig

    ----

    .. _SimpleEnergyReport-en:

    * **English**

    Report for the Simple Energy runtime model.

    The primary result ``energy_total_pj`` consists of MAC energy, AC energy,
    parameter reads, and persistent neuron-state reads and writes. The memory
    counts describe logical neuromorphic accesses rather than host-GPU cache
    loads and stores.

    ``SynOps`` is returned as an auxiliary diagnostic for the AC count and does
    not contribute a second time to the primary energy estimate.

    The estimator is intended as a normalized comparison regime rather than an
    exact model of real kernels, mixed-precision accumulation paths, or a
    specific hardware microarchitecture.

    :param energy_total_pj: Total energy in pJ
    :type energy_total_pj: float
    :param energy_compute_pj: MAC and AC compute energy in pJ
    :type energy_compute_pj: float
    :param energy_mac_pj: MAC energy in pJ
    :type energy_mac_pj: float
    :param energy_ac_pj: AC energy in pJ
    :type energy_ac_pj: float
    :param energy_memory_pj: Parameter and neuron-state memory energy in pJ
    :type energy_memory_pj: float
    :param breakdown_pj: Component energy breakdown
    :type breakdown_pj: dict[str, float]
    :param counts: Runtime operation counts and logical memory bytes
    :type counts: dict[str, int]
    :param warnings: Warnings for uncovered events, missing components or interrupted execution
    :type warnings: list[str]
    :param model_info: Model provenance and applicability
    :type model_info: EnergyModelInfo
    :param config: Copy of the configuration used for this report
    :type config: SimpleEnergyConfig
    """

    energy_total_pj: float
    energy_compute_pj: float
    energy_mac_pj: float
    energy_ac_pj: float
    energy_memory_pj: float
    breakdown_pj: dict[str, float]
    counts: dict[str, int]
    warnings: list[str]
    model_info: EnergyModelInfo
    config: SimpleEnergyConfig


class SimpleEnergyProfiler:
    def __init__(self, *, config: SimpleEnergyConfig | None = None) -> None:
        r"""
        .. rubric:: API Language

        :ref:`中文 <SimpleEnergyProfiler-cn>` |
        :ref:`English <SimpleEnergyProfiler-en>`

        ----

        .. _SimpleEnergyProfiler-cn:

        * **中文**

        Simple Energy 按 ATen 事件统计计算和访存。函数观察器标记线性投影的
        权重和偏置，模块钩子提供作用域、时间步和状态大小。

        先调用 ``bind_model(model)``，再在上下文内执行前向传播，退出后调用
        ``get_report()``。每次进入上下文会清空上次的计数和告警，模型状态由调用者管理。

        :param config: 能耗配置，若为 ``None`` 则使用默认配置
        :type config: SimpleEnergyConfig | None

        ----

        .. _SimpleEnergyProfiler-en:

        * **English**

        Simple Energy counts compute and memory from ATen events. Function mode
        identifies linear weights and biases. Module hooks supply scopes, step
        counts and state sizes.

        Call ``bind_model(model)``, run the forward pass in the context, then call
        ``get_report()``. Each entry clears previous counts and warnings. The
        caller manages model state.

        :param config: Energy configuration. If ``None``, uses the default configuration
        :type config: SimpleEnergyConfig | None
        """
        self.config = copy.deepcopy(config or SimpleEnergyConfig())
        ignore_modules = list(self.config.extra_ignore_modules or [])
        self.mac_counter = MACCounter(extra_ignore_modules=ignore_modules)
        self.ac_counter = ACCounter(extra_ignore_modules=ignore_modules)
        self.synop_counter = SynOpCounter(extra_ignore_modules=ignore_modules)
        self.memory_counter = NeuromorphicMemoryAccessCounter(
            extra_ignore_modules=ignore_modules
        )
        self._issues: Counter[tuple[str, str, str]] = Counter()
        self._state_events: list[_StateCall] = []
        self._seen_execution = False
        self._contexts: ExitStack | None = None
        self._model: nn.Module | None = None
        self._summary_logged = False

    def bind_model(self, model: nn.Module) -> None:
        r"""
        **API Language** - :ref:`中文 <SimpleEnergyProfiler.bind_model-cn>` |
        :ref:`English <SimpleEnergyProfiler.bind_model-en>`

        ----

        .. _SimpleEnergyProfiler.bind_model-cn:

        * **中文**

        在进入上下文前绑定模型。分析器在进入时安装钩子，退出时移除。

        :param model: 待统计的模型。
        :type model: torch.nn.Module
        :raises RuntimeError: 在分析过程中调用本方法。

        ----

        .. _SimpleEnergyProfiler.bind_model-en:

        * **English**

        Bind the model before entering the context. The profiler installs hooks
        on entry and removes them on exit.

        :param model: Model to profile.
        :type model: torch.nn.Module
        :raises RuntimeError: Called while profiling.
        """
        if self._contexts is not None:
            raise RuntimeError(
                "SimpleEnergyProfiler.bind_model() cannot run while profiling."
            )
        self._model = model

    def __enter__(self):
        if self._model is None:
            raise RuntimeError(
                "SimpleEnergyProfiler.bind_model() must be called before entering."
            )
        if self._contexts is not None:
            raise RuntimeError("SimpleEnergyProfiler is already active.")
        for counter in (
            self.mac_counter,
            self.ac_counter,
            self.synop_counter,
            self.memory_counter,
        ):
            counter.reset()
        self._issues.clear()
        self._state_events.clear()
        self._seen_execution = False
        self._summary_logged = False
        with ExitStack() as stack:
            mode = stack.enter_context(_SimpleDispatchMode(self))
            stack.enter_context(mode.linear)
            stack.enter_context(
                self._model.register_forward_hook(
                    mode._mark_execution, always_call=True
                )
            )
            for module in self._model.modules():
                if isinstance(module, BaseNode):
                    stack.enter_context(
                        module.register_forward_pre_hook(
                            mode._enter_state, with_kwargs=True
                        )
                    )
                    stack.enter_context(
                        module.register_forward_hook(mode._exit_state, always_call=True)
                    )
            self._contexts = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            return self._contexts.__exit__(exc_type, exc, tb)
        finally:
            self._contexts = None
            self._resolve_state_events()
            if exc_type is not None:
                self._issues[("Global", "execution", "interrupted profile")] += 1

    def _record_memory(self, scopes, func, value):
        for scope in scopes:
            self.memory_counter.record(scope, func, value)
        self.memory_counter.finalize_record()

    def _resolve_state_events(self):
        # Lazy states only have their final shape and dtype after forward returns.
        pending = []
        for call in self._state_events:
            if call.tensors is None:
                pending.append(call)
            elif call.tensors:
                size = call.steps * sum(n * width for n, width in call.tensors)
                self._record_memory(
                    call.scopes, call.op, self.memory_counter._state_access(size)
                )
        self._state_events = pending

    def get_report(self) -> SimpleEnergyReport:
        r"""
        **API Language** - :ref:`中文 <SimpleEnergyProfiler.get_report-cn>` |
        :ref:`English <SimpleEnergyProfiler.get_report-en>`

        ----

        .. _SimpleEnergyProfiler.get_report-cn:

        * **中文**

        返回最近一次运行的 Simple Energy 报告。非严格模式的告警列出未覆盖的
        事件、作用域、分量和次数；明确排除的纯布局路径可以返回零能耗。

        :return: 计算、访存、计数、告警和来源信息
        :rtype: SimpleEnergyReport
        :raises RuntimeError: 严格模式下存在未覆盖分量、空执行或中断执行。

        ----

        .. _SimpleEnergyProfiler.get_report-en:

        * **English**

        Return the Simple Energy report for the latest run. Non-strict warnings
        identify uncovered events, scopes, components and call counts. Explicitly
        excluded layout-only paths can return zero energy.

        :return: Compute, memory, counts, warnings, and provenance
        :rtype: SimpleEnergyReport
        :raises RuntimeError: Strict mode encounters uncovered components, an empty
            execution or an interrupted execution.
        """
        self._resolve_state_events()
        mac = self.mac_counter.get_total()
        ac = self.ac_counter.get_total()
        synop = self.synop_counter.get_total()
        memory_scopes = self.memory_counter.get_counts()
        memory_counts = memory_scopes.get("Global", {})
        weight_read_bytes = memory_counts.get("weight_read_bytes", 0)
        bias_read_bytes = memory_counts.get("bias_read_bytes", 0)
        neuron_state_read_bytes = memory_counts.get("neuron_state_read_bytes", 0)
        neuron_state_write_bytes = memory_counts.get("neuron_state_write_bytes", 0)
        parameter_read_bytes = weight_read_bytes + bias_read_bytes
        neuron_state_access_bytes = neuron_state_read_bytes + neuron_state_write_bytes
        memory_access_bytes = parameter_read_bytes + neuron_state_access_bytes
        cost = self.config.cost_config

        warnings_list = [
            f"{scope}: {op}: missing {reason} (calls={count})."
            for (scope, op, reason), count in sorted(self._issues.items())
        ]
        matched_counter_rules = len(
            set(self.mac_counter.get_counts().get("Global", {}))
            | set(self.ac_counter.get_counts().get("Global", {}))
            | set(self.synop_counter.get_counts().get("Global", {}))
        )
        if not self._seen_execution:
            message = "SimpleEnergyProfiler did not observe any execution."
            warnings_list.append(message)
        if self.config.strict and warnings_list:
            raise RuntimeError(
                "SimpleEnergyProfiler incomplete report: " + " ".join(warnings_list)
            )

        energy_mac_pj = mac * cost.e_mac_pj
        energy_ac_pj = ac * cost.e_ac_pj
        energy_compute_pj = energy_mac_pj + energy_ac_pj
        energy_parameter_memory_pj = parameter_read_bytes * cost.e_memory_pj_per_byte
        energy_neuron_state_memory_pj = (
            neuron_state_access_bytes * cost.e_memory_pj_per_byte
        )
        energy_memory_pj = energy_parameter_memory_pj + energy_neuron_state_memory_pj
        total_pj = energy_compute_pj + energy_memory_pj

        report = SimpleEnergyReport(
            energy_total_pj=total_pj,
            energy_compute_pj=energy_compute_pj,
            energy_mac_pj=energy_mac_pj,
            energy_ac_pj=energy_ac_pj,
            energy_memory_pj=energy_memory_pj,
            breakdown_pj={
                "mac_pj": energy_mac_pj,
                "ac_pj": energy_ac_pj,
                "parameter_memory_pj": energy_parameter_memory_pj,
                "neuron_state_memory_pj": energy_neuron_state_memory_pj,
                "memory_pj": energy_memory_pj,
            },
            counts={
                "mac": mac,
                "ac": ac,
                "synop": synop,
                "weight_read_bytes": weight_read_bytes,
                "bias_read_bytes": bias_read_bytes,
                "neuron_state_read_bytes": neuron_state_read_bytes,
                "neuron_state_write_bytes": neuron_state_write_bytes,
                "memory_access_bytes": memory_access_bytes,
            },
            warnings=warnings_list,
            model_info=_SIMPLE_MODEL_INFO,
            config=copy.deepcopy(self.config),
        )
        if not self._summary_logged:
            logger.info(
                "Counting completed: counter={} total_operations={} memory_access_bytes={} matched_counter_rules={} warnings={}",
                type(self).__name__,
                mac + ac,
                memory_access_bytes,
                matched_counter_rules,
                len(warnings_list),
            )
            self._summary_logged = True
        return report

    def get_total(self) -> float:
        return self.get_report().energy_total_pj

    def get_counts(self) -> dict[str, int]:
        return self.get_report().counts


def estimate_simple_energy(
    model: nn.Module,
    inputs: Any,
    *,
    config: SimpleEnergyConfig | None = None,
) -> SimpleEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <estimate_simple_energy-cn>` |
    :ref:`English <estimate_simple_energy-en>`

    ----

    .. _estimate_simple_energy-cn:

    * **中文**

    在 ``torch.no_grad()`` 下运行一次前向传播，估计 MAC、AC、逻辑访存和总能耗。
    线性层与卷积层按实际执行次数读取参数，包括直接调用 ``F.linear`` 和
    ``F.conv1d/2d/3d``。默认报告在 ``warnings`` 中列出缺项。函数保留模型原有的
    训练或评估模式，前向产生的状态变化会保留。

    默认使用 Horowitz 2014 的 FP32 成本口径；若需要 FP16 或 INT8 比较，
    请显式传入对应 preset。

    :param model: 待统计模型
    :type model: torch.nn.Module
    :param inputs: 模型输入。tuple/list 展开为位置参数，dict 展开为关键字参数，
        其他值作为单个参数传入。张量的形状、类型和设备须符合模型要求。
    :type inputs: Any
    :param config: simple 能耗配置
    :type config: SimpleEnergyConfig | None
    :return: Simple Energy 运行时能耗报告
    :rtype: SimpleEnergyReport
    :raises RuntimeError: 严格模式发现未覆盖事件。

    ----

    .. _estimate_simple_energy-en:

    * **English**

    Run one forward pass under ``torch.no_grad()`` to estimate MAC, AC, logical
    memory traffic and total energy. Each linear or convolution call incurs
    parameter reads, including direct ``F.linear`` and ``F.conv1d/2d/3d`` calls.
    The default report lists gaps in ``warnings``. The model keeps its current
    training or evaluation mode and any state changes from the forward pass.

    The default comparison regime is Horowitz 2014 FP32. For FP16 or INT8
    comparisons, pass an explicit preset cost configuration.

    :param model: model to profile
    :type model: torch.nn.Module
    :param inputs: A tuple/list supplies positional arguments, a dict supplies
        keyword arguments and any other value is a single argument. Tensor
        shapes, dtypes and devices must match the model's requirements.
    :type inputs: Any
    :param config: simple energy configuration
    :type config: SimpleEnergyConfig | None
    :return: Runtime Simple Energy report
    :rtype: SimpleEnergyReport
    :raises RuntimeError: Strict mode finds uncovered events.
    """
    profiler = SimpleEnergyProfiler(config=config)
    profiler.bind_model(model)
    with profiler, torch.no_grad():
        _ = call_model(model, inputs)
    return profiler.get_report()
