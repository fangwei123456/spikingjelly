from __future__ import annotations

import copy
import math
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
import torch.nn as nn

from spikingjelly.logger import logger

from ._aten import (
    _ADD_SUB_OPS,
    _ALLOCATION_OPS,
    _BIAS_ADD_OPS,
    _FORWARD_PROJECTIONS,
    _PROJECTION_OPS,
    _LinearContext,
    _has_scaled_operands,
)
from .ac import _AC_RULES, _ac_element_wise
from .base import BaseCounter, EnergyModelInfo, _is_neuron_update, call_model
from .mac import _MAC_RULES
from .neuromorphic_memory_access import (
    _MEMORY_METRICS,
    _MemoryMode,
    _parameter_reads,
    _resolve_state_events,
)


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
        "https://doi.org/10.52202/085713-5334",
    ),
    technology_nm=45,
    precision="configurable comparison regime; runtime bytes use observed dtype",
    scope="SpikingJelly network MACs and ACs, parameter reads and neuron state traffic",
)


aten = torch.ops.aten

_POINTWISE_ACCUMULATIONS = {op.overloadpacket for op in _ADD_SUB_OPS} | {
    aten.addcmul,
    aten.addcmul_,
    aten.addcdiv,
    aten.addcdiv_,
    aten.lerp,
    aten.lerp_,
}
_UNPRICED_OPS = {
    aten.floor_divide,
    aten.floor_divide_,
    aten.prod,
    aten.cumprod,
    aten.all,
    aten.any,
    aten.allclose,
    aten.min,
    aten.max,
    aten.amin,
    aten.amax,
    aten.aminmax,
    aten.median,
    aten.nanmedian,
    aten.argmin,
    aten.argmax,
    aten.argsort,
    aten.sort,
    aten.topk,
    aten.max_pool1d,
    aten.max_pool2d,
    aten.max_pool2d_with_indices,
    aten.max_pool3d,
    aten.max_pool3d_with_indices,
    aten.adaptive_max_pool1d,
    aten.adaptive_max_pool2d,
    aten.adaptive_max_pool3d,
    aten.to,
    aten.type_as,
    aten._to_copy,
    aten.copy_,
    aten.repeat,
    aten.roll,
    aten.flip,
    aten.hstack,
    aten.vstack,
    aten.index,
    aten.index_select,
    aten.masked_select,
    aten.gather,
    aten.nonzero,
    aten.where,
    aten.embedding,
    aten.upsample_nearest2d,
    aten.rand,
    aten.rand_like,
    aten.randn,
    aten.randn_like,
    aten.poisson,
    aten.bernoulli,
    aten.bernoulli_,
    aten.dropout,
    aten.dropout_,
    aten.feature_dropout,
    aten.feature_dropout_,
    aten.native_dropout,
    aten._local_scalar_dense,
    aten.is_nonzero,
}


def _may_accumulate(func):
    if func.namespace != "aten":
        return True
    op = func.overloadpacket
    if torch.Tag.pointwise in func.tags:
        return op in _POINTWISE_ACCUMULATIONS
    return op not in _UNPRICED_OPS


def _simple_counts(linear, func, args, kwargs, out):
    projection, counts = _parameter_reads(linear, func, args, kwargs, out)
    if projection is not None:
        synops = projection.synops()
        counts.update(mac=projection.macs(), ac=synops, synop=synops)
        return counts
    if func in _AC_RULES:
        counts["ac"] = _AC_RULES[func](args, kwargs, out)
    if func in _MAC_RULES:
        counts["mac"] = _MAC_RULES[func](args, kwargs, out)
    return counts


class _SimpleEnergyCounter(BaseCounter[dict[str, int | float]]):
    metric_names = ("mac", "ac", "synop", *_MEMORY_METRICS)

    def __init__(self, ignore_modules):
        super().__init__()
        self.ignore_modules.extend(ignore_modules or ())
        self._state_events = []
        self._linear = _LinearContext()
        self.rules = {
            op: partial(_simple_counts, self._linear, op)
            for op in _FORWARD_PROJECTIONS | _AC_RULES.keys() | _MAC_RULES.keys()
        }

    def reset(self):
        super().reset()
        self._state_events.clear()

    def get_counts(self):
        _resolve_state_events(self)
        return super().get_counts()

    def get_total(self, scope="Global"):
        _resolve_state_events(self)
        return super().get_total(scope)


class _SimpleDispatchMode(_MemoryMode):
    def __init__(self, profiler):
        super().__init__(profiler.counter)
        self.profiler = profiler
        self._parameter_storages = {
            p.untyped_storage()
            for p in profiler._model.parameters()
            if p.layout == torch.strided and not nn.parameter.is_lazy(p)
        }

    def _missing(self, op, reason, scopes=None):
        if scopes is None:
            scopes = self.module_tracker.parents
        scope = max(scopes, key=lambda s: (s != "Global", s.count("."), len(s), s))
        self.profiler._issues[(scope, str(op), reason)] += 1

    def _mark_execution(self, module, args, out):
        if not self.module_tracker._on_profile_thread() or self.module_tracker.is_bw:
            return
        if out is None and sys.exception() is not None:
            self._missing(type(module).__name__, "interrupted model call")
        else:
            self.profiler._seen_execution = True

    def _count_inputs(self, func, args, kwargs):
        active = self.module_tracker.active_modules
        if (
            self.module_tracker.is_bw
            or self.counter._is_ignored(active, func, args)
            or _is_neuron_update(active, func, args, self.counter._linear)
        ):
            return ()
        return [(self.counter, _ac_element_wise(args, kwargs, args[0]))]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        try:
            out = super().__torch_dispatch__(func, types, args, kwargs)
        except Exception:
            if not self.module_tracker.is_bw:
                self._missing(func, "interrupted operation")
            raise
        # backward() can allocate an implicit gradient before entering autograd.
        if func not in _ALLOCATION_OPS and not self.module_tracker.is_bw:
            self.profiler._seen_execution = True
        return out

    def _observe(self, func, args, kwargs, out):
        if _is_neuron_update(
            self.module_tracker.active_modules, func, args, self.counter._linear
        ):
            # State arithmetic is local to the neuron. Parameter reads still matter.
            counts = super()._observe(func, args, kwargs, out)
        elif self.counter.has_rule(func):
            if self.counter._input_count is not None:
                counts = super()._observe(func, args, kwargs, out)
                counts["ac"] = self.counter._input_count[1]
            else:
                counts = self.counter.count(func, args, kwargs, out)
            if _has_scaled_operands(kwargs):
                self._missing(func, "compute: unsupported alpha/beta")
        else:
            counts = {}
            self.counter._linear.observe(func, args, out)
            if _may_accumulate(func):
                self._missing(func, "compute")

        if func in _PROJECTION_OPS or (
            func in _BIAS_ADD_OPS and self.counter._linear.bias is not None
        ):
            return counts
        if func in (
            aten.native_batch_norm.default,
            aten.batch_norm.default,
            aten.cudnn_batch_norm.default,
        ):
            if any(t is not None for t in args[1:3]):
                self._missing(func, "parameter memory")
            if any(t is not None for t in args[3:5]):
                self._missing(func, "persistent buffer memory")
        elif func is aten.embedding.default or any(
            isinstance(t, nn.Parameter)
            or (
                torch.is_tensor(t)
                and t.layout == torch.strided
                and t.untyped_storage() in self._parameter_storages
            )
            for t in args
        ):
            self._missing(func, "parameter memory")
        return counts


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

    三种预设的算术单价均取自 Horowitz 图 1.1.9（45 nm）。默认的 FP32 乘法
    和加法分别为 3.7 和 0.9 pJ，每次 MAC 为 4.6 pJ，每次 AC 为 0.9 pJ。
    三种预设均采用 STEP 表 9 的 16 MB 缓存单价 3.12 pJ/bit，即 24.96 pJ/byte。

    网络 MAC 和 AC 不包含神经元状态更新的内部运算。访存包括实际使用的权重和
    偏置读取，以及每个持久状态张量每步一次读取和一次写回。
    运行时 ``dtype`` 决定字节数，单价由配置决定。

    ----

    .. _SimpleEnergyCostConfig-en:

    * **English**

    Cost configuration for the simple runtime MAC/AC/neuromorphic-memory model.

    All three presets use the 45 nm arithmetic costs in Horowitz Fig. 1.1.9.
    The default FP32 costs are 3.7 pJ per multiply and 0.9 pJ per add, giving
    4.6 pJ per MAC and 0.9 pJ per AC. All presets use the 16 MB cache price
    from STEP Table 9, 3.12 pJ/bit or 24.96 pJ/byte.

    Network MACs and ACs exclude arithmetic inside neuron state updates.
    Memory traffic includes reads of the weights and biases used, plus one
    read and one write per persistent state tensor per step. Runtime dtype
    determines the byte count. This configuration sets the unit prices.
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

    Simple Energy 只检查 MAC、AC 和逻辑访存。独立的乘除、比较、类型转换和
    ``PoissonEncoder`` 的随机采样不单独计价，也不会触发计算缺项告警。

    :param strict: 默认 ``False``，返回已知成本，在 ``report.warnings`` 中列出缺项。
        设为 ``True`` 时，若报告有缺项、上下文为空或执行中断，
        ``get_report()`` 抛出 ``RuntimeError``。
    :type strict: bool
    :param cost_config: MAC、AC 和每字节访存的单位成本，默认使用
        ``SimpleEnergyCostConfig.fp32()``。单价为零时仍会检查缺项。
    :type cost_config: SimpleEnergyCostConfig
    :param extra_ignore_modules: 要跳过的模块类型。执行这些模块时会一并跳过其子模块。
        默认 ``None``，不额外排除模块。
    :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

    ----

    .. _SimpleEnergyConfig-en:

    * **English**

    Simple Energy checks MACs, ACs and logical memory accesses. Standalone
    multiplication, division, comparisons, casts and random sampling by
    ``PoissonEncoder`` have no unit price and cause no missing compute warnings.

    :param strict: By default (``False``), return known costs and list gaps in
        ``report.warnings``. If ``True``, ``get_report()`` raises ``RuntimeError``
        for missing costs, an empty context or interrupted execution.
    :type strict: bool
    :param cost_config: Costs per MAC, AC and byte of logical memory traffic.
        Defaults to ``SimpleEnergyCostConfig.fp32()``. Coverage checks still
        apply when a unit cost is zero.
    :type cost_config: SimpleEnergyCostConfig
    :param extra_ignore_modules: Skip modules of these types and their children
        during execution. The default ``None`` excludes no additional modules.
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

    ``energy_total_pj`` 包括 MAC、AC、参数读取和神经元状态读写的能耗。
    SynOps 已计入 AC。访存字节数按逻辑读写计算，实际 GPU 流量取决于内核和缓存。
    可用同一组单价比较模型。估算不区分硬件微架构或混合精度累加方式。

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
    :param counts: 运行时操作数和逻辑访存字节数。内置规则返回整数，自定义计算规则可返回浮点数。
    :type counts: dict[str, int | float]
    :param warnings: 未覆盖事件、缺失分量或中断执行的告警
    :type warnings: list[str]
    :param model_info: 模型来源与适用范围
    :type model_info: EnergyModelInfo
    :param config: 生成本报告的配置副本
    :type config: SimpleEnergyConfig

    ----

    .. _SimpleEnergyReport-en:

    * **English**

    ``energy_total_pj`` covers MACs, ACs, parameter reads and neuron-state
    reads and writes. ACs already include SynOps. Byte counts describe logical
    accesses. Actual GPU traffic depends on the kernel and cache.
    Use the same unit costs to compare models. The estimate omits
    hardware-specific details and mixed-precision accumulation.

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
    :param counts: Runtime operation counts and logical memory bytes. Built-in
        rules return integers. Custom compute rules can return floats.
    :type counts: dict[str, int | float]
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
    counts: dict[str, int | float]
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
        只统计前向操作。神经元状态更新的算术不计入网络 MAC 和 AC，
        状态读写和参数读取单独核算。OTTT 和 DPET 组合层的突触投影仍计入网络计算。

        先调用 ``bind_model(model)``，再在上下文内执行前向传播，退出后调用
        ``get_report()``。每次进入上下文会清空上次的计数和告警，模型状态由调用者管理。

        ``counter.get_total()`` 返回各项原始计数，``counter.get_counts()[scope][op]``
        返回指定作用域内某个 ATen 算子的计数。读取原始计数时不检查报告完整性。

        :param config: 能耗配置，若为 ``None`` 则使用默认配置
        :type config: SimpleEnergyConfig | None

        ----

        .. _SimpleEnergyProfiler-en:

        * **English**

        Simple Energy counts compute and memory from ATen events. Function mode
        identifies linear weights and biases. Module hooks supply scopes, step
        counts and state sizes. Only forward operations count. Network MACs
        and ACs exclude neuron updates but include the projections in OTTT
        and DPET layers. State traffic and parameter reads are checked separately.

        Call ``bind_model(model)``, run the forward pass in the context, then call
        ``get_report()``. Each entry clears previous counts and warnings. The
        caller manages model state.

        ``counter.get_total()`` returns raw totals. ``counter.get_counts()[scope][op]``
        returns the counts for one ATen operator in a scope. Reading raw counts
        skips report coverage checks.

        :param config: Energy configuration. If ``None``, uses the default configuration
        :type config: SimpleEnergyConfig | None
        """
        self.config = copy.deepcopy(config or SimpleEnergyConfig())
        self.counter = _SimpleEnergyCounter(self.config.extra_ignore_modules)
        self._issues: Counter[tuple[str, str, str]] = Counter()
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
        self.counter.reset()
        self._issues.clear()
        self._seen_execution = False
        self._summary_logged = False
        with ExitStack() as stack:
            mode = _SimpleDispatchMode(self)
            stack.enter_context(mode.profile(self._model, bound_only=False))
            stack.enter_context(
                self._model.register_forward_hook(
                    mode._mark_execution, always_call=True
                )
            )
            self._contexts = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            return self._contexts.__exit__(exc_type, exc, tb)
        finally:
            self._contexts = None
            if exc_type is not None:
                self._issues[("Global", "execution", "interrupted profile")] += 1

    def get_report(self) -> SimpleEnergyReport:
        r"""
        **API Language** - :ref:`中文 <SimpleEnergyProfiler.get_report-cn>` |
        :ref:`English <SimpleEnergyProfiler.get_report-en>`

        ----

        .. _SimpleEnergyProfiler.get_report-cn:

        * **中文**

        返回最近一次运行的 Simple Energy 报告。默认按算子、作用域和次数列出缺失的
        MAC、AC 或访存成本。只执行模型不计价的操作时，能耗可以为零。

        :return: 计算、访存、计数、告警和来源信息
        :rtype: SimpleEnergyReport
        :raises RuntimeError: 严格模式下存在未覆盖分量、空执行或中断执行。

        ----

        .. _SimpleEnergyProfiler.get_report-en:

        * **English**

        Return the latest Simple Energy report. By default, warnings list
        missing MAC, AC or memory costs by operator, scope and call count.
        A run with only unpriced operations can cost zero.

        :return: Compute, memory, counts, warnings, and provenance
        :rtype: SimpleEnergyReport
        :raises RuntimeError: Strict mode encounters uncovered components, an empty
            execution or an interrupted execution.
        """
        counts = self.counter.get_total()
        mac, ac = counts["mac"], counts["ac"]
        parameter_read_bytes = counts["weight_read_bytes"] + counts["bias_read_bytes"]
        neuron_state_access_bytes = (
            counts["neuron_state_read_bytes"] + counts["neuron_state_write_bytes"]
        )
        memory_access_bytes = parameter_read_bytes + neuron_state_access_bytes
        counts["memory_access_bytes"] = memory_access_bytes
        cost = self.config.cost_config

        warnings_list = [
            f"{scope}: {op}: missing {reason} (calls={count})."
            for (scope, op, reason), count in sorted(self._issues.items())
        ]
        if not self._seen_execution:
            warnings_list.append("SimpleEnergyProfiler did not observe any execution.")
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
            counts=counts,
            warnings=warnings_list,
            model_info=_SIMPLE_MODEL_INFO,
            config=copy.deepcopy(self.config),
        )
        if not self._summary_logged:
            recorded = self.counter.records.get("Global", {})
            matched_ops = len(self.counter.rules.keys() & recorded.keys())
            logger.info(
                "Counting completed: counter={} total_operations={} memory_access_bytes={} matched_counter_rules={} warnings={}",
                type(self).__name__,
                mac + ac,
                memory_access_bytes,
                matched_ops,
                len(warnings_list),
            )
            self._summary_logged = True
        return report

    def get_total(self) -> float:
        return self.get_report().energy_total_pj

    def get_counts(self) -> dict[str, int | float]:
        r"""
        **API Language** - :ref:`中文 <SimpleEnergyProfiler.get_counts-cn>` |
        :ref:`English <SimpleEnergyProfiler.get_counts-en>`

        ----

        .. _SimpleEnergyProfiler.get_counts-cn:

        * **中文**

        :return: 最近一次报告的操作数和逻辑访存字节数。
        :rtype: dict[str, int | float]
        :raises RuntimeError: 严格模式下报告不完整、上下文为空或执行中断。

        ----

        .. _SimpleEnergyProfiler.get_counts-en:

        * **English**

        :return: Operation counts and logical memory bytes from the latest report.
        :rtype: dict[str, int | float]
        :raises RuntimeError: Strict mode encounters an incomplete report, an
            empty context or interrupted execution.
        """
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

    :param model: 待统计模型
    :type model: torch.nn.Module
    :param inputs: 模型输入。tuple/list 展开为位置参数，dict 展开为关键字参数，
        其他值作为单个参数传入。张量的形状、类型和设备须符合模型要求。
    :type inputs: Any
    :param config: 默认 ``None``，使用 Horowitz 2014 的 FP32 单价。
        可在配置中指定 FP16 或 INT8 预设。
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

    :param model: model to profile
    :type model: torch.nn.Module
    :param inputs: A tuple/list supplies positional arguments, a dict supplies
        keyword arguments and any other value is a single argument. Tensor
        shapes, dtypes and devices must match the model's requirements.
    :type inputs: Any
    :param config: The default ``None`` uses Horowitz 2014 FP32 costs.
        Pass a configuration with the FP16 or INT8 preset to use those costs.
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
