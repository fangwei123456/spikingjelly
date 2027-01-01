from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.nn.modules.module import register_module_forward_pre_hook

from ...base import _observe_functional_forward
from ..base import (
    _NEURON_BASES,
    DispatchCounterMode,
    EnergyModelInfo,
    _binary_if_lif_issue,
    call_model,
)
from .config import SpikeSimEnergyConfig
from .counter import SpikeSimCounter
from .formulas import (
    compute_spikesim_dense_energy_breakdown,
    compute_spikesim_event_energy_breakdown,
)

__all__ = [
    "SpikeSimCounter",
    "SpikeSimEnergyConfig",
    "SpikeSimEnergyProfiler",
    "SpikeSimEnergyReport",
    "estimate_spikesim_energy",
]


_SPIKESIM_SOURCE = (
    "https://doi.org/10.1109/TCAD.2023.3274918",
    "https://github.com/Intelligent-Computing-Lab-Panda/SpikeSim/blob/"
    "c2627bc091a47bdcb630ca6207eaf44a00bd1da4/"
    "SNN_train_infer_quantization_ela/ela_spikesim.py#L38-L70",
)


@dataclass
class SpikeSimEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <SpikeSimEnergyReport-cn>` |
    :ref:`English <SpikeSimEnergyReport-en>`

    ----

    .. _SpikeSimEnergyReport-cn:

    * **中文**

    SpikeSim 运行时能耗估计器的报告, 支持 ``dense`` 和 ``event`` 两种 activity
    mode。

    字段包括总能耗、stage 分解、统计量、stage 元数据和 warning。
    ``event_stats_by_stage`` 在两种 mode 下都会填充。

    :param energy_total_pj: 总能耗，单位为 pJ
    :type energy_total_pj: float
    :param energy_by_stage: 各 stage 总能耗
    :type energy_by_stage: dict[str, float]
    :param energy_by_component: 总体和逐 stage 的分项能耗
    :type energy_by_component: dict[str, Any]
    :param event_stats_by_stage: 运行时 stage 统计量
    :type event_stats_by_stage: dict[str, dict[str, Any]]
    :param stage_metadata: SpikeSim 映射所需的 stage 元数据
    :type stage_metadata: dict[str, dict[str, Any]]
    :param warnings: 未支持路径或假设的告警
    :type warnings: list[str]
    :param breakdown_pj: 跨 stage 聚合的分项能耗
    :type breakdown_pj: dict[str, float]
    :param counts: PE 周期数和 stage 数量
    :type counts: dict[str, int]
    :param model_info: 模型来源与适用范围
    :type model_info: EnergyModelInfo
    :param config: 生成本报告的配置副本
    :type config: SpikeSimEnergyConfig

    ----

    .. _SpikeSimEnergyReport-en:

    * **English**

    Report for the SpikeSim runtime energy estimator, supporting both ``dense``
    and ``event`` activity modes.

    Fields include total energy, stage-wise energy breakdown, event stats,
    stage metadata, and warnings. ``event_stats_by_stage`` is populated
    regardless of the selected activity mode.

    :param energy_total_pj: Total energy in pJ
    :type energy_total_pj: float
    :param energy_by_stage: Total energy by stage
    :type energy_by_stage: dict[str, float]
    :param energy_by_component: Aggregate and per-stage component energy
    :type energy_by_component: dict[str, Any]
    :param event_stats_by_stage: Runtime statistics by stage
    :type event_stats_by_stage: dict[str, dict[str, Any]]
    :param stage_metadata: Stage metadata required by the SpikeSim mapping
    :type stage_metadata: dict[str, dict[str, Any]]
    :param warnings: Warnings for unsupported paths or assumptions
    :type warnings: list[str]
    :param breakdown_pj: Component energy aggregated across stages
    :type breakdown_pj: dict[str, float]
    :param counts: PE-cycle and stage counts
    :type counts: dict[str, int]
    :param model_info: Model provenance and applicability
    :type model_info: EnergyModelInfo
    :param config: Copy of the configuration used for this report
    :type config: SpikeSimEnergyConfig
    """

    energy_total_pj: float
    energy_by_stage: dict[str, float]
    energy_by_component: dict[str, Any]
    event_stats_by_stage: dict[str, dict[str, Any]]
    stage_metadata: dict[str, dict[str, Any]]
    warnings: list[str]
    breakdown_pj: dict[str, float]
    counts: dict[str, int]
    model_info: EnergyModelInfo
    config: SpikeSimEnergyConfig


class SpikeSimEnergyProfiler:
    def __init__(
        self,
        *,
        config: SpikeSimEnergyConfig | None = None,
        strict: bool = True,
    ) -> None:
        r"""
        .. rubric:: API Language

        :ref:`中文 <SpikeSimEnergyProfiler.__init__-cn>` |
        :ref:`English <SpikeSimEnergyProfiler.__init__-en>`

        ----

        .. _SpikeSimEnergyProfiler.__init__-cn:

        * **中文**

        在关闭梯度的上下文中执行处于评估模式的模型，然后调用
        ``get_report()``。模块和函数式二维卷积均要求 ``groups=1``。
        每次进入上下文都会清空上次的结果。通过 ``counter.get_total()`` 查看
        PE 周期和分块活动量，通过 ``counter.get_stage_stats()`` 查看各阶段明细。
        默认检查当前线程在上下文中通过 ``node(x)`` 或 ``node.functional_forward(...)``
        调用的神经元是否属于 IF/LIF 系列。

        :param config: 能耗配置，默认为 ``SpikeSimEnergyConfig()``
        :type config: Optional[SpikeSimEnergyConfig]
        :param strict: 遇到不支持的卷积、神经元或空报告时是否报错，默认为 ``True``
        :type strict: bool

        ----

        .. _SpikeSimEnergyProfiler.__init__-en:

        * **English**

        Run an evaluation-mode model with gradients disabled, then call
        ``get_report()``. Module and functional 2D convolutions require
        ``groups=1``. Entering the context clears previous results.
        Use ``counter.get_total()`` for PE cycles and tile activity or
        ``counter.get_stage_stats()`` for the breakdown by stage.
        By default the IF/LIF check covers ``node(x)`` and
        ``node.functional_forward(...)`` on this thread inside the context.

        :param config: Energy configuration, defaults to ``SpikeSimEnergyConfig()``
        :type config: Optional[SpikeSimEnergyConfig]
        :param strict: Whether to raise for unsupported convolutions, neurons or an empty
            report. Defaults to ``True``
        :type strict: bool
        """
        self.config = (config or SpikeSimEnergyConfig()).copy()
        self.config.validate()
        self.strict = strict
        self.counter = SpikeSimCounter(config=self.config, strict=self.strict)
        self._dispatch_mode = DispatchCounterMode([self.counter])

    def _check_neuron(self, module, args):
        if not isinstance(module, _NEURON_BASES):
            return
        issue = _binary_if_lif_issue(module, allow_online_pairs=True)
        if issue is None:
            return
        tracker = self._dispatch_mode.module_tracker
        if not tracker._on_profile_thread():
            return
        name = tracker._get_mod_name(module)
        if issue == "non_spiking_surrogate":
            message = (
                f"SpikeSim requires binary spikes from {name} ({type(module).__name__}), "
                "but its surrogate has spiking=False."
            )
        else:
            message = (
                f"SpikeSim assumes IF/LIF. Unsupported neuron modules: "
                f"{name} ({type(module).__name__})."
            )
        if self.strict:
            raise ValueError(message)
        if message not in self.counter.warnings:
            self.counter.warnings.append(message)

    def __enter__(self):
        self.counter.reset()
        with ExitStack() as stack:
            stack.enter_context(self._dispatch_mode)
            if self.config.require_if_lif_neurons:
                stack.enter_context(
                    register_module_forward_pre_hook(self._check_neuron)
                )
                stack.enter_context(_observe_functional_forward(self._check_neuron))
            self._contexts = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._contexts.__exit__(exc_type, exc, tb)

    def get_report(self) -> SpikeSimEnergyReport:
        r"""
        .. rubric:: API Language

        :ref:`中文 <SpikeSimEnergyProfiler.get_report-cn>` |
        :ref:`English <SpikeSimEnergyProfiler.get_report-en>`

        ----

        .. _SpikeSimEnergyProfiler.get_report-cn:

        * **中文**

        生成并返回完整的 SpikeSim runtime 能耗报告。

        :return: stage 能耗、统计量、告警和来源信息
        :rtype: SpikeSimEnergyReport

        ----

        .. _SpikeSimEnergyProfiler.get_report-en:

        * **English**

        Build and return the full runtime SpikeSim energy report.

        :return: Stage energy, statistics, warnings, and provenance
        :rtype: SpikeSimEnergyReport
        """
        if self.config.activity_mode == "dense":
            stage_energy = compute_spikesim_dense_energy_breakdown
            model_id = "spikesim_c2627bc_dense_v1"
            fidelity = "reference-code"
            scope = "SpikeSim compute_energy PE cycles for Conv2d inference"
        else:
            stage_energy = compute_spikesim_event_energy_breakdown
            model_id = "spikingjelly_spikesim_event_v1"
            fidelity = "spikingjelly-defined"
            scope = (
                "SpikingJelly Conv2d tile activity priced with SpikeSim coefficients"
            )
        event_stats_by_stage = self.counter.get_stage_stats()
        stage_metadata = self.counter.get_stage_metadata()

        energy_by_stage: dict[str, float] = {}
        component_by_stage: dict[str, dict[str, float]] = {}
        component_totals: dict[str, float] = defaultdict(float)
        for stage, stats in event_stats_by_stage.items():
            metadata = stage_metadata[stage]
            breakdown = stage_energy(stats=stats, metadata=metadata, config=self.config)
            component_by_stage[stage] = breakdown
            energy_by_stage[stage] = breakdown["total_pj"]
            for key, value in breakdown.items():
                if key == "total_pj":
                    continue
                component_totals[key] += value

        warnings = list(self.counter.warnings)
        if not energy_by_stage:
            message = (
                "No supported Conv2d forward inference stages were profiled by "
                "SpikeSim energy."
            )
            if self.strict:
                raise ValueError(message)
            warnings.append(message)

        totals_dict = dict(component_totals)
        total_pj = sum(energy_by_stage.values())
        counts = {
            "dense_pe_cycle_count": self.counter.get_total()["dense_pe_cycle_count"],
            "stage_count": len(stage_metadata),
        }
        return SpikeSimEnergyReport(
            energy_total_pj=total_pj,
            energy_by_stage=energy_by_stage,
            energy_by_component={
                "totals": {**totals_dict, "total_pj": total_pj},
                "by_stage": component_by_stage,
            },
            event_stats_by_stage=event_stats_by_stage,
            stage_metadata=stage_metadata,
            warnings=warnings,
            breakdown_pj=totals_dict,
            counts=counts,
            model_info=EnergyModelInfo(
                model_id=model_id,
                fidelity=fidelity,
                source_urls=_SPIKESIM_SOURCE,
                technology_nm=65,
                precision="SpikeSim crossbar and IF/LIF peripheral assumptions",
                scope=scope,
            ),
            config=self.config.copy(),
        )

    def get_total(self) -> float:
        r"""
        .. rubric:: API Language

        :ref:`中文 <SpikeSimEnergyProfiler.get_total-cn>` |
        :ref:`English <SpikeSimEnergyProfiler.get_total-en>`

        ----

        .. _SpikeSimEnergyProfiler.get_total-cn:

        * **中文**

        返回总能耗（pJ）。

        ----

        .. _SpikeSimEnergyProfiler.get_total-en:

        * **English**

        Return total energy in pJ.
        """
        return self.get_report().energy_total_pj

    def get_counts(self) -> dict[str, Any]:
        r"""
        .. rubric:: API Language

        :ref:`中文 <SpikeSimEnergyProfiler.get_counts-cn>` |
        :ref:`English <SpikeSimEnergyProfiler.get_counts-en>`

        ----

        .. _SpikeSimEnergyProfiler.get_counts-cn:

        * **中文**

        返回统计量与 stage 元数据，便于和计数接口对齐。

        ----

        .. _SpikeSimEnergyProfiler.get_counts-en:

        * **English**

        Return event stats and stage metadata in an ``op_counter``-like
        count shape.
        """
        report = self.get_report()
        return {
            "event_stats_by_stage": report.event_stats_by_stage,
            "stage_metadata": report.stage_metadata,
        }


def estimate_spikesim_energy(
    model: nn.Module,
    inputs: Any,
    *,
    config: SpikeSimEnergyConfig | None = None,
    strict: bool = True,
) -> SpikeSimEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <estimate_spikesim_energy-cn>` |
    :ref:`English <estimate_spikesim_energy-en>`

    ----

    .. _estimate_spikesim_energy-cn:

    * **中文**

    调用 ``model.eval()`` 后，用此函数在关闭梯度的情况下执行一次前向传播。
    ``nn.Conv2d`` 和 ``F.conv2d`` 均要求 ``groups=1``，按实际执行次数计入报告。
    默认检查本次推理中通过 ``node(x)`` 或 ``node.functional_forward(...)``
    调用的神经元是否属于 IF/LIF 系列。

    :param model: 待统计模型
    :type model: torch.nn.Module
    :param inputs: 模型输入。元组和列表按位置参数展开，字典按关键字参数展开。
    :type inputs: Any
    :param config: SpikeSim 能耗配置。``None`` 使用默认值。
    :type config: SpikeSimEnergyConfig | None
    :param strict: 默认 ``True``，遇到不支持的情况时抛出异常。设为 ``False`` 时返回带告警的报告。
    :type strict: bool
    :return: SpikeSim 推理能耗报告
    :rtype: SpikeSimEnergyReport
    :raises ValueError: 严格模式下模型处于训练态、神经元不受支持或报告为空。
    :raises NotImplementedError: 严格模式下卷积阶段不受支持或同一阶段的输入输出形状不一致。

    ----

    .. _estimate_spikesim_energy-en:

    * **English**

    Call ``model.eval()`` first. This function runs one forward pass with
    gradients disabled and counts each execution of ``nn.Conv2d`` or ``F.conv2d``
    with ``groups=1``. By default the IF/LIF check covers calls to ``node(x)``
    and ``node.functional_forward(...)`` during this pass.

    :param model: Model to profile
    :type model: torch.nn.Module
    :param inputs: Model inputs. Tuples and lists supply positional arguments.
        Dictionaries supply keyword arguments.
    :type inputs: Any
    :param config: SpikeSim energy configuration. ``None`` uses the defaults.
    :type config: SpikeSimEnergyConfig | None
    :param strict: By default (``True``), raise on unsupported cases. Set to
        ``False`` to return a report with warnings.
    :type strict: bool
    :return: SpikeSim inference energy report
    :rtype: SpikeSimEnergyReport
    :raises ValueError: In strict mode, the model is training, a neuron is
        unsupported or the report is empty.
    :raises NotImplementedError: In strict mode, a convolution stage is unsupported
        or its input or output shape changes between calls.
    """
    profiler = SpikeSimEnergyProfiler(config=config, strict=strict)
    training_message = (
        "SpikeSim energy only covers forward inference; call model.eval() before "
        "profiling."
    )
    if model.training and strict:
        raise ValueError(training_message)
    with profiler, torch.no_grad():
        call_model(model, inputs)
    report = profiler.get_report()
    if model.training:
        report.warnings.insert(0, training_message)
    return report
