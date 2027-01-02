from __future__ import annotations

import copy
import sys
import warnings
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from math import ceil, isfinite, prod
from numbers import Real
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn

from ..base import _observe_functional_forward
from ..layer.container import (
    MultiStepContainer,
    SeqToANNContainer,
    StepModeContainer,
    TLastMultiStepContainer,
    TLastSeqToANNContainer,
)
from ..layer.dropout import Dropout, Dropout2d
from ..layer.online_learning import DPETProjLIF, OTTTProjLIF
from ..layer.stateless_wrapper import Flatten
from ..neuron.lif import LIFNode, SimpleLIFNode
from ._aten import (
    _CONVOLUTION_OPS,
    _MATRIX_OPS,
    _SIGNAL_OPS,
    _is_identity,
    _LinearContext,
    _convolution_args,
    _has_scaled_operands,
    _matrix_args,
)
from ._sparse_memory import active_element_count
from .base import (
    _NEURON_BASES,
    BaseCounter,
    EnergyModelInfo,
    DispatchCounterMode,
    _binary_if_lif_error,
    _collect_tensors,
    _exclude_dispatch,
    call_model,
    is_binary_tensor,
)

__all__ = [
    "LemaireEnergyConfig",
    "LemaireEnergyCostConfig",
    "LemaireEnergyProfiler",
    "LemaireEnergyReport",
    "estimate_lemaire_energy",
]

_LEMAIRE_ACCESS_WIDTH_BYTES = 4

_LEMAIRE_MODEL_INFO = EnergyModelInfo(
    model_id="lemaire_2022_runtime_v1",
    fidelity="paper",
    source_urls=(
        "https://doi.org/10.1007/978-3-031-30105-6_48",
        "https://arxiv.org/pdf/2210.13107v1#page=3",
    ),
    technology_nm=45,
    precision="32-bit integer operations and 32-bit SRAM accesses",
    scope=(
        "Lemaire inference equations. For fully connected layers SpikingJelly "
        "uses observed input spikes and the reset term from Eq. (1)."
    ),
)

_LEMAIRE_LIF_NEURONS = (LIFNode, SimpleLIFNode, OTTTProjLIF, DPETProjLIF)
# Leaves without arithmetic: they add no Lemaire energy and need no warning.
# Exact types only, so a user subclass that adds arithmetic still fails validation.
_ZERO_COST_LEMAIRE_MODULES = (
    nn.Flatten,
    nn.Unflatten,
    nn.Identity,
    Flatten,
)
# Identity maps at inference, the only mode Lemaire formulas cover.
_EVAL_IDENTITY_LEMAIRE_MODULES = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
    nn.FeatureAlphaDropout,
    Dropout,
    Dropout2d,
)


@dataclass
class LemaireEnergyCostConfig:
    r"""
    .. rubric:: API Language

    :ref:`中文 <LemaireEnergyCostConfig-cn>` |
    :ref:`English <LemaireEnergyCostConfig-en>`

    ----

    .. _LemaireEnergyCostConfig-cn:

    * **中文**

    Lemaire 风格解析式能耗模型的成本配置。

    :param e_add_pj: 单次 32-bit 整数加法能耗，单位为 pJ
    :type e_add_pj: float
    :param e_mul_pj: 单次 32-bit 整数乘法能耗，单位为 pJ
    :type e_mul_pj: float
    :param memory_breakpoints: 四个 ``(容量字节数, 每字节访问能耗 pJ)`` 插值点
    :type memory_breakpoints: tuple[tuple[float, float], ...]

    :raises ValueError: 当成本或插值点无效时抛出

    ----

    .. _LemaireEnergyCostConfig-en:

    * **English**

    Cost configuration for the Lemaire-style analytical energy model.

    :param e_add_pj: Energy of one 32-bit integer addition in pJ
    :type e_add_pj: float
    :param e_mul_pj: Energy of one 32-bit integer multiplication in pJ
    :type e_mul_pj: float
    :param memory_breakpoints: Four ``(capacity bytes, access pJ per byte)``
        interpolation points
    :type memory_breakpoints: tuple[tuple[float, float], ...]

    :raises ValueError: Raised for invalid costs or interpolation points
    """

    e_add_pj: float = 0.1
    e_mul_pj: float = 3.1
    memory_breakpoints: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (8.0 * 1024.0, 10.0 / _LEMAIRE_ACCESS_WIDTH_BYTES),
        (32.0 * 1024.0, 20.0 / _LEMAIRE_ACCESS_WIDTH_BYTES),
        (1024.0 * 1024.0, 100.0 / _LEMAIRE_ACCESS_WIDTH_BYTES),
    )

    def __post_init__(self):
        for name in ("e_add_pj", "e_mul_pj"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        points = self.memory_breakpoints
        if len(points) != 4:
            raise ValueError("memory_breakpoints must contain exactly 4 (x, y) pairs.")
        prev_x = None
        for point in points:
            if not isinstance(point, tuple) or len(point) != 2:
                raise ValueError(
                    "memory_breakpoints must contain exactly 4 (x, y) pairs."
                )
            x, y = point
            if not isinstance(x, Real) or not isinstance(y, Real):
                raise ValueError(
                    "memory_breakpoints entries must be numeric (x, y) pairs."
                )
            if not isfinite(x) or not isfinite(y) or x < 0 or y < 0:
                raise ValueError(
                    "memory_breakpoints entries must be finite and nonnegative."
                )
            if prev_x is not None and x <= prev_x:
                raise ValueError(
                    "memory_breakpoints x values must be strictly increasing."
                )
            prev_x = x

    def memory_cost_pj(self, memory: float) -> float:
        points = self.memory_breakpoints
        memory = max(points[0][0], min(memory, points[3][0]))
        if memory <= points[1][0]:
            (x0, y0), (x1, y1) = points[0], points[1]
            return y0 + (y1 - y0) / (x1 - x0) * (memory - x0)
        if memory <= points[2][0]:
            (x0, y0), (x1, y1) = points[1], points[2]
            return y0 + (y1 - y0) / (x1 - x0) * (memory - x0)
        (x0, y0), (x1, y1) = points[2], points[3]
        return y0 + (y1 - y0) / (x1 - x0) * (memory - x0)


@dataclass
class LemaireEnergyConfig:
    r"""
    .. rubric:: API Language

    :ref:`中文 <LemaireEnergyConfig-cn>` |
    :ref:`English <LemaireEnergyConfig-en>`

    ----

    .. _LemaireEnergyConfig-cn:

    * **中文**

    控制 inference-only、Lemaire 对齐能耗分析器的行为。

    :param strict: 遇到论文范围外的操作或模块时是否抛出异常。不做运算的内置模块
        （``Flatten``、``Unflatten``、``Identity`` 以及推理模式下的 Dropout）
        不计能耗，也不会触发异常或警告；这些类型的自定义子类不在豁免范围内
    :type strict: bool
    :param cost_config: 算术和 SRAM 访问成本
    :type cost_config: LemaireEnergyCostConfig

    :param snn_fifo_capacity_elements: 每层 SNN 输入/输出 FIFO 可容纳的消息数，
        默认 ``1000``，与论文实验设置一致
    :type snn_fifo_capacity_elements: int

    :raises ValueError: 当 ``snn_fifo_capacity_elements`` 非正数时抛出

    ----

    .. _LemaireEnergyConfig-en:

    * **English**

    Controls the inference-only, Lemaire-aligned energy profiler.

    :param strict: Whether operations or modules outside the paper scope raise. Built-in modules
        without arithmetic (``Flatten``, ``Unflatten``, ``Identity`` and dropout in
        eval mode) add no energy and never raise or warn; user subclasses of these
        types are not exempt
    :type strict: bool
    :param cost_config: Arithmetic and SRAM-access costs
    :type cost_config: LemaireEnergyCostConfig

    :param snn_fifo_capacity_elements: Number of messages that each SNN input/output
        FIFO can hold. The default ``1000`` follows the paper's experiments
    :type snn_fifo_capacity_elements: int

    :raises ValueError: Raised when ``snn_fifo_capacity_elements`` is not positive
    """

    strict: bool = True
    cost_config: LemaireEnergyCostConfig = field(
        default_factory=LemaireEnergyCostConfig
    )
    snn_fifo_capacity_elements: int = 1000

    def __post_init__(self):
        if self.snn_fifo_capacity_elements <= 0:
            raise ValueError("snn_fifo_capacity_elements must be positive.")


@dataclass
class LemaireEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <LemaireEnergyReport-cn>` |
    :ref:`English <LemaireEnergyReport-en>`

    ----

    .. _LemaireEnergyReport-cn:

    * **中文**

    单一 Lemaire 口径的前向推理能耗报告。

    :param total_pj: 总能耗，单位为 pJ
    :type total_pj: float
    :param breakdown_pj: 按计算、寻址和访存分解的能耗
    :type breakdown_pj: dict[str, float]
    :param counts: 论文口径的操作和访问计数
    :type counts: dict[str, int]
    :param buffer_sizes_bytes: 各类本地存储的最大容量，单位为字节
    :type buffer_sizes_bytes: dict[str, int]
    :param warnings: 非严格模式下省略项的告警
    :type warnings: list[str]
    :param model_info: 模型来源与适用范围
    :type model_info: EnergyModelInfo
    :param config: 生成本报告的配置副本
    :type config: LemaireEnergyConfig

    ----

    .. _LemaireEnergyReport-en:

    * **English**

    Single-report, Lemaire-aligned forward inference energy report.

    :param total_pj: Total energy in pJ
    :type total_pj: float
    :param breakdown_pj: Energy split by compute, addressing, and memory
    :type breakdown_pj: dict[str, float]
    :param counts: Paper-aligned operation and access counts
    :type counts: dict[str, int]
    :param buffer_sizes_bytes: Maximum local-storage capacities in bytes
    :type buffer_sizes_bytes: dict[str, int]
    :param warnings: Omitted-scope warnings in non-strict mode
    :type warnings: list[str]
    :param model_info: Model provenance and applicability
    :type model_info: EnergyModelInfo
    :param config: Copy of the configuration used for this report
    :type config: LemaireEnergyConfig
    """

    total_pj: float
    breakdown_pj: dict[str, float]
    counts: dict[str, int]
    buffer_sizes_bytes: dict[str, int]
    warnings: list[str]
    model_info: EnergyModelInfo
    config: LemaireEnergyConfig


@dataclass
class _LayerCall:
    module: nn.Module
    sequence_shape: torch.Size | None = None
    op: Any = None
    elements: int = 0
    spikes: int = 0


@dataclass
class _ProjectionCall:
    op: Any
    counts: dict[str, int]
    input_capacity: int
    params_capacity: int
    output_capacity: int
    consumed_by_neuron: bool = False


class _LemaireCounts(BaseCounter[dict[str, int]]):
    metric_names = (
        "synop",
        "mac",
        "ac",
        "read_in_bytes",
        "write_out_bytes",
        "read_params_bytes",
        "read_potential_bytes",
        "write_potential_bytes",
        "acc_addr",
        "mac_addr",
    )


_LEMAIRE_IGNORED_OPS = {
    torch.ops.aten.repeat.default,
    torch.ops.aten._local_scalar_dense.default,
}


class _LemaireMode(DispatchCounterMode):
    def __init__(self, config):
        super().__init__([], config.strict)
        self.linear = _LinearContext()
        self._layers: list[_LayerCall] = []
        self._neurons: list[_LayerCall] = []
        self._projections: list[_ProjectionCall] = []
        self._dense_outputs: WeakKeyDictionary[
            torch.UntypedStorage, list[_ProjectionCall]
        ] = WeakKeyDictionary()
        self.seen_execution = False
        self.interrupted = False
        self.fifo_capacity_elements = config.snn_fifo_capacity_elements
        self.warnings: list[str] = []

    def _warn_or_raise_unsupported(self, module: nn.Module, message: str = ""):
        message = message or (
            f"Lemaire formulas do not support {type(module).__name__}. "
            "Its energy is omitted."
        )
        if self.strict:
            raise ValueError(message)
        if message in self.warnings:
            return
        self.warnings.append(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def summarize(
        self, cost: LemaireEnergyCostConfig
    ) -> tuple[dict[str, int], dict[str, int], dict[str, float]]:
        counter = _LemaireCounts()
        buffers = dict.fromkeys(
            ("inout_buffer_bytes", "params_buffer_bytes", "potential_buffer_bytes"), 0
        )
        energy = dict.fromkeys(("inout_pj", "params_pj", "potential_pj"), 0.0)

        prices = {}

        def charge(component, capacity, *accesses):
            key = f"{component}_buffer_bytes"
            buffers[key] = max(buffers[key], capacity)
            if capacity not in prices:
                prices[capacity] = cost.memory_cost_pj(capacity)
            price = prices[capacity]
            for size in accesses:
                energy[f"{component}_pj"] += size * price

        for projection in self._projections:
            counts = projection.counts
            if projection.consumed_by_neuron and "write_out_bytes" in counts:
                counts = dict(counts, write_out_bytes=0)
            counter._add_metrics("Global", projection.op, counts)
            charge("inout", projection.input_capacity, counts["read_in_bytes"])
            charge("params", projection.params_capacity, counts["read_params_bytes"])
            if "read_potential_bytes" in counts:
                charge(
                    "potential",
                    projection.output_capacity,
                    counts["read_potential_bytes"],
                    counts["write_potential_bytes"],
                )

            elif counts.get("write_out_bytes"):
                charge("inout", projection.output_capacity, counts["write_out_bytes"])

        word = _LEMAIRE_ACCESS_WIDTH_BYTES
        for call in self._neurons:
            traffic = call.elements * word
            steps = call.sequence_shape[0] if call.sequence_shape else 1
            capacity = traffic // max(steps, 1)
            output = call.spikes * word
            counter._add_metrics(
                "Global",
                call.op,
                {
                    "ac": call.spikes,
                    "mac": call.elements
                    if isinstance(call.module, _LEMAIRE_LIF_NEURONS)
                    else 0,
                    "read_potential_bytes": traffic,
                    "write_potential_bytes": traffic,
                    "write_out_bytes": output,
                },
            )
            charge("potential", capacity, traffic, traffic)
            charge("inout", self.fifo_capacity_elements * word, output)
        return counter.get_total(), buffers, energy

    def _enter_layer(self, module, args, kwargs):
        if not self.module_tracker._on_profile_thread() or self.module_tracker.is_bw:
            return
        call = _LayerCall(module)
        if getattr(module, "step_mode", "s") == "m":
            x = next((v for v in (*args, *kwargs.values()) if torch.is_tensor(v)), None)
            if x is not None and x.ndim:
                call.sequence_shape = x.shape
        self._layers.append(call)
        if isinstance(module, (OTTTProjLIF, DPETProjLIF)) and module.training:
            self._warn_or_raise_unsupported(
                module,
                f"Lemaire requires {type(module).__name__} in eval mode. "
                "Training projection energy is omitted. Call model.eval() before profiling.",
            )
        elif isinstance(module, _NEURON_BASES):
            if err := _binary_if_lif_error(module, "Lemaire", allow_online_pairs=True):
                self._warn_or_raise_unsupported(module, f"{err} Its energy is omitted.")
            elif self._dense_outputs:
                for t in _collect_tensors((args, kwargs)):
                    for proj in self._dense_outputs.pop(t.untyped_storage(), ()):
                        proj.consumed_by_neuron = True

    def _exit_layer(self, module, args, out):
        if not self.module_tracker._on_profile_thread() or self.module_tracker.is_bw:
            return
        if not self._layers or self._layers[-1].module is not module:
            return
        call = self._layers.pop()
        if out is None:
            return
        if call.op is None:
            if isinstance(module, _NEURON_BASES) or not any(module.children()):
                self._warn_or_raise_unsupported(module)
        elif (
            isinstance(module, _NEURON_BASES)
            and _binary_if_lif_error(module, "Lemaire", allow_online_pairs=True) is None
        ):
            # Only the neuron boundary exposes the final spike output.
            output = out[0] if isinstance(out, (tuple, list)) else out
            call.elements = output.numel()
            with _exclude_dispatch():
                call.spikes = active_element_count(output)

    def _projection_steps(self, x, convolution):
        for call in reversed(self._layers):
            if call.sequence_shape is not None:
                break
        else:
            return 1

        module, seq = call.module, call.sequence_shape
        if isinstance(module, (MultiStepContainer, TLastMultiStepContainer)):
            return 1
        if isinstance(module, StepModeContainer):
            return 1 if module.stateful else seq[0]
        if isinstance(module, TLastSeqToANNContainer):
            return seq[-1]
        if isinstance(module, SeqToANNContainer):
            return seq[0]

        # Linear can flatten a single frame and a full sequence to the same row count.
        if not convolution and self.linear.input is not None:
            x = self.linear.input
        if x.ndim == len(seq) - 1 and x.shape[0] == prod(seq[:2]):
            return seq[0]
        if convolution or x.shape[:-1] == seq[1:-1]:
            return 1
        if x.ndim == len(seq) and x.shape[0] == seq[0]:
            return seq[0]
        return seq[0] if x.shape[:2] == seq[:2] else 1

    def _record_counts(self, func, args, kwargs, out):
        if self.module_tracker.is_bw:
            return
        if (
            func in _SIGNAL_OPS
            or func in _LEMAIRE_IGNORED_OPS
            or _is_identity(func, args, out)
        ):
            if self._dense_outputs and torch.is_tensor(out):
                projs = list(
                    {
                        id(proj): proj
                        for t in _collect_tensors(args)
                        for proj in self._dense_outputs.get(t.untyped_storage(), ())
                    }.values()
                )
                if projs:
                    self._dense_outputs[out.untyped_storage()] = projs
            return
        if self._modules.isdisjoint(self.module_tracker.active_modules):
            return
        self.seen_execution = True
        if self.linear.track_bias_copy(func, args, out):
            return
        neuron = False
        if self._layers:
            call = self._layers[-1]
            module = call.module
            if isinstance(module, _NEURON_BASES):
                if (
                    _binary_if_lif_error(module, "Lemaire", allow_online_pairs=True)
                    is not None
                ):
                    return
                if call.op is None:
                    self._neurons.append(call)
                neuron = True
            if call.op is None:
                call.op = func
            if isinstance(module, (OTTTProjLIF, DPETProjLIF)) and module.training:
                return
        word = _LEMAIRE_ACCESS_WIDTH_BYTES
        split_bias = self.linear.observe(func, args, out)
        if func in _CONVOLUTION_OPS:
            conv = _convolution_args(func, args)
            if conv.transposed:
                self._unsupported_op(func)
                return
            x, weight, bias = conv.x, conv.weight, conv.bias
            kernel = weight.shape[2:]
            fanout = weight.shape[0] // conv.groups
            synapses = fanout * prod(
                ceil(k / s) for k, s in zip(kernel, conv.stride, strict=True)
            )
            memory_fanout = fanout * prod(kernel)
            dense_uses = conv.dense_uses(out)
            samples = x.shape[0] if x.ndim == weight.ndim else 1
            kernel_addresses = samples * weight.shape[0] * prod(kernel)
            weight_size = weight.numel()
            convolution = True
        elif func in _MATRIX_OPS:
            operands = self.linear.operands(func, _matrix_args(func, args), kwargs)
            if operands is None or _has_scaled_operands(kwargs):
                self._unsupported_op(func)
                return
            x, weight, bias = operands
            synapses = memory_fanout = out.shape[-1] if weight.ndim > 1 else 1
            dense_uses = out.numel() * x.shape[-1]
            weight_size = x.shape[-1] * synapses
            kernel_addresses = 0
            convolution = False
        elif split_bias is not None:
            if _has_scaled_operands(kwargs):
                self._unsupported_op(func)
                return
            # Both parameter accesses use the capacity of this layer's SRAM.
            projection = self._projections[-1]
            projection.counts["ac"] += out.numel()
            projection.counts["read_params_bytes"] += out.numel() * word
            projection.params_capacity += split_bias.numel() * word
            if (
                "write_out_bytes" in projection.counts
                and not projection.consumed_by_neuron
            ):
                self._dense_outputs[out.untyped_storage()] = [projection]
            return
        else:
            if not neuron:
                self._unsupported_op(func)
            return

        steps = max(self._projection_steps(x, convolution), 1)
        out_bytes = out.numel() * word
        bias_uses = out.numel() if bias is not None else 0
        counts = {"ac": bias_uses}
        if is_binary_tensor(x):
            spikes = active_element_count(x)
            weight_uses = spikes * memory_fanout
            counts["synop"] = spikes * synapses
            counts["ac"] += counts["synop"]
            counts["acc_addr"] = weight_uses
            if convolution:
                counts["mac_addr"] = 2 * spikes
            input_reads = spikes
            capacity = self.fifo_capacity_elements * word
            counts["read_potential_bytes"] = counts["write_potential_bytes"] = (
                weight_uses * word
            )
        else:
            weight_uses = dense_uses
            counts["mac"] = dense_uses
            counts["acc_addr"] = x.numel() + out.numel() + kernel_addresses
            input_reads = dense_uses if convolution else x.numel()
            capacity = x.numel() * word // steps
            counts["write_out_bytes"] = out_bytes
        counts["read_in_bytes"] = input_reads * word
        counts["read_params_bytes"] = (weight_uses + bias_uses) * word
        params = weight_size + (bias.numel() if bias is not None else 0)
        projection = _ProjectionCall(
            func,
            counts,
            capacity,
            params * word,
            out_bytes // steps,
            consumed_by_neuron=neuron,
        )
        self._projections.append(projection)
        if "write_out_bytes" in counts and not neuron:
            self._dense_outputs[out.untyped_storage()] = [projection]

    def _unsupported_op(self, func):
        module = max(
            self.module_tracker.active_modules,
            key=lambda m: self.module_tracker._get_mod_name(m).count("."),
        )
        self._warn_or_raise_unsupported(
            module,
            f"Lemaire formulas do not support {type(module).__name__} operation {func}. "
            "Its energy is omitted.",
        )

    @contextmanager
    def profile(self, model):
        self._modules = set(model.modules())
        neurons = {node for node in self._modules if isinstance(node, _NEURON_BASES)}
        neuron_children = {
            child for node in neurons for child in node.modules() if child is not node
        }
        self.module_tracker._get_mod_name(model)

        def observe_neuron(module, inputs):
            if not self.module_tracker._on_profile_thread() or module not in neurons:
                return None
            if self._layers and self._layers[-1].module is module:
                return None
            self._enter_layer(module, inputs, {})

            def finish(result):
                outputs = result[0] if result is not None else None
                self._exit_layer(module, inputs, outputs)

            return finish

        def mark_root_execution(module, args, out):
            if (
                not self.module_tracker._on_profile_thread()
                or self.module_tracker.is_bw
            ):
                return
            if out is None and sys.exception() is not None:
                self.interrupted = True
            else:
                self.seen_execution = True

        with self, self.linear, ExitStack() as stack:
            stack.enter_context(
                model.register_forward_hook(mark_root_execution, always_call=True)
            )
            for module in self._modules:
                typ = type(module)
                if typ in _ZERO_COST_LEMAIRE_MODULES or (
                    typ in _EVAL_IDENTITY_LEMAIRE_MODULES and not module.training
                ):
                    continue
                if not isinstance(module, _NEURON_BASES):
                    if module in neuron_children:
                        continue
                    if getattr(module, "step_mode", "s") != "m" and any(
                        module.children()
                    ):
                        continue
                stack.enter_context(
                    module.register_forward_pre_hook(
                        self._enter_layer, with_kwargs=True
                    )
                )
                stack.enter_context(
                    module.register_forward_hook(self._exit_layer, always_call=True)
                )
            if neurons:
                stack.enter_context(_observe_functional_forward(observe_neuron))
            try:
                yield self
            finally:
                self._dense_outputs.clear()


class LemaireEnergyProfiler:
    def __init__(self, *, config: LemaireEnergyConfig | None = None):
        r"""
        .. rubric:: API Language

        :ref:`中文 <LemaireEnergyProfiler-cn>` |
        :ref:`English <LemaireEnergyProfiler-en>`

        ----

        .. _LemaireEnergyProfiler-cn:

        * **中文**

        按实际执行的 ATen 投影和 IF/LIF 神经元更新估计 Lemaire 前向能耗。
        模块和函数式投影共用计数规则。模块钩子提供时间步数和输出脉冲信息。

        对声明了多步模式的输入，稠密缓冲区和膜电位容量按一步内的整批样本计算，
        读写量按所有时间步累计。全连接层按公式（8）、（10）、（15）、（17）
        对每个输入脉冲计 ``N_out`` 次突触累加，省去公式（2）中额外的 ``N_in`` 因子。

        :param config: 能耗配置，若为 ``None`` 则使用默认配置
        :type config: LemaireEnergyConfig | None

        ----

        .. _LemaireEnergyProfiler-en:

        * **English**

        Estimate Lemaire inference energy from ATen projections and IF/LIF
        updates. Module and functional projections use the same formulas.
        Module hooks provide time steps and output spike information.

        For declared multi-step inputs, dense buffers and membrane potentials
        hold one batch at a time. Traffic sums over all steps. For fully connected
        layers, each input spike triggers ``N_out`` additions, following Eqs. (8),
        (10), (15) and (17) and omitting the extra ``N_in`` factor in Eq. (2).

        :param config: Energy configuration. If ``None``, uses the default configuration
        :type config: LemaireEnergyConfig | None
        """
        self.config = copy.deepcopy(config or LemaireEnergyConfig())
        self.lemaire_counter = _LemaireMode(self.config)
        self._model: nn.Module | None = None
        self._context = None

    def bind_model(self, model: nn.Module) -> None:
        r"""
        **API Language** - :ref:`中文 <LemaireEnergyProfiler.bind_model-cn>` |
        :ref:`English <LemaireEnergyProfiler.bind_model-en>`

        ----

        .. _LemaireEnergyProfiler.bind_model-cn:

        * **中文**

        绑定模型。分析器在执行前向传播时检查是否支持各个操作。

        :param model: 待分析模型
        :type model: torch.nn.Module
        :raises RuntimeError: 分析器处于活跃 context 时抛出

        ----

        .. _LemaireEnergyProfiler.bind_model-en:

        * **English**

        Bind a model. The profiler checks operation support during forward.

        :param model: Model to profile
        :type model: torch.nn.Module
        :raises RuntimeError: Raised while the profiler context is active
        """
        if self._context is not None:
            raise RuntimeError(
                "LemaireEnergyProfiler.bind_model() cannot run while profiling."
            )
        self._model = model

    def __enter__(self):
        if self._model is None:
            raise RuntimeError(
                "LemaireEnergyProfiler.bind_model() must be called before entering."
            )
        if self._context is not None:
            raise RuntimeError("LemaireEnergyProfiler is already active.")
        self.lemaire_counter = _LemaireMode(self.config)
        context = self.lemaire_counter.profile(self._model)
        context.__enter__()
        self._context = context
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            return self._context.__exit__(exc_type, exc, tb)
        finally:
            self._context = None
            if exc_type is not None:
                self.lemaire_counter.interrupted = True

    def get_report(self) -> LemaireEnergyReport:
        r"""
        **API Language** - :ref:`中文 <LemaireEnergyProfiler.get_report-cn>` |
        :ref:`English <LemaireEnergyProfiler.get_report-en>`

        ----

        .. _LemaireEnergyProfiler.get_report-cn:

        * **中文**

        返回最近一次运行的 Lemaire 能耗报告。

        :return: 能耗、计数、存储容量、告警和来源信息
        :rtype: LemaireEnergyReport
        :raises ValueError: 严格模式下上下文为空或执行中断。

        ----

        .. _LemaireEnergyProfiler.get_report-en:

        * **English**

        Return the Lemaire energy report for the latest run.

        :return: Energy, counts, storage capacities, warnings, and provenance
        :rtype: LemaireEnergyReport
        :raises ValueError: In strict mode, the context ran no bound module or
            execution was interrupted.
        """
        warnings_list = list(self.lemaire_counter.warnings)
        lifecycle_error: str | None = None
        if self.lemaire_counter.interrupted:
            lifecycle_error = "LemaireEnergyProfiler execution was interrupted."
        elif not self.lemaire_counter.seen_execution:
            lifecycle_error = "LemaireEnergyProfiler did not observe any execution."
        if lifecycle_error is not None:
            if self.config.strict:
                raise ValueError(lifecycle_error)
            warnings_list.append(lifecycle_error)
        cost = self.config.cost_config
        counts, buffers, memory_breakdown = self.lemaire_counter.summarize(cost)
        ops_pj = counts["ac"] * cost.e_add_pj + counts["mac"] * (
            cost.e_mul_pj + cost.e_add_pj
        )
        addressing_pj = counts["acc_addr"] * cost.e_add_pj + counts["mac_addr"] * (
            cost.e_mul_pj + cost.e_add_pj
        )
        inout_pj = memory_breakdown["inout_pj"]
        params_pj = memory_breakdown["params_pj"]
        potential_pj = memory_breakdown["potential_pj"]
        memory_pj = inout_pj + params_pj + potential_pj
        total_pj = ops_pj + addressing_pj + memory_pj
        return LemaireEnergyReport(
            total_pj=total_pj,
            breakdown_pj={
                "ops_pj": ops_pj,
                "addressing_pj": addressing_pj,
                "memory_pj": memory_pj,
                "inout_pj": inout_pj,
                "params_pj": params_pj,
                "potential_pj": potential_pj,
            },
            counts=counts,
            buffer_sizes_bytes=buffers,
            warnings=warnings_list,
            model_info=_LEMAIRE_MODEL_INFO,
            config=copy.deepcopy(self.config),
        )


def estimate_lemaire_energy(
    model: nn.Module,
    inputs: Any,
    *,
    config: LemaireEnergyConfig | None = None,
) -> LemaireEnergyReport:
    r"""
    .. rubric:: API Language

    :ref:`中文 <estimate_lemaire_energy-cn>` |
    :ref:`English <estimate_lemaire_energy-en>`

    ----

    .. _estimate_lemaire_energy-cn:

    * **中文**

    对一次前向推理执行 Lemaire 对齐的解析式能耗估计。
    OTTT 和 DPET 配对层须处于评估模式。训练时非严格模式会告警并省略投影能耗。

    :param model: 待分析的 PyTorch 模型
    :type model: torch.nn.Module

    :param inputs: 模型输入。如果为 ``tuple`` 或 ``list`` 则解包后传入 ``model(*inputs)``
    :type inputs: Any

    :param config: Lemaire 能耗配置，若为 ``None`` 则使用默认配置
    :type config: Optional[LemaireEnergyConfig]

    :return: Lemaire 对齐的解析式能耗报告
    :rtype: LemaireEnergyReport
    :raises ValueError: 严格模式下存在不支持的操作、模块或训练态配对层。

    ----

    .. _estimate_lemaire_energy-en:

    * **English**

    Run one forward inference pass and return a Lemaire-aligned analytical
    energy report. OTTT and DPET pairs require evaluation mode. In training
    mode, non-strict profiling warns and omits their projection energy.

    :param model: PyTorch model to profile
    :type model: torch.nn.Module

    :param inputs: input to the model. If it is a ``tuple`` or ``list``,
        it will be unpacked as ``model(*inputs)``
    :type inputs: Any

    :param config: Lemaire energy configuration. If ``None``, default config is used
    :type config: Optional[LemaireEnergyConfig]

    :return: Lemaire-aligned analytical energy report
    :rtype: LemaireEnergyReport
    :raises ValueError: Strict mode encounters an unsupported operation, module or an
        online pair in training mode.
    """

    profiler = LemaireEnergyProfiler(config=config)
    profiler.bind_model(model)
    with profiler, torch.no_grad():
        call_model(model, inputs)
    return profiler.get_report()
