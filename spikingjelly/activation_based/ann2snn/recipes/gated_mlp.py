"""Cumulative-current conversion of bias-free SiLU gated MLPs."""

from typing import TYPE_CHECKING, Dict, Iterable, Tuple

import torch
from torch import nn

from ... import base
from ...neuron import STBIFNode
from .._rotation import hadamard4096
from .base import ModuleConversionRecipe

__all__ = ["GatedMLPRecipe", "GatedMLPSNN", "calibrate_gated_mlp"]

if TYPE_CHECKING:
    from ..converter import ModuleConverter


def _validate_source(source: nn.Module) -> None:
    layers = [getattr(source, name) for name in ("gate_proj", "up_proj", "down_proj")]
    if any(
        not isinstance(layer, nn.Linear) or layer.bias is not None for layer in layers
    ):
        raise ValueError("Expected bias-free gate/up/down Linear projections")
    gate, up, down = layers
    if (
        gate.weight.shape != up.weight.shape
        or down.in_features != up.out_features
        or down.out_features != up.in_features
    ):
        raise ValueError("Inconsistent gated MLP geometry")
    if (
        not isinstance(source.act_fn, nn.SiLU)
        and type(source.act_fn).__name__ != "SiLUActivation"
    ):
        raise ValueError("Expected the original SiLU activation")


def _threshold(value: torch.Tensor, width: int) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float32).detach().clone()
    if value.numel() == 1:
        value = value.expand(width).clone()
    if (
        value.shape != (width,)
        or not torch.isfinite(value).all()
        or not (value > 0).all()
    ):
        raise ValueError(f"Expected {width} positive finite threshold channels")
    return value


class GatedMLPSNN(base.MemoryModule):
    def __init__(
        self,
        source: nn.Module,
        input_scale: torch.Tensor,
        product_scale: torch.Tensor,
        step_mode: str = "s",
        product_basis: str = "native",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN-cn>` | :ref:`English <GatedMLPSNN-en>`

        ----

        .. _GatedMLPSNN-cn:

        * **中文**

        带独立脉冲状态和调度的 SiLU 门控 MLP。输入输出为累计电流，内部使用
        [-16,15] 计数及 signed {-1,0,1} 事件。投影沿用源参数，FP32 累积。
        源权重应在推理中冻结。状态不进入 state_dict，脉冲分段保留状态。

        :param source: 有 gate_proj、up_proj、down_proj、act_fn 的无偏置 SiLU MLP。
        :type source: torch.nn.Module
        :param input_scale: 正的有限标量或每输入通道阈值。
        :type input_scale: torch.Tensor
        :param product_scale: 正的有限标量或每中间通道阈值。
        :type product_scale: torch.Tensor
        :param step_mode: s 输入 [B,L,H]，m 输入 [T,B,L,H]，默认 s。
        :type step_mode: str
        :param product_basis: native 或 hadamard4096；后者要求三块 4096 通道及已补偿 down 权重。
        :type product_basis: str
        :raises ValueError: 几何、激活、阈值或步模式无效。

        ----

        .. _GatedMLPSNN-en:

        * **English**

        SiLU gated MLP with its own pulse state and scheduling. Inputs/outputs
        are cumulative currents; internal counts are [-16,15] with signed
        {-1,0,1} events. It shares immutable source projections and accumulates
        in FP32. State is excluded from state_dict and retained across T segments.

        :param source: Bias-free SiLU MLP with gate/up/down projections and act_fn.
        :type source: torch.nn.Module
        :param input_scale: Positive finite scalar or input-channel thresholds.
        :type input_scale: torch.Tensor
        :param product_scale: Positive finite scalar or intermediate thresholds.
        :type product_scale: torch.Tensor
        :param step_mode: s accepts [B,L,H], m accepts [T,B,L,H]; default s.
        :type step_mode: str
        :param product_basis: native or hadamard4096; the latter requires three
            4096-channel blocks and compensated down weights.
        :type product_basis: str
        :raises ValueError: Invalid geometry, activation, thresholds, or step mode.
        """
        super().__init__()
        _validate_source(source)
        self.step_mode = step_mode
        if product_basis not in ("native", "hadamard4096"):
            raise ValueError("Unknown product basis")
        if product_basis == "hadamard4096" and source.up_proj.out_features != 12288:
            raise ValueError("Hadamard products require three 4096-channel blocks")
        self.product_basis = product_basis
        self.gate_proj = source.gate_proj
        self.up_proj = source.up_proj
        self.down_proj = source.down_proj
        self.act_fn = source.act_fn
        device = source.gate_proj.weight.device
        self.register_buffer(
            "input_scale",
            _threshold(input_scale, source.up_proj.in_features).to(device),
        )
        self.register_buffer(
            "product_scale",
            _threshold(product_scale, source.up_proj.out_features).to(device),
        )
        self.input_node = STBIFNode(1.0, level=32, pos_max=15, neg_min=-16).to(device)
        self.product_node = STBIFNode(1.0, level=32, pos_max=15, neg_min=-16).to(device)
        for name in (
            "previous_input",
            "pre_accumulator",
            "previous_product_target",
            "output_accumulator",
        ):
            self.register_memory(name, None)
        self.eval()

    def reset(self) -> None:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN.reset-cn>` | :ref:`English <GatedMLPSNN.reset-en>`

        .. _GatedMLPSNN.reset-cn:

        **中文：** 清空此块和两个神经元的脉冲状态，保留参数和校准阈值。

        .. _GatedMLPSNN.reset-en:

        **English:** Clear this block's pulse state and both neurons, preserving
        parameters and calibrated thresholds.
        """
        super().reset()
        self.input_node.reset()
        self.product_node.reset()

    @torch.no_grad()
    def single_step_forward(self, current: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN.single-cn>` | :ref:`English <GatedMLPSNN.single-en>`

        .. _GatedMLPSNN.single-cn:

        **中文：** 从累计输入产生本步事件并返回累计输出，更新此块状态。

        :param current: [B,L,H] 浮点累计输入，与投影设备一致。
        :type current: torch.Tensor
        :return: 同形状和输入 dtype 的累计输出。
        :rtype: torch.Tensor
        :raises ValueError: 输入不是三维、通道错误或块处于训练模式。

        .. _GatedMLPSNN.single-en:

        **English:** Emit this pulse's events from cumulative input, return the
        cumulative output and update the block's state.

        :param current: Floating cumulative [B,L,H] input on the projection device.
        :type current: torch.Tensor
        :return: Cumulative output with the input shape and dtype.
        :rtype: torch.Tensor
        :raises ValueError: Non-3D input, wrong channels, or training mode.
        """
        if (
            self.training
            or current.ndim != 3
            or current.shape[-1] != self.up_proj.in_features
        ):
            raise ValueError("Expected eval cumulative [B,L,H] input")
        dtype = current.dtype
        current = current.float()
        delta = (
            current if self.previous_input is None else current - self.previous_input
        )
        self.previous_input = current
        spikes = (
            self.input_node.single_step_forward(delta / self.input_scale)
            * self.input_scale
        )
        spikes = spikes.to(self.gate_proj.weight.dtype)
        projected = torch.cat(
            (self.gate_proj(spikes), self.up_proj(spikes)), -1
        ).float()
        self.pre_accumulator = (
            projected
            if self.pre_accumulator is None
            else self.pre_accumulator + projected
        )
        width = self.up_proj.out_features
        active = self.act_fn(
            self.pre_accumulator[..., :width]
            .to(self.gate_proj.weight.dtype)
            .contiguous()
        )
        gate = (
            self.pre_accumulator[..., width:]
            .to(self.gate_proj.weight.dtype)
            .contiguous()
        )
        target = (active * gate).float()
        if self.product_basis == "hadamard4096":
            shape = target.shape
            target = hadamard4096(target.reshape(*shape[:-1], 3, 4096)).reshape(shape)
        previous = self.previous_product_target
        self.previous_product_target = target
        change = target if previous is None else target - previous
        events = (
            self.product_node.single_step_forward(change / self.product_scale)
            * self.product_scale
        )
        projected = self.down_proj(events.to(self.down_proj.weight.dtype)).float()
        self.output_accumulator = (
            projected
            if self.output_accumulator is None
            else self.output_accumulator + projected
        )
        return self.output_accumulator.to(dtype)

    def multi_step_forward(self, current: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN.multi-cn>` | :ref:`English <GatedMLPSNN.multi-en>`

        .. _GatedMLPSNN.multi-cn:

        **中文：** 按原顺序执行每个脉冲，保留全部累计输出及跨分段状态。

        :param current: 非空 [T,B,L,H] 累计电流序列。
        :type current: torch.Tensor
        :return: 相同形状的累计输出序列。
        :rtype: torch.Tensor
        :raises ValueError: 序列维度错误或 T 为零。

        .. _GatedMLPSNN.multi-en:

        **English:** Execute pulses in order, retaining all cumulative outputs
        and state across calls.

        :param current: Nonempty [T,B,L,H] cumulative-current sequence.
        :type current: torch.Tensor
        :return: Cumulative outputs with the same shape.
        :rtype: torch.Tensor
        :raises ValueError: Invalid dimensions or an empty time axis.
        """
        if current.ndim != 4 or current.shape[0] == 0:
            raise ValueError("Expected nonempty cumulative [T,B,L,H] input")
        return torch.stack([self.single_step_forward(value) for value in current])

    def get_extra_state(self) -> Dict[str, object]:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN.get_extra_state-cn>` | :ref:`English <GatedMLPSNN.get_extra_state-en>`

        ----

        .. _GatedMLPSNN.get_extra_state-cn:

        * **中文**

        返回 state_dict 的不可变编码契约，不含脉冲状态。

        :return: 格式版本、乘积基和源权重 dtype。
        :rtype: Dict[str, object]

        ----

        .. _GatedMLPSNN.get_extra_state-en:

        * **English**

        Return the immutable encoding contract for state_dict,
        excluding pulse state.

        :return: Format version, product basis and source weight dtype.
        :rtype: Dict[str, object]
        """
        return dict(
            format_version=1,
            product_basis=self.product_basis,
            source_dtype=str(self.gate_proj.weight.dtype),
        )

    def set_extra_state(self, state: Dict[str, object]) -> None:
        r"""
        **API Language** - :ref:`中文 <GatedMLPSNN.set_extra_state-cn>` | :ref:`English <GatedMLPSNN.set_extra_state-en>`

        ----

        .. _GatedMLPSNN.set_extra_state-cn:

        * **中文**

        拒绝与此结构、数值精度或格式不一致的编码元数据。

        :param state: get_extra_state 生成的权重契约。
        :type state: Dict[str, object]
        :raises ValueError: 元数据缺失或不一致。

        ----

        .. _GatedMLPSNN.set_extra_state-en:

        * **English**

        Reject encoding metadata inconsistent with the constructed
        architecture, precision or format.

        :param state: Weight contract produced by get_extra_state.
        :type state: Dict[str, object]
        :raises ValueError: Missing or inconsistent metadata.
        """
        if state != self.get_extra_state():
            raise ValueError("Incompatible gated MLP encoding metadata")


class GatedMLPRecipe(ModuleConversionRecipe):
    def __init__(
        self,
        input_scale: torch.Tensor,
        product_scale: torch.Tensor,
        product_basis: str = "native",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <GatedMLPRecipe-cn>` | :ref:`English <GatedMLPRecipe-en>`

        .. _GatedMLPRecipe-cn:

        **中文：** 用已校准的两个阈值端口转换 SiLU 门控 MLP。

        :param input_scale: 正标量或输入通道阈值，转换时按源几何验证。
        :type input_scale: torch.Tensor
        :param product_scale: 正标量或中间通道阈值，转换时按源几何验证。
        :type product_scale: torch.Tensor
        :param product_basis: native 或 hadamard4096，默认 native。
        :type product_basis: str

        .. _GatedMLPRecipe-en:

        **English:** Convert a SiLU gated MLP using two calibrated threshold ports.

        :param input_scale: Positive scalar or input-channel thresholds, validated
            against source geometry during conversion.
        :type input_scale: torch.Tensor
        :param product_scale: Positive scalar or intermediate thresholds, validated
            against source geometry during conversion.
        :type product_scale: torch.Tensor
        :param product_basis: native or hadamard4096, default native.
        :type product_basis: str
        """
        self.input_scale = torch.as_tensor(input_scale).detach().clone()
        self.product_scale = torch.as_tensor(product_scale).detach().clone()
        self.product_basis = product_basis

    def convert_module(
        self, converter: "ModuleConverter", ann: nn.Module
    ) -> GatedMLPSNN:
        r"""
        **API Language** - :ref:`中文 <GatedMLPRecipe.convert-cn>` | :ref:`English <GatedMLPRecipe.convert-en>`

        .. _GatedMLPRecipe.convert-cn:

        **中文：** 保留源 SiLU 和权重，返回带独立状态的原生 MLP。

        :param converter: 框架 module-tree 执行器。
        :type converter: ModuleConverter
        :param ann: 原始无偏置 SiLU 门控 MLP。
        :type ann: torch.nn.Module
        :return: 累计输入输出的事件 MLP。
        :rtype: GatedMLPSNN

        .. _GatedMLPRecipe.convert-en:

        **English:** Preserve source SiLU and weights and return a native stateful MLP.

        :param converter: Framework module-tree converter.
        :type converter: ModuleConverter
        :param ann: Original bias-free SiLU gated MLP.
        :type ann: torch.nn.Module
        :return: Event MLP with cumulative inputs and outputs.
        :rtype: GatedMLPSNN
        """
        return GatedMLPSNN(
            ann, self.input_scale, self.product_scale, product_basis=self.product_basis
        )


@torch.no_grad()
def calibrate_gated_mlp(
    source: nn.Module, samples: "Iterable[torch.Tensor]"
) -> "Tuple[torch.Tensor, torch.Tensor]":
    r"""
    **API Language** - :ref:`中文 <calibrate_gated_mlp-cn>` | :ref:`English <calibrate_gated_mlp-en>`

    .. _calibrate_gated_mlp-cn:

    **中文：** 从无标签输入的逐通道绝对最大值生成输入和 SiLU 乘积阈值。
    阈值为 max(maximum,1e-5)*1.25/16。调用方应在输入中去除 padding，
    并保留数据身份。此函数不改变源参数，不进行质量选择。

    :param source: 无偏置 SiLU 门控 MLP。
    :type source: torch.nn.Module
    :param samples: 源投影设备和 dtype 上的非空 [B,L,H] 无标签样本序列。
    :type samples: Iterable[torch.Tensor]
    :return: FP32 输入通道阈值及中间乘积通道阈值。
    :rtype: Tuple[torch.Tensor, torch.Tensor]
    :raises ValueError: 数据为空、输入维度或源模型无效。

    .. _calibrate_gated_mlp-en:

    **English:** Fit input and SiLU-product thresholds from per-channel absolute
    maxima of label-free inputs, using max(maximum,1e-5)*1.25/16. Callers remove
    padding and preserve data identities. Parameters are unchanged, with no task
    quality selection.

    :param source: Bias-free SiLU gated MLP.
    :type source: torch.nn.Module
    :param samples: Nonempty [B,L,H] label-free samples on the source projection
        device and dtype.
    :type samples: Iterable[torch.Tensor]
    :return: FP32 input-channel and intermediate-product thresholds.
    :rtype: Tuple[torch.Tensor, torch.Tensor]
    :raises ValueError: Empty data, invalid dimensions, or an invalid source.
    """
    _validate_source(source)
    maxima = None
    for current in samples:
        if (
            current.ndim != 3
            or 0 in current.shape
            or current.shape[-1] != source.up_proj.in_features
        ):
            raise ValueError("Expected nonempty [B,L,H] calibration input")
        product = source.act_fn(source.gate_proj(current)) * source.up_proj(current)
        observed = [value.float().abs().amax((0, 1)) for value in (current, product)]
        maxima = (
            observed
            if maxima is None
            else [torch.maximum(a, b) for a, b in zip(maxima, observed)]
        )
    if maxima is None:
        raise ValueError("Calibration data is empty")
    scales = tuple(value.clamp_min(1e-5) * (1.25 / 16) for value in maxima)
    return _threshold(scales[0], source.up_proj.in_features), _threshold(
        scales[1], source.up_proj.out_features
    )
