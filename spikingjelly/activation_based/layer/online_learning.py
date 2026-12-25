from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import base, functional, neuron, surrogate
from .stateless_wrapper import Conv1d, Conv2d, Conv3d, Linear, WSConv2d, WSLinear

__all__ = ["OTTTLIF"]


class _TraceProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, trace, conv):
        ctx.save_for_backward(weight, trace)
        ctx.conv = conv
        if conv is None:
            return F.linear(x, weight, bias)
        convolution = (F.conv1d, F.conv2d, F.conv3d)[x.ndim - 3]
        return convolution(x, weight, bias, *conv)

    @staticmethod
    def backward(ctx, delta):
        weight, trace = ctx.saved_tensors
        needs_x, needs_weight, needs_bias = ctx.needs_input_grad[:3]
        if ctx.conv is None:
            dx = delta @ weight.to(delta.dtype) if needs_x else None
            rows = delta.flatten(0, -2)
            dw = rows.T @ trace.flatten(0, -2).to(delta.dtype) if needs_weight else None
            db = rows.sum(0) if needs_bias else None
        else:
            # The input gradient uses only the kernel and the input shape.
            stride, padding, dilation, groups = ctx.conv
            dx, dw, db = torch.ops.aten.convolution_backward(
                delta,
                trace.to(delta.dtype),
                weight.to(delta.dtype),
                None,
                stride,
                padding,
                dilation,
                False,
                [0] * len(stride),
                groups,
                (needs_x, needs_weight, needs_bias),
            )
        return dx, dw, db, None, None


class _ProjectedLIF(neuron.BaseNode, base.SingleStepModule):
    def __init__(self, projection, tau, decay_input, **kwargs):
        if type(projection) not in (
            nn.Linear,
            Linear,
            WSLinear,
            nn.Conv1d,
            Conv1d,
            nn.Conv2d,
            Conv2d,
            WSConv2d,
            nn.Conv3d,
            Conv3d,
        ):
            raise TypeError(
                f"Unsupported online projection: {type(projection).__name__}"
            )
        if getattr(projection, "step_mode", "s") != "s":
            raise ValueError("projection.step_mode must be 's'")
        if not isinstance(projection, nn.Linear):
            if projection.padding_mode != "zeros" or isinstance(
                projection.padding, str
            ):
                raise ValueError(
                    f"Expected numeric padding and padding_mode='zeros', got "
                    f"padding={projection.padding!r}, padding_mode={projection.padding_mode!r}"
                )
        if not tau > 1.0:
            raise ValueError(f"tau must be greater than 1, got {tau}")
        if not kwargs["v_threshold"] > 0:
            raise ValueError(
                f"v_threshold must be positive, got {kwargs['v_threshold']}"
            )
        super().__init__(**kwargs)
        self.projection = projection
        self.tau = tau
        self.decay_input = decay_input
        self.register_memory("trace", None)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, tau={self.tau}, decay_input={self.decay_input}"

    def _multi_step(self, inputs, states, store_v_seq, **kwargs):
        raise ValueError(f"{self._get_name()} only supports single-step execution.")

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        # Voltage has the shape and dtype of the current, known only after projection.
        return states

    def _project(self, x, trace):
        p = self.projection
        weight = p.get_weight() if isinstance(p, (WSLinear, WSConv2d)) else p.weight
        conv = (
            None
            if isinstance(p, nn.Linear)
            else (p.stride, p.padding, p.dilation, p.groups)
        )
        return _TraceProjection.apply(x, weight, p.bias, trace, conv)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        (x,) = inputs
        v, trace = states
        if x.ndim < 2 or (
            not isinstance(self.projection, nn.Linear)
            and x.ndim != self.projection.weight.ndim
        ):
            raise ValueError(
                f"Expected a batched projection input, got {tuple(x.shape)}"
            )
        if self.training:
            if trace is not None and trace.shape != x.shape:
                raise ValueError(
                    f"Trace shape {tuple(trace.shape)} does not match input {tuple(x.shape)}. "
                    "Call reset_net before changing input shape."
                )
            with torch.no_grad():
                trace = (
                    x.clone()
                    if trace is None
                    else torch.add(x, trace.to(x), alpha=1.0 - 1.0 / self.tau)
                )
            current = self._project(x, trace)
        else:
            current = self.projection(x)
        (v,) = super().materialize_states((current,), (v,), "s")
        spike, v = functional.lif_step(
            current,
            v.detach() if self.training else v,
            self.tau,
            self.decay_input,
            self.v_threshold,
            self.v_reset,
            self.surrogate_function if self.training else surrogate.heaviside,
            self.detach_reset,
        )
        return (spike,), (v, trace)


class OTTTLIF(_ProjectedLIF):
    def __init__(
        self,
        projection: nn.Module,
        *,
        tau: float = 2.0,
        decay_input: bool = False,
        v_threshold: float = 1.0,
        v_reset: Optional[float] = None,
        surrogate_function: Optional[surrogate.SurrogateFunctionBase] = None,
        detach_reset: bool = True,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <layer-ottt-lif-cn>` | :ref:`English <layer-ottt-lif-en>`

        ----

        .. _layer-ottt-lif-cn:

        * **中文**

        将投影与其直接驱动的 LIF 配对，执行一步 OTTT。输入为浮点张量，Linear
        使用 ``[N, ..., in_features]``，卷积使用 ``[N, C, *spatial]``。输出为与
        投影电流同形、同设备和同类型的脉冲张量。投影的单步子模块由本层统一调度。

        训练时用实际输入计算电流，只有权重梯度使用输入迹
        :math:`e_t=x_t+(1-1/\tau)e_{t-1}`。偏置和输入梯度使用当前步。
        读取上一步电压时断图。评估只更新电压。独立序列间调用
        :func:`~spikingjelly.activation_based.functional.reset_net`，恢复初始电压、
        清空 ``trace`` 和电压记录。训练时直接使用有效权重，不调用投影的前向钩子。

        :param projection: 保留原参数的 PyTorch 或 SpikingJelly Linear、Conv1d/2d/3d，
            或 WSLinear、WSConv2d。卷积限数值零填充，投影须为单步模式。
        :type projection: torch.nn.Module
        :param tau: 时间常数，单位为步，须大于 1，默认 2。
        :type tau: float
        :param decay_input: 是否将电流除以 ``tau``，默认不除。
        :type decay_input: bool
        :param v_threshold: 正的发放阈值，默认 1。
        :type v_threshold: float
        :param v_reset: 默认 ``None`` 表示零初值、软重置，否则为初值和硬重置电压。
        :type v_reset: Optional[float]
        :param surrogate_function: 默认为每个实例创建独立的 Sigmoid 替代函数。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: 重置时是否分离脉冲，默认 True。只影响本步重置后电压的梯度。
        :type detach_reset: bool
        :param step_mode: 仅支持单步 ``"s"`` ，也是默认值。
        :type step_mode: str
        :param store_v_seq: 是否追加重置后电压到 ``v_seq``，默认 False。开启时每步复制历史。
        :type store_v_seq: bool
        :raises TypeError: 投影类型不受支持。
        :raises ValueError: 步进模式、填充、时间常数、阈值或状态形状不符合要求。

        ----

        .. _layer-ottt-lif-en:

        * **English**

        Pair a projection with the LIF it drives for one OTTT step. Floating inputs
        have shape ``[N, ..., in_features]`` for Linear or ``[N, C, *spatial]`` for
        convolutions. The spike tensor matches the current's shape, device and dtype.
        This layer schedules the single-step projection.

        Training computes current from the actual input. Only the weight gradient
        uses the input trace :math:`e_t=x_t+(1-1/\tau)e_{t-1}`. Bias and input
        gradients are instantaneous. Training detaches the incoming voltage.
        Evaluation advances only voltage. Call
        :func:`~spikingjelly.activation_based.functional.reset_net` between independent
        sequences to restore the initial voltage and clear ``trace`` and voltage history.
        Training uses effective weights directly, bypassing projection forward hooks.

        :param projection: A single-step PyTorch or SpikingJelly Linear, Conv1d/2d/3d,
            WSLinear or WSConv2d. Parameters are retained. Only numeric zero padding
            is supported for convolutions.
        :type projection: torch.nn.Module
        :param tau: Time constant in steps, greater than 1. Default 2.
        :type tau: float
        :param decay_input: Divide the current by ``tau`` if True. Default False.
        :type decay_input: bool
        :param v_threshold: Positive firing threshold. Default 1.
        :type v_threshold: float
        :param v_reset: ``None`` (default) starts at zero and uses soft reset. A float
            sets the initial and hard-reset voltage.
        :type v_reset: Optional[float]
        :param surrogate_function: ``None`` (default) creates a fresh Sigmoid surrogate.
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: Detach the spike during reset (default True). Only affects
            gradients through this step's post-reset voltage.
        :type detach_reset: bool
        :param step_mode: Only single-step ``"s"`` (default) is supported.
        :type step_mode: str
        :param store_v_seq: Append post-reset voltage to ``v_seq`` (default False).
            Enabling this copies the history every step.
        :type store_v_seq: bool
        :raises TypeError: The projection type is unsupported.
        :raises ValueError: Invalid step mode, padding, time constant, threshold or state shape.
        """
        super().__init__(
            projection,
            tau,
            decay_input,
            v_threshold=v_threshold,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
            step_mode=step_mode,
            store_v_seq=store_v_seq,
        )
