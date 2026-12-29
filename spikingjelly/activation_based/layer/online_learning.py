import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import base, functional, neuron, surrogate
from ..functional.neuron import _lif_step_with_charge
from .stateless_wrapper import Conv1d, Conv2d, Conv3d, Linear, WSConv2d, WSLinear

__all__ = ["OTTTProjLIF", "DPETProjLIF"]


class _TraceProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, trace, bias_trace, conv):
        ctx.save_for_backward(weight, trace, bias_trace)
        ctx.conv = conv
        if conv is None:
            return F.linear(x, weight, bias)
        convolution = (F.conv1d, F.conv2d, F.conv3d)[x.ndim - 3]
        return convolution(x, weight, bias, *conv)

    @staticmethod
    def backward(ctx, delta):
        weight, trace, bias_trace = ctx.saved_tensors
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
                [weight.size(0)] if needs_bias else None,
                stride,
                padding,
                dilation,
                False,
                [0] * len(stride),
                groups,
                (needs_x, needs_weight, needs_bias),
            )
        if db is not None and bias_trace is not None:
            db = db.to(bias_trace.dtype) * bias_trace
        return dx, dw, db, None, None, None


class _ProjectedLIF(neuron.BaseNode, base.SingleStepModule):
    _set_step_mode_visits_children = False

    def __init__(self, projection, tau, decay_input, v_threshold, v_reset, **kwargs):
        # A subclass can change the forward map and invalidate the trace Jacobian.
        if type(projection) in (
            nn.Conv1d,
            Conv1d,
            nn.Conv2d,
            Conv2d,
            WSConv2d,
            nn.Conv3d,
            Conv3d,
        ):
            if projection.padding_mode != "zeros" or isinstance(
                projection.padding, str
            ):
                raise ValueError(
                    f"Expected numeric padding and padding_mode='zeros', got "
                    f"padding={projection.padding!r}, "
                    f"padding_mode={projection.padding_mode!r}"
                )
        elif type(projection) not in (nn.Linear, Linear, WSLinear):
            raise TypeError(
                f"Unsupported online projection: {type(projection).__name__}"
            )
        if getattr(projection, "step_mode", "s") != "s":
            raise ValueError("projection.step_mode must be 's'")
        if not math.isfinite(tau) or tau <= 1:
            raise ValueError(f"tau must be finite and greater than 1, got {tau}")
        if not math.isfinite(v_threshold) or v_threshold <= 0:
            raise ValueError(
                f"v_threshold must be finite and positive, got {v_threshold}"
            )
        if v_reset is not None and not math.isfinite(v_reset):
            raise ValueError(f"v_reset must be finite or None, got {v_reset}")
        super().__init__(
            v_threshold=float(v_threshold),
            v_reset=None if v_reset is None else float(v_reset),
            **kwargs,
        )
        base._check_stateless(projection, "projection")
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

    def _project(self, x, trace, bias_trace=None):
        p = self.projection
        weight = p.get_weight() if isinstance(p, (WSLinear, WSConv2d)) else p.weight
        conv = (
            None
            if isinstance(p, nn.Linear)
            else (p.stride, p.padding, p.dilation, p.groups)
        )
        return _TraceProjection.apply(x, weight, p.bias, trace, bias_trace, conv)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <projected-lif-step-cn>` | :ref:`English <projected-lif-step-en>`

        ----

        .. _projected-lif-step-cn:

        * **中文**

        用显式状态计算一步投影和 LIF 动力学。训练时更新资格迹并分离步前电压，
        评估时仅更新电压。输入状态、模块登记记忆及 ``v_seq`` 均不被改写。

        :param inputs: 单元素元组 ``(x,)``。浮点张量 ``x`` 非空，Linear 输入为
            ``[N, ..., in_features]``，卷积输入为 ``[N, C, *spatial]``。
            设备和类型须与投影运算兼容。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 按登记顺序传入完整状态。OTTT 为 ``(v, trace)``，DPET 为
            ``(v, trace, phi_next)``，有投影偏置时追加标量 ``bias_trace``。
            ``v`` 初始为浮点数，初始化后与投影输出同形。``trace`` 与输入同形，
            ``phi_next`` 为 ``[N]``；所有迹初始为 ``None``。
            附加登记状态排在末尾并原样传回。
        :type states: tuple[object, ...]
        :param kwargs: 保留的关键字参数，当前实现忽略它们。
        :type kwargs: object
        :return: ``((spike,), next_states)``。脉冲与投影电流同形、同设备及类型。
            新状态顺序不变，评估时迹保持传入值。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 状态数量、形状或布局无效，输入为空或维数无效，
            或投影步进模式及 DPET 替代函数配置无效。
        :raises TypeError: DPET 替代函数类型不受支持。

        ----

        .. _projected-lif-step-en:

        * **English**

        Compute one projection and LIF step from explicit states. Training updates
        eligibility traces and detaches incoming voltage. Evaluation advances only
        voltage. Input states, registered module memories and ``v_seq`` stay intact.

        :param inputs: One-element tuple ``(x,)`` containing a nonempty floating
            tensor. Linear takes ``[N, ..., in_features]`` and convolutions take
            ``[N, C, *spatial]``. Device and dtype must support the projection.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: Full state tuple in registration order. OTTT uses
            ``(v, trace)`` and DPET uses ``(v, trace, phi_next)``, followed by a
            scalar ``bias_trace`` when the projection has a bias. Voltage starts
            as a float and materializes with the projection output shape.
            ``trace`` matches the input shape and ``phi_next`` has shape ``[N]``.
            All traces start as ``None``. Additional registered states follow
            these slots and pass through unchanged.
        :type states: tuple[object, ...]
        :param kwargs: Reserved keyword arguments, currently ignored.
        :type kwargs: object
        :return: ``((spike,), next_states)``. Spikes match the projected current's
            shape, device and dtype. State order is preserved. Evaluation keeps
            the supplied traces unchanged.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: Invalid state count, shape or layout, empty input or
            invalid input dimensions, projection step mode or DPET surrogate settings.
        :raises TypeError: Unsupported DPET surrogate type.
        """
        if len(states) != len(self._memories):
            raise ValueError(
                f"{self._get_name()} expected {len(self._memories)} states, "
                f"but got {len(states)}."
            )
        (x,) = inputs
        p = self.projection
        if x.ndim < 2 or x.numel() == 0:
            raise ValueError(
                f"Expected a nonempty batched projection input, got {tuple(x.shape)}"
            )
        if not isinstance(p, nn.Linear) and x.ndim != p.weight.ndim:
            raise ValueError(
                f"Expected {p.weight.ndim}D convolution input, got {x.ndim}D"
            )
        if getattr(p, "step_mode", "s") != "s":
            raise ValueError("projection.step_mode must be 's'")
        self._check_history(x, states)
        if self.training:
            return self._training_step(x, states)
        spike, v = self._lif_step(p(x), states)
        return (spike,), (v, *states[1:])

    def _check_history(self, x, states):
        trace = states[1]
        if trace is None:
            return
        if not isinstance(trace, torch.Tensor):
            raise ValueError("trace must be a tensor or None")
        if trace.shape != x.shape:
            raise ValueError(
                f"Trace shape {tuple(trace.shape)} does not match input {tuple(x.shape)}. "
                "Call reset_net before changing input shape."
            )

    def _voltage(self, current, states):
        v = super().materialize_states((current,), states, "s")[0]
        if self.training and isinstance(states[0], torch.Tensor):
            return v.detach()
        return v

    def _lif_step(self, current, states):
        return functional.lif_step(
            current,
            self._voltage(current, states),
            self.tau,
            self.decay_input,
            self.v_threshold,
            self.v_reset,
            self.surrogate_function if self.training else surrogate.heaviside,
            self.detach_reset,
        )


class OTTTProjLIF(_ProjectedLIF):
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
        **API Language** - :ref:`中文 <layer-ottt-proj-lif-cn>` |
        :ref:`English <layer-ottt-proj-lif-en>`

        ----

        .. _layer-ottt-proj-lif-cn:

        * **中文**

        将投影与其直接驱动的 LIF 配对，执行一步 OTTT。输入为非空浮点张量，Linear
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
        :param tau: 有限时间常数，单位为步，须大于 1，默认 2。
        :type tau: float
        :param decay_input: 是否将电流除以 ``tau``，默认不除。
        :type decay_input: bool
        :param v_threshold: 有限正发放阈值，默认 1。
        :type v_threshold: float
        :param v_reset: 默认 ``None`` 表示零初值、软重置，否则为初值和硬重置电压。
        :type v_reset: Optional[float]
        :param surrogate_function: 默认为每个实例创建独立的 Sigmoid 替代函数。
        :type surrogate_function: Optional[surrogate.SurrogateFunctionBase]
        :param detach_reset: 重置时是否分离脉冲，默认 True。只影响本步重置后电压的梯度。
        :type detach_reset: bool
        :param step_mode: 仅支持默认的单步模式 ``"s"``。
        :type step_mode: str
        :param store_v_seq: 记录重置后电压，默认 False。开启时每步复制 ``v_seq``。
        :type store_v_seq: bool
        :raises TypeError: 投影类型不受支持，或投影、替代函数持有时间状态。
        :raises ValueError: 步进模式、填充、时间常数、
            阈值、状态数量或形状无效。

        ----

        .. _layer-ottt-proj-lif-en:

        * **English**

        Pair a projection with its LIF for one OTTT step. Nonempty floating inputs
        have shape ``[N, ..., in_features]`` for Linear or ``[N, C, *spatial]`` for
        convolutions. The spike tensor matches the current's shape, device and dtype.
        This layer schedules the single-step projection.

        Training computes current from the actual input. Only the weight gradient
        uses the input trace :math:`e_t=x_t+(1-1/\tau)e_{t-1}`. Bias and input
        gradients are instantaneous. Training detaches the incoming voltage.
        Evaluation advances only voltage. Call
        :func:`~spikingjelly.activation_based.functional.reset_net` between independent
        sequences to restore voltage and clear ``trace`` and voltage history.
        Training uses effective weights directly, bypassing projection forward hooks.

        :param projection: A single-step PyTorch or SpikingJelly Linear, Conv1d/2d/3d,
            WSLinear or WSConv2d. Parameters are retained. Only numeric zero padding
            is supported for convolutions.
        :type projection: torch.nn.Module
        :param tau: Finite time constant in steps, greater than 1. Default 2.
        :type tau: float
        :param decay_input: Divide the current by ``tau`` if True. Default False.
        :type decay_input: bool
        :param v_threshold: Finite positive firing threshold. Default 1.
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
        :raises TypeError: Unsupported projection type, or a projection or surrogate
            that owns temporal state.
        :raises ValueError: Invalid step mode, padding,
            tau, voltage, state count or shape.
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

    def _training_step(self, x, states):
        trace = states[1]
        with torch.no_grad():
            trace = (
                x.clone()
                if trace is None
                else torch.add(x, trace.to(x), alpha=1.0 - 1.0 / self.tau)
            )
        spike, v = self._lif_step(self._project(x, trace), states)
        return (spike,), (v, trace, *states[2:])


class DPETProjLIF(_ProjectedLIF):
    def __init__(
        self,
        projection: nn.Module,
        *,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        surrogate_function: Optional[surrogate.Sigmoid] = None,
        step_mode: str = "s",
        store_v_seq: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <layer-dpet-proj-lif-cn>` |
        :ref:`English <layer-dpet-proj-lif-en>`

        ----

        .. _layer-dpet-proj-lif-cn:

        * **中文**

        将投影与软重置 LIF 配对，执行一步动态投影资格迹（DPET）学习。
        非空浮点输入形状为 ``[N, ..., in_features]`` 或 ``[N, C, *spatial]``。
        电流直接参与充电，不除以 ``tau``。输出脉冲与电流同形、同设备、同类型。

        训练时从本步放电前电压计算下一步的每样本衰减 ``phi_next``。
        权重梯度使用输入迹 ``trace``。有偏置时，标量 ``bias_trace`` 用本地批次的
        平均衰减更新，因此梯度可能随分批方式变化。输入梯度只经过当前步。
        偏置迹在输入设备上更新，FP64 输入使用 FP64，其余使用 FP32。
        偏置迹在构造时登记。给投影添加或移除偏置后须重新构造配对层。
        迹始终断图，训练时直接使用有效权重，跳过投影前向钩子。
        评估只更新电压。独立序列间调用
        :func:`~spikingjelly.activation_based.functional.reset_net` 清零电压并清空迹和历史。

        :param projection: 单步 PyTorch 或 SpikingJelly Linear、Conv1d/2d/3d，
            或 WSLinear、WSConv2d。保留原参数。卷积限数值零填充。
        :type projection: torch.nn.Module
        :param tau: 有限时间常数，单位为步，须大于 1，默认 2。
        :type tau: float
        :param v_threshold: 有限正发放阈值，默认 1。
        :type v_threshold: float
        :param surrogate_function: 脉冲模式 Sigmoid，梯度和衰减共用相同的斜率。
            斜率须为有限正数。默认 ``None`` 时新建斜率为 4 的实例。
        :type surrogate_function: Optional[surrogate.Sigmoid]
        :param step_mode: 仅支持默认的单步模式 ``"s"``。
        :type step_mode: str
        :param store_v_seq: 记录重置后电压，默认 False。开启时每步复制 ``v_seq``。
        :type store_v_seq: bool
        :raises TypeError: 投影或替代函数类型不受支持或持有时间状态。
        :raises ValueError: 步进模式、填充、时间常数、
            阈值、状态数量、形状或替代函数配置无效，或构造后增删了投影偏置。

        ----

        .. _layer-dpet-proj-lif-en:

        * **English**

        Pair a projection with a soft-reset LIF for one step of Dynamics-Projected
        Eligibility Traces (DPET). Nonempty floating inputs have shape
        ``[N, ..., in_features]`` for Linear or ``[N, C, *spatial]`` for convolutions.
        Charging adds the current without dividing by ``tau``. Spikes match the
        current's shape, device and dtype.

        Training computes the next per-sample decay ``phi_next`` from the voltage
        before firing. The weight gradient uses the input trace ``trace``. A bias, if
        present, uses a scalar ``bias_trace`` updated with the local batch mean decay,
        so batch partitioning can affect gradients. Input gradients are instantaneous.
        Bias traces update on the input device in FP64 for FP64 inputs,
        otherwise in FP32. Adding or removing a projection bias requires a new
        pair because the bias trace is registered at construction.
        Traces are detached. Training uses effective weights directly, bypassing
        projection forward hooks. Evaluation advances only voltage. Call
        :func:`~spikingjelly.activation_based.functional.reset_net` between independent
        sequences to zero the voltage and clear all traces and history.

        :param projection: Single-step PyTorch or SpikingJelly Linear, Conv1d/2d/3d,
            WSLinear or WSConv2d. Parameters are retained. Only numeric zero padding
            is supported for convolutions.
        :type projection: torch.nn.Module
        :param tau: Finite time constant in steps, greater than 1. Default 2.
        :type tau: float
        :param v_threshold: Finite positive firing threshold. Default 1.
        :type v_threshold: float
        :param surrogate_function: Spiking Sigmoid. Gradients and decay use the same
            finite positive slope. ``None`` (default) creates a fresh instance with slope 4.
        :type surrogate_function: Optional[surrogate.Sigmoid]
        :param step_mode: Only single-step ``"s"`` (default) is supported.
        :type step_mode: str
        :param store_v_seq: Append post-reset voltage to ``v_seq`` (default False).
            Enabling this copies the history every step.
        :type store_v_seq: bool
        :raises TypeError: Unsupported or stateful projection or surrogate.
        :raises ValueError: Invalid surrogate settings, step mode, padding, time
            constant, threshold, state count or shape, or a bias added or removed
            after construction.
        """
        super().__init__(
            projection,
            tau,
            False,
            v_threshold=v_threshold,
            v_reset=None,
            surrogate_function=surrogate_function,
            detach_reset=False,
            step_mode=step_mode,
            store_v_seq=store_v_seq,
        )
        self._check_surrogate()
        self.register_memory("phi_next", None)
        if projection.bias is not None:
            self.register_memory("bias_trace", None)

    def _check_surrogate(self):
        sg = self.surrogate_function
        if type(sg) is not surrogate.Sigmoid:
            raise TypeError("DPETProjLIF requires a Sigmoid surrogate")
        if not sg.spiking:
            raise ValueError("DPETProjLIF requires Sigmoid(spiking=True)")
        if not math.isfinite(sg.alpha) or sg.alpha <= 0:
            raise ValueError(
                f"Sigmoid alpha must be finite and positive, got {sg.alpha}"
            )

    def _check_history(self, x, states):
        super()._check_history(x, states)
        trace, phi = states[1:3]
        biased = "bias_trace" in self._memories
        if biased != (self.projection.bias is not None):
            raise ValueError(
                "Rebuild DPETProjLIF after adding or removing a projection bias"
            )
        bias_trace = states[3] if biased else None
        if trace is None:
            if phi is not None or bias_trace is not None:
                raise ValueError(
                    "DPET traces and phi_next must be initialized together"
                )
        elif not isinstance(phi, torch.Tensor) or phi.shape != (x.size(0),):
            raise ValueError(f"phi_next must have shape {(x.size(0),)}")
        elif biased and (not isinstance(bias_trace, torch.Tensor) or bias_trace.ndim):
            raise ValueError("bias_trace must be a scalar tensor")

    @torch.no_grad()
    def _update_traces(self, x, trace, phi, bias_trace):
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if trace is None:
            if self.projection.bias is not None:
                bias_trace = x.new_ones((), dtype=dtype)
            return x.clone(), bias_trace

        if bias_trace is not None:
            mean_phi = phi.to(device=x.device, dtype=dtype).mean()
            bias_trace = 1.0 + mean_phi * bias_trace.to(mean_phi)
        decay = phi.to(x).view(-1, *([1] * (x.ndim - 1)))
        return torch.addcmul(x, trace.to(x), decay), bias_trace

    def _training_step(self, x, states):
        self._check_surrogate()
        trace, phi = states[1:3]
        bias_trace = states[3] if self.projection.bias is not None else None
        trace, bias_trace = self._update_traces(x, trace, phi, bias_trace)
        current = self._project(x, trace, bias_trace)
        spike, v, h = _lif_step_with_charge(
            current,
            self._voltage(current, states),
            self.tau,
            self.v_threshold,
            self.surrogate_function,
        )
        with torch.no_grad():
            # Reduce over output neurons and positions, never over samples.
            over = h - self.v_threshold
            if over.dtype in (torch.float16, torch.bfloat16):
                over = over.float()
            sg = self.surrogate_function.backward(
                1.0, over, self.surrogate_function.alpha
            )
            mean_sg = sg.flatten(1).mean(1)
            phi_next = (1.0 - 1.0 / self.tau) * (1.0 - self.v_threshold * mean_sg)
        updated = (v, trace, phi_next)
        if bias_trace is not None:
            updated += (bias_trace,)
        return (spike,), updated + states[len(updated) :]
