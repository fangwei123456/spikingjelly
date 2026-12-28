from __future__ import annotations

import copy
import math
import types
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn as nn

from spikingjelly.activation_based import base
from spikingjelly.activation_based.ann2snn.operators import (
    TDConv2d,
    TDLayerNorm,
    TDLinear,
    TDSoftmax,
    _attention_step,
    _check_td_states,
)
from spikingjelly.activation_based.ann2snn.recipes.base import ModuleConversionRecipe
from spikingjelly.activation_based.neuron import STBIFNode

if TYPE_CHECKING:
    from spikingjelly.activation_based.ann2snn.converter import ModuleConverter


__all__ = [
    "STBIFNode",
    "SpikeZIPConv2d",
    "SpikeZIPEmbedding",
    "SpikeZIPLayerNorm",
    "SpikeZIPLinear",
    "SpikeZIPRobertaSelfAttention",
    "SpikeZIPSoftmax",
    "SpikeZIPTFQANNRecipe",
    "SpikeZIPViTSelfAttention",
]


def _matmul_delta(
    a: torch.Tensor,
    b: torch.Tensor,
    a_sum: torch.Tensor,
    b_sum: torch.Tensor,
    transpose_b: bool = False,
) -> torch.Tensor:
    if transpose_b:
        b = b.transpose(-1, -2)
        b_sum = b_sum.transpose(-1, -2)
    return a_sum @ b + a @ b_sum - a @ b


def _matmul_sequence_delta(
    a_seq: torch.Tensor,
    b_seq: torch.Tensor,
    a_start: Optional[torch.Tensor],
    b_start: Optional[torch.Tensor],
    transpose_b: bool = False,
) -> torch.Tensor:
    a_sum = a_seq.cumsum(0)
    b_sum = b_seq.cumsum(0)
    if a_start is not None:
        a_sum = a_sum + a_start
    if b_start is not None:
        b_sum = b_sum + b_start
    if transpose_b:
        b_sum = b_sum.transpose(-1, -2)
    product_sum = a_sum @ b_sum
    # The first delta of a resumed chunk is relative to the previous product.
    if a_start is None or b_start is None:
        previous = torch.zeros_like(product_sum[:1])
    else:
        if transpose_b:
            b_start = b_start.transpose(-1, -2)
        previous = (a_start @ b_start).unsqueeze(0)
    return torch.diff(product_sum, dim=0, prepend=previous)


def _projection_states(states: tuple[object, ...]):
    x_cum, y_cum, remaining = states
    if type(remaining) is not int:
        raise TypeError("realize_time must be an integer counter.")
    return (x_cum, y_cum), remaining


class SpikeZIPLinear(TDLinear):
    def __init__(
        self,
        linear: nn.Linear,
        level: int,
        bias_steps: Optional[int] = None,
        step_mode: str = "s",
    ) -> None:
        super().__init__(
            linear.in_features,
            linear.out_features,
            bias=False,
            device=linear.weight.device,
            dtype=linear.weight.dtype,
            step_mode=step_mode,
        )
        with torch.no_grad():
            self.weight.copy_(linear.weight)
        if linear.bias is None:
            self.register_parameter("spikezip_bias", None)
        else:
            self.spikezip_bias = nn.Parameter(linear.bias.detach().clone())
        self.level = int(level)
        self.bias_steps = self.level if bias_steps is None else int(bias_steps)
        if self.bias_steps <= 0:
            raise ValueError("bias_steps must be positive.")
        self.register_memory("realize_time", self.bias_steps)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        accumulators, realize_time = _projection_states(states)
        outputs, td_states = super().single_step_functional_forward(
            inputs, accumulators, **kwargs
        )
        y = outputs[0]
        released_bias = self.spikezip_bias is not None and realize_time > 0
        if released_bias:
            y = (
                y
                + self.spikezip_bias.to(device=y.device, dtype=y.dtype)
                / self.bias_steps
            )
            realize_time -= 1
        return (y,), (*td_states, realize_time)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        accumulators, realize_time = _projection_states(states)
        (y_seq,), td_states = super().multi_step_functional_forward(
            inputs, accumulators, **kwargs
        )
        x_seq = inputs[0]
        bias_steps = (
            min(x_seq.shape[0], realize_time) if self.spikezip_bias is not None else 0
        )
        if bias_steps > 0:
            bias = self.spikezip_bias.to(device=x_seq.device, dtype=x_seq.dtype)
            view_shape = (1,) * (y_seq.dim() - 1) + (bias.numel(),)
            y_seq[:bias_steps] = (
                y_seq[:bias_steps] + bias.view(view_shape) / self.bias_steps
            )
        return (y_seq,), (*td_states, realize_time - bias_steps)


class SpikeZIPConv2d(TDConv2d):
    def __init__(
        self,
        conv: nn.Conv2d,
        level: int,
        bias_steps: Optional[int] = None,
        step_mode: str = "s",
    ) -> None:
        super().__init__(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=False,
            padding_mode=conv.padding_mode,
            device=conv.weight.device,
            dtype=conv.weight.dtype,
            step_mode=step_mode,
        )
        with torch.no_grad():
            self.weight.copy_(conv.weight)
        if conv.bias is None:
            self.register_parameter("spikezip_bias", None)
        else:
            self.spikezip_bias = nn.Parameter(conv.bias.detach().clone())
        self.level = int(level)
        self.bias_steps = self.level if bias_steps is None else int(bias_steps)
        if self.bias_steps <= 0:
            raise ValueError("bias_steps must be positive.")
        self.register_memory("realize_time", self.bias_steps)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        accumulators, realize_time = _projection_states(states)
        outputs, td_states = super().single_step_functional_forward(
            inputs, accumulators, **kwargs
        )
        y = outputs[0]
        released_bias = self.spikezip_bias is not None and realize_time > 0
        if released_bias:
            bias = self.spikezip_bias.to(device=y.device, dtype=y.dtype)
            y = y + bias.view(1, -1, 1, 1) / self.bias_steps
            realize_time -= 1
        return (y,), (*td_states, realize_time)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        accumulators, realize_time = _projection_states(states)
        (y_seq,), td_states = super().multi_step_functional_forward(
            inputs, accumulators, **kwargs
        )
        x_seq = inputs[0]
        bias_steps = (
            min(x_seq.shape[0], realize_time) if self.spikezip_bias is not None else 0
        )
        if bias_steps > 0:
            bias = self.spikezip_bias.to(device=x_seq.device, dtype=x_seq.dtype)
            y_seq[:bias_steps] = (
                y_seq[:bias_steps] + bias.view(1, 1, -1, 1, 1) / self.bias_steps
            )
        return (y_seq,), (*td_states, realize_time - bias_steps)


class SpikeZIPEmbedding(base.MemoryModule):
    def __init__(self, embedding: nn.Embedding) -> None:
        super().__init__()
        self.embedding = embedding
        self.step_mode = "s"
        self.register_memory("t", 0)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        _check_td_states(states, 1, counters=(0,))
        x = inputs[0]
        if states[0] == 0:
            y = self.embedding(x)
        else:
            y = torch.zeros(
                *x.shape,
                self.embedding.embedding_dim,
                device=x.device,
                dtype=self.embedding.weight.dtype,
            )
        return (y,), (1 if states[0] == 0 else states[0],)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x_seq = inputs[0]
        if x_seq.shape[0] == 0:
            raise ValueError("SpikeZIPEmbedding expects a non-empty sequence.")
        (y0,), updated = self.single_step_functional_forward((x_seq[0],), states)
        y_seq = y0.new_zeros((x_seq.shape[0], *y0.shape))
        y_seq[0] = y0
        return (y_seq,), updated


class SpikeZIPLayerNorm(TDLayerNorm):
    def __init__(self, source: nn.LayerNorm) -> None:
        super().__init__(
            source.normalized_shape,
            eps=source.eps,
            elementwise_affine=source.elementwise_affine,
            bias=source.bias is not None,
            device=(source.weight.device if source.weight is not None else None),
            dtype=(source.weight.dtype if source.weight is not None else None),
            step_mode="s",
        )
        self.load_state_dict(source.state_dict())


class SpikeZIPSoftmax(TDSoftmax):
    def __init__(self, dim: int = -1) -> None:
        super().__init__(dim=dim, step_mode="s")


def _quantize(node, x, states, mode):
    inputs = (x,)
    prepared = node.materialize_states(inputs, states, mode)
    # Sequence deltas use the incoming sum. The single-step product rule
    # includes the current spike.
    if mode == "m":
        (out,), updated = node.multi_step_functional_forward(inputs, prepared)
        acc = prepared[1] if states[1] is not None else None
    else:
        (out,), updated = node.single_step_functional_forward(inputs, prepared)
        acc = updated[1]
    total = None if acc is None else acc * node.q_threshold.to(dtype=acc.dtype)
    return out, total, updated


class _SpikeZIPAttention(base.MemoryModule):
    _set_step_mode_visits_children = False

    def _managed(self, x, mode, **kwargs):
        owners = (
            self,
            *(m for m in self.children() if isinstance(m, base.MemoryModule)),
        )
        states = tuple(base._snapshot_memories(owners))
        outputs, updated = self._attention(x, states, mode, **kwargs)
        base._load_memories(owners, updated)
        return outputs

    def single_step_forward(
        self, x: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, ...]:
        return self._managed(x, "s", **kwargs)

    def multi_step_forward(
        self, x_seq: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, ...]:
        return self._managed(x_seq, "m", **kwargs)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        return self._attention(inputs[0], states, "s", **kwargs)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        return self._attention(inputs[0], states, "m", **kwargs)

    def _check_inputs(self, x, states, mode, count, counters, spike_slots):
        _check_td_states(states, count, counters)
        for index in spike_slots:
            if (states[index] is None) != (states[index + 1] is None):
                raise TypeError(
                    f"ST-BIF states {index} and {index + 1} must initialize together."
                )
        if x.ndim != (4 if mode == "m" else 3):
            raise ValueError(
                f"SpikeZIP attention received input shape {tuple(x.shape)} in mode {mode!r}. "
                "Use functional.set_step_mode for [B, L, E] or [T, B, L, E] inputs."
            )


class SpikeZIPRobertaSelfAttention(_SpikeZIPAttention):
    def __init__(self, source: nn.Module, level: int) -> None:
        r"""
        **API Language** - :ref:`中文 <spikezip-roberta-init-cn>` | :ref:`English <spikezip-roberta-init-en>`

        ----

        .. _spikezip-roberta-init-cn:

        * **中文**

        从 RoBERTa 量化注意力层复制投影与量化参数，初始为单步模式。
        ``reset()`` 只清零本层的步数 ``t``。独立序列之间请调用
        ``functional.reset_net(op)`` 重置所有投影、神经元和注意力状态。

        :param source: 具有 :class:`SpikeZIPTFQANNRecipe` 所需投影和量化器的源层。
        :type source: torch.nn.Module
        :param level: 投影偏置的释放步数，必须为正。
        :type level: int
        :raises ValueError: 位置编码不是绝对编码，或释放步数无效。

        ----

        .. _spikezip-roberta-init-en:

        * **English**

        Copy projections and quantizer settings from a quantized RoBERTa
        attention layer. Start in single-step mode. ``reset()`` clears only
        the local step counter ``t``. Call ``functional.reset_net(op)`` between
        independent sequences to reset all projections and neuron states.

        :param source: Source layer with projections and quantizers required by
            :class:`SpikeZIPTFQANNRecipe`.
        :type source: torch.nn.Module
        :param level: Positive number of steps over which to release projection biases.
        :type level: int
        :raises ValueError: For non-absolute positions or an invalid step count.
        """
        super().__init__()
        self.num_attention_heads = int(source.num_attention_heads)
        self.attention_head_size = int(source.attention_head_size)
        self.all_head_size = int(
            getattr(
                source,
                "all_head_size",
                self.num_attention_heads * self.attention_head_size,
            )
        )
        self.register_memory("t", 0)
        self.query = SpikeZIPLinear(source.query, level)
        self.key = SpikeZIPLinear(source.key, level)
        self.value = SpikeZIPLinear(source.value, level)
        self.query_if = STBIFNode.from_quantizer(source.query_quan)
        self.key_if = STBIFNode.from_quantizer(source.key_quan)
        self.value_if = STBIFNode.from_quantizer(source.value_quan)
        self.attn_if = STBIFNode.from_quantizer(source.attn_quan)
        self.after_attn_if = STBIFNode.from_quantizer(source.after_attn_quan)
        self.softmax = SpikeZIPSoftmax(dim=-1)
        self.dropout = copy.deepcopy(getattr(source, "dropout", nn.Identity()))
        base._check_stateless(self.dropout, "dropout")
        self.position_embedding_type = getattr(
            source,
            "position_embedding_type",
            "absolute",
        )
        self.is_decoder = bool(getattr(source, "is_decoder", False))
        if self.position_embedding_type != "absolute":
            raise ValueError(
                "SpikeZIPTFQANNRecipe v1 supports absolute position attention only."
            )

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        shape = (*x.size()[:-1], self.num_attention_heads, self.attention_head_size)
        return x.view(shape).transpose(-3, -2)

    def _validate_inputs(
        self,
        head_mask: Optional[torch.Tensor],
        encoder_hidden_states: Optional[torch.Tensor],
        encoder_attention_mask: Optional[torch.Tensor],
        past_key_value,
    ) -> None:
        if encoder_hidden_states is not None or encoder_attention_mask is not None:
            raise ValueError(
                "SpikeZIPTFQANNRecipe v1 does not support cross-attention."
            )
        if past_key_value is not None or self.is_decoder:
            raise ValueError("SpikeZIPTFQANNRecipe v1 does not support decoder cache.")
        if head_mask is not None:
            raise ValueError("SpikeZIPTFQANNRecipe v1 does not support head_mask.")

    def forward(
        self, hidden_states: torch.Tensor, **kwargs: object
    ) -> tuple[torch.Tensor, ...]:
        r"""
        **API Language** - :ref:`中文 <spikezip-roberta-forward-cn>` | :ref:`English <spikezip-roberta-forward-en>`

        ----

        .. _spikezip-roberta-forward-cn:

        * **中文**

        计算上下文向量的时间差分，更新投影层和神经元的状态。该方法不会自动
        关闭梯度跟踪，请在 ``torch.no_grad()`` 或 ``torch.inference_mode()`` 下调用。
        独立序列之间用 ``functional.reset_net(op)`` 重置整层。

        :param hidden_states: 与参数同设备的浮点输入，单步为 ``[B, L, E]``，
            多步为 ``[T, B, L, E]``。
        :type hidden_states: torch.Tensor
        :param kwargs: 可选的加性掩码 ``attention_mask`` 须能广播到注意力分数的形状。
            仅重置后的第一步会加上掩码，后续分段传入的掩码会被忽略。
            设为 ``output_attentions=True`` 时额外返回量化后的注意力权重差分，默认关闭。
        :type kwargs: object
        :return: 包含上下文差分的元组，第一项与输入同形。可选的第二项为注意力权重差分。
        :rtype: tuple[torch.Tensor, ...]
        :raises RuntimeError: 传给 ST-BIF 神经元的张量需要梯度。
        :raises ValueError: 输入维度与步进模式不符，或使用交叉注意力、解码缓存或 head mask。

        ----

        .. _spikezip-roberta-forward-en:

        * **English**

        Compute changes in the context vector and advance the projections and
        neurons. Use ``torch.no_grad()`` or ``torch.inference_mode()`` because this
        method does not disable gradient tracking. Call ``functional.reset_net(op)``
        between independent sequences.

        :param hidden_states: Floating input on the parameter device with shape
            ``[B, L, E]`` for one step or ``[T, B, L, E]`` for a sequence.
        :type hidden_states: torch.Tensor
        :param kwargs: The optional additive ``attention_mask`` must broadcast to
            the attention scores. Only the first step after reset adds the mask.
            Later chunks ignore it. Set ``output_attentions=True`` to also return
            quantized changes in attention weights (disabled by default).
        :type kwargs: object
        :return: A tuple of context differences shaped like the input and,
            optionally, changes in attention weights.
        :rtype: tuple[torch.Tensor, ...]
        :raises RuntimeError: A tensor passed to an ST-BIF neuron requires gradients.
        :raises ValueError: For an input rank inconsistent with the mode, cross
            attention, decoder caches or head masks.
        """
        return super().forward(hidden_states, **kwargs)

    def _attention(self, hidden_states, states, mode, **kwargs):
        self._check_inputs(
            hidden_states,
            states,
            mode,
            22,
            counters=(0, 3, 6, 9),
            spike_slots=range(10, 20, 2),
        )
        self._validate_inputs(
            kwargs.get("head_mask"),
            kwargs.get("encoder_hidden_states"),
            kwargs.get("encoder_attention_mask"),
            kwargs.get("past_key_value"),
        )
        sequence = mode == "m"
        matmul = _matmul_sequence_delta if sequence else _matmul_delta
        query, qs = _attention_step(self.query, hidden_states, states[1:4], mode)
        key, ks = _attention_step(self.key, hidden_states, states[4:7], mode)
        value, vs = _attention_step(self.value, hidden_states, states[7:10], mode)
        q, q_sum, qi = _quantize(self.query_if, query, states[10:12], mode)
        k, k_sum, ki = _quantize(self.key_if, key, states[12:14], mode)
        v, v_sum, vi = _quantize(self.value_if, value, states[14:16], mode)
        scores = matmul(
            self.transpose_for_scores(q),
            self.transpose_for_scores(k),
            self.transpose_for_scores(q_sum) if q_sum is not None else None,
            self.transpose_for_scores(k_sum) if k_sum is not None else None,
            transpose_b=True,
        ) / math.sqrt(self.attention_head_size)
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None and states[0] == 0:
            if sequence:
                scores[0] = scores[0] + attention_mask
            else:
                scores = scores + attention_mask
        probs, softmax = _attention_step(self.softmax, scores, states[20:22], mode)
        probs, attn_sum, ai = _quantize(
            self.attn_if, self.dropout(probs), states[16:18], mode
        )
        context = matmul(
            probs,
            self.transpose_for_scores(v),
            attn_sum,
            self.transpose_for_scores(v_sum) if v_sum is not None else None,
        )
        context, after = _attention_step(
            self.after_attn_if, context, states[18:20], mode
        )
        context = context.transpose(-3, -2).contiguous()
        context = context.view(*context.size()[:-2], self.all_head_size)
        outputs = (
            (context, probs) if kwargs.get("output_attentions", False) else (context,)
        )
        t = states[0] + (hidden_states.shape[0] if sequence else 1)
        return outputs, (t, *qs, *ks, *vs, *qi, *ki, *vi, *ai, *after, *softmax)


class SpikeZIPViTSelfAttention(_SpikeZIPAttention):
    def __init__(self, source: nn.Module, level: int) -> None:
        r"""
        **API Language** - :ref:`中文 <spikezip-vit-init-cn>` | :ref:`English <spikezip-vit-init-en>`

        ----

        .. _spikezip-vit-init-cn:

        * **中文**

        从量化 ViT 注意力层复制投影和量化设置，初始为单步模式。
        偏置仅在重置后的首步释放。此模块没有本地状态，``reset()`` 不会清除
        子层状态。独立序列之间请调用 ``functional.reset_net(op)``。

        :param source: 具有 :class:`SpikeZIPTFQANNRecipe` 所需投影和量化器的源层。
        :type source: torch.nn.Module
        :param level: 传递给投影的量化级数。各神经元使用源量化器的阈值和范围。
        :type level: int

        ----

        .. _spikezip-vit-init-en:

        * **English**

        Copy projections and quantization settings from a quantized ViT attention
        layer. Start in single-step mode and release biases on the first step
        after reset. This module has no local slots. Its ``reset()`` leaves child
        states intact. Call ``functional.reset_net(op)`` between sequences.

        :param source: Source layer with projections and quantizers required by
            :class:`SpikeZIPTFQANNRecipe`.
        :type source: torch.nn.Module
        :param level: Quantization level passed to the projections. Neuron
            thresholds and bounds come from the source quantizers.
        :type level: int
        """
        super().__init__()
        self.num_heads = int(source.num_heads)
        self.head_dim = int(source.head_dim)
        self.scale = float(getattr(source, "scale", self.head_dim**-0.5))
        self.is_softmax = bool(getattr(source, "is_softmax", True))
        self.qkv = SpikeZIPLinear(source.qkv, level, bias_steps=1)
        self.proj = SpikeZIPLinear(source.proj, level, bias_steps=1)
        self.q_if = STBIFNode.from_quantizer(source.quan_q)
        self.k_if = STBIFNode.from_quantizer(source.quan_k)
        self.v_if = STBIFNode.from_quantizer(source.quan_v)
        self.attn_if = STBIFNode.from_quantizer(source.attn_quan)
        self.after_attn_if = STBIFNode.from_quantizer(source.after_attn_quan)
        self.proj_if = STBIFNode.from_quantizer(source.quan_proj)
        self.attn_drop = copy.deepcopy(getattr(source, "attn_drop", nn.Identity()))
        base._check_stateless(self.attn_drop, "attn_drop")
        self.proj_drop = copy.deepcopy(getattr(source, "proj_drop", nn.Identity()))
        base._check_stateless(self.proj_drop, "proj_drop")
        if self.is_softmax:
            self.softmax = SpikeZIPSoftmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <spikezip-vit-forward-cn>` | :ref:`English <spikezip-vit-forward-en>`

        ----

        .. _spikezip-vit-forward-cn:

        * **中文**

        计算 ViT 注意力输出的时间差分，并更新子层状态。该方法不会自动关闭梯度跟踪，
        请在 ``torch.no_grad()`` 或 ``torch.inference_mode()`` 下调用。
        独立序列之间用 ``functional.reset_net(op)`` 重置整层。

        :param x: 与参数同设备的浮点输入，单步为 ``[B, L, E]``，多步为 ``[T, B, L, E]``。
        :type x: torch.Tensor
        :return: 与输入形状和设备相同的注意力差分，类型由投影决定。
        :rtype: torch.Tensor
        :raises RuntimeError: 传给 ST-BIF 神经元的张量需要梯度。
        :raises ValueError: 输入维度与步进模式不符。

        ----

        .. _spikezip-vit-forward-en:

        * **English**

        Compute changes in the ViT attention output and advance the child states.
        Call this method under ``torch.no_grad()`` or ``torch.inference_mode()``
        because it does not disable gradient tracking. Call ``functional.reset_net(op)``
        between independent sequences.

        :param x: Floating input on the parameter device with shape ``[B, L, E]``
            for one step or ``[T, B, L, E]`` for a sequence.
        :type x: torch.Tensor
        :return: Attention differences with the input shape and device and the
            projection dtype.
        :rtype: torch.Tensor
        :raises RuntimeError: A tensor passed to an ST-BIF neuron requires gradients.
        :raises ValueError: If the input rank is inconsistent with the step mode.
        """
        return super().forward(x)

    def single_step_forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().single_step_forward(x)[0]

    def multi_step_forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return super().multi_step_forward(x_seq)[0]

    def _attention(self, x, states, mode):
        self._check_inputs(
            x,
            states,
            mode,
            20 if self.is_softmax else 18,
            counters=(2, 5),
            spike_slots=range(6, 18, 2),
        )
        matmul = _matmul_sequence_delta if mode == "m" else _matmul_delta
        qkv, qs = _attention_step(self.qkv, x, states[:3], mode)
        qkv = qkv.reshape(*x.shape[:-1], 3, self.num_heads, self.head_dim)
        q, k, v = qkv.movedim(-3, 0).transpose(-3, -2).unbind(0)
        q, q_sum, qi = _quantize(self.q_if, q, states[6:8], mode)
        k, k_sum, ki = _quantize(self.k_if, k, states[8:10], mode)
        v, v_sum, vi = _quantize(self.v_if, v, states[10:12], mode)
        if q_sum is not None:
            q_sum = q_sum * self.scale
        attention = matmul(q * self.scale, k, q_sum, k_sum, transpose_b=True)
        softmax = ()
        if self.is_softmax:
            attention, softmax = _attention_step(
                self.softmax, attention, states[18:], mode
            )
        attention, attn_sum, ai = _quantize(
            self.attn_if, attention, states[12:14], mode
        )
        if not self.is_softmax:
            attention = attention / x.shape[-2]
            if attn_sum is not None:
                attn_sum = attn_sum / x.shape[-2]
        context = matmul(self.attn_drop(attention), v, attn_sum, v_sum)
        context, after = _attention_step(
            self.after_attn_if, context, states[14:16], mode
        )
        context = context.transpose(-3, -2).reshape(x.shape)
        projection, ps = _attention_step(self.proj, context, states[3:6], mode)
        out, pi = _attention_step(
            self.proj_if, self.proj_drop(projection), states[16:18], mode
        )
        return (out,), (*qs, *ps, *qi, *ki, *vi, *ai, *after, *pi, *softmax)


def _is_roberta_qattention(module: nn.Module) -> bool:
    return all(
        hasattr(module, name)
        for name in (
            "query",
            "query_quan",
            "key",
            "key_quan",
            "value",
            "value_quan",
            "attn_quan",
            "after_attn_quan",
            "num_attention_heads",
            "attention_head_size",
            "all_head_size",
            "dropout",
        )
    )


def _is_vit_qattention(module: nn.Module) -> bool:
    return all(
        hasattr(module, name)
        for name in (
            "qkv",
            "quan_q",
            "quan_k",
            "quan_v",
            "attn_quan",
            "after_attn_quan",
            "proj",
            "quan_proj",
            "num_heads",
            "head_dim",
            "scale",
            "attn_drop",
            "proj_drop",
        )
    )


def _spikezip_vit_patch_embed(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    patch_embed = model.patch_embed
    used_proj = False
    input_dim = x.dim()
    if hasattr(patch_embed, "proj"):
        x = patch_embed.proj(x)
        used_proj = True
    else:
        x = patch_embed(x)
        if x.dim() == input_dim - 1:
            return x
    if x.dim() == 4:
        x = x.flatten(2).transpose(1, 2)
    elif x.dim() == 5:
        x = x.flatten(3).transpose(2, 3)
    else:
        raise ValueError("SpikeZIP ViT patch_embed expects [B,C,H,W] or [T,B,C,H,W].")
    if used_proj and hasattr(patch_embed, "norm"):
        x = patch_embed.norm(x)
    return x


class _ViTTokens(base.MemoryModule):
    def __init__(self):
        super().__init__()
        self.register_memory("t", 0)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        _check_td_states(states, 1, counters=(0,))
        hidden, token, pos = inputs
        (t,) = states
        cls = token.expand(hidden.shape[0], -1, -1)
        if t:
            cls, pos = torch.zeros_like(cls), torch.zeros_like(pos)
        return (torch.cat((cls, hidden), dim=-2) + pos,), (t + 1,)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        _check_td_states(states, 1, counters=(0,))
        hidden, token, pos = inputs
        (t,) = states
        if hidden.shape[0] == 0:
            raise ValueError("ViT tokens require a non-empty time dimension.")
        cls_input = token.new_zeros(
            (hidden.shape[0], hidden.shape[1], *token.shape[1:])
        )
        pos_input = pos.new_zeros((hidden.shape[0], *pos.shape))
        if t == 0:
            cls_input[0], pos_input[0] = token, pos
        return (torch.cat((cls_input, hidden), dim=-2) + pos_input,), (
            t + hidden.shape[0],
        )


def _spikezip_vit_forward_features(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if x.dim() not in (4, 5):
        raise ValueError("SpikeZIP ViT forward expects [B,C,H,W] or [T,B,C,H,W].")

    hidden = _spikezip_vit_patch_embed(self, x)
    hidden = self._spikezip_tokens(hidden, self.cls_token, self.pos_embed)
    pos_drop = getattr(self, "pos_drop", None)
    if pos_drop is not None:
        hidden = pos_drop(hidden)
    if hasattr(self, "blocks"):
        hidden = self.norm(self.blocks(hidden))
    elif hasattr(self, "attn"):
        hidden = self.norm(hidden + self.attn(self.attn_norm(hidden)))
    else:
        raise ValueError("SpikeZIP ViT model expects blocks or attn.")
    return hidden.select(-2, 0)


def _spikezip_vit_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return self.head(self.forward_features(x))


def _patch_spikezip_vit_forward(model: nn.Module) -> None:
    if not all(
        hasattr(model, name)
        for name in ("patch_embed", "cls_token", "pos_embed", "head")
    ):
        return
    if not hasattr(model, "norm"):
        raise ValueError("SpikeZIP ViT model expects a top-level norm module.")
    if not (hasattr(model, "blocks") or hasattr(model, "attn")):
        raise ValueError("SpikeZIP ViT model expects top-level blocks or attn.")

    if hasattr(model, "attn"):
        model.attn_norm = copy.deepcopy(model.norm)
    model._spikezip_tokens = _ViTTokens()
    model.forward_features = types.MethodType(_spikezip_vit_forward_features, model)
    model.forward = types.MethodType(_spikezip_vit_forward, model)


class SpikeZIPTFQANNRecipe(ModuleConversionRecipe):
    def __init__(
        self,
        time_steps: int = 200,
        model_family: str = "roberta",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SpikeZIPTFQANNRecipe.__init__-cn>` | :ref:`English <SpikeZIPTFQANNRecipe.__init__-en>`

        ----

        .. _SpikeZIPTFQANNRecipe.__init__-cn:

        * **中文**

        SpikeZIP-TF QANN-to-SNN recipe。该 recipe 不执行 ANN 量化或后训练，
        只把已经兼容 SpikeZIP 的 QANN 原位替换为透明 SNN module。当前版本支持
        ``"roberta"`` 与 ``"vit"`` 两类已量化模型。RoBERTa-style self-attention
        module 需要暴露 ``query``、``key``、``value`` linear layers，
        ``num_attention_heads``、``attention_head_size``、``all_head_size``、
        ``dropout``，以及带有 ``s``、``sym``、``pos_max``、``neg_min``、
        ``level`` 属性的 ``query_quan``、``key_quan``、``value_quan``、
        ``attn_quan``、``after_attn_quan`` quantizers。ViT-style attention
        module 需要暴露 ``qkv``、``proj``、``quan_q``、``quan_k``、
        ``quan_v``、``attn_quan``、``after_attn_quan``、``quan_proj``、
        ``num_heads``、``head_dim``、``scale``、``attn_drop`` 与
        ``proj_drop``。RoBERTa attention mask 仅在第一个时间步加入，随后由
        temporal-difference softmax 的累计状态传播该静态 mask 影响。
        分段执行时延续上段的注意力累计量，嵌入、分类标记和位置编码只在重置后首步注入。
        转换后的 ViT 用 ``_spikezip_tokens.t`` 记录已处理的步数。若旧快照缺少
        这个计数器，请重置模型后重新提取显式状态。
        若 quantizer 未显式暴露 ``level``，则按 ``pos_max - neg_min + 1`` 推断。

        :param time_steps: 记录在转换后模型上的时间步元数据。用户仍需显式构造
            单步循环或多步输入序列；该参数不在 recipe 内部编码输入或控制
            ``step_mode``。建议不小于 QANN 的量化 ``level``，否则部分 bias 或
            残余电荷可能无法完全释放。
        :type time_steps: int
        :param model_family: 模型族。支持 ``"roberta"`` 或 ``"vit"``。
        :type model_family: str

        ----

        .. _SpikeZIPTFQANNRecipe.__init__-en:

        * **English**

        SpikeZIP-TF QANN-to-SNN recipe. This recipe does not quantize or
        post-train an ANN; it only converts an already SpikeZIP-compatible QANN
        into transparent SNN modules. The current version supports ``"roberta"`` and
        ``"vit"`` quantized models. RoBERTa-style self-attention modules must
        expose ``query``, ``key`` and ``value`` linear layers,
        ``num_attention_heads``, ``attention_head_size``, ``all_head_size`` and
        ``dropout``, plus ``query_quan``, ``key_quan``, ``value_quan``,
        ``attn_quan`` and ``after_attn_quan`` quantizers with ``s``, ``sym``,
        ``pos_max``, ``neg_min`` and ``level`` attributes. ViT-style attention
        modules must expose ``qkv``, ``proj``, ``quan_q``, ``quan_k``,
        ``quan_v``, ``attn_quan``, ``after_attn_quan``, ``quan_proj``,
        ``num_heads``, ``head_dim``, ``scale``, ``attn_drop`` and
        ``proj_drop``. RoBERTa attention masks are added only at the first
        timestep; the temporal-difference softmax state carries the static mask
        effect afterwards. Chunks resume the attention accumulators. Embeddings,
        class tokens and position encodings are emitted only on the first step
        after reset. Converted ViT models track steps in ``_spikezip_tokens.t``.
        If an old snapshot lacks this counter, reset the model and extract fresh
        states. If a quantizer does not expose ``level`` explicitly,
        the recipe infers it as ``pos_max - neg_min + 1``.

        :param time_steps: Timestep metadata stored on the converted model.
            Users still explicitly construct single-step loops or multi-step
            input sequences; the recipe does not encode inputs or control
            ``step_mode`` internally. It should be no smaller than the QANN
            quantization ``level``; otherwise some bias terms or residual
            membrane charge may not be fully emitted.
        :type time_steps: int
        :param model_family: Model family. Supported values are ``"roberta"``
            and ``"vit"``.
        :type model_family: str
        """
        self.time_steps = time_steps
        self.model_family = model_family

    def validate(self, converter: "ModuleConverter") -> None:
        if (
            not isinstance(self.time_steps, int)
            or isinstance(self.time_steps, bool)
            or self.time_steps <= 0
        ):
            raise ValueError("time_steps must be a positive integer.")
        if self.model_family not in ("roberta", "vit"):
            raise ValueError(
                "SpikeZIPTFQANNRecipe supports model_family='roberta' or 'vit'."
            )

    def convert_module(self, converter: "ModuleConverter", ann: nn.Module) -> nn.Module:
        model = copy.deepcopy(ann).eval()
        global_level = self._level_from_model(model)
        self._replace_weight(model, global_level)
        model.ann2snn_recipe = "spikezip_tf_qann"
        model.time_steps = self.time_steps
        model.model_family = self.model_family
        if self.model_family == "vit":
            _patch_spikezip_vit_forward(model)
        return model

    def _replace_weight(
        self,
        model: nn.Module,
        global_level: int,
    ) -> None:
        for name, child in list(model.named_children()):
            replacement = None
            if self.model_family == "roberta" and _is_roberta_qattention(child):
                replacement = SpikeZIPRobertaSelfAttention(
                    child,
                    self._level_from_qann(child),
                )
            elif self.model_family == "vit" and _is_vit_qattention(child):
                replacement = SpikeZIPViTSelfAttention(
                    child,
                    self._level_from_qann(child),
                )
            elif isinstance(child, nn.Embedding):
                replacement = SpikeZIPEmbedding(child)
            elif isinstance(child, nn.Conv2d):
                replacement = SpikeZIPConv2d(child, global_level)
            elif isinstance(child, nn.Linear):
                replacement = SpikeZIPLinear(child, global_level)
            elif isinstance(child, nn.LayerNorm):
                replacement = SpikeZIPLayerNorm(child)
            elif self._is_quantizer(child):
                replacement = STBIFNode.from_quantizer(child)
            elif isinstance(child, nn.ReLU):
                replacement = nn.Identity()

            if replacement is None:
                self._replace_weight(child, global_level)
            else:
                setattr(model, name, replacement)

    @staticmethod
    def _is_quantizer(module: nn.Module) -> bool:
        return all(hasattr(module, name) for name in ("s", "sym", "pos_max", "neg_min"))

    @staticmethod
    def _level_from_qann(module: nn.Module) -> int:
        for name in (
            "query_quan",
            "key_quan",
            "value_quan",
            "quan_q",
            "quan_k",
            "quan_v",
        ):
            quantizer = getattr(module, name, None)
            if quantizer is None:
                continue
            if hasattr(quantizer, "level"):
                return int(quantizer.level)
            if hasattr(quantizer, "pos_max") and hasattr(quantizer, "neg_min"):
                return int(float(quantizer.pos_max) - float(quantizer.neg_min) + 1)
        raise ValueError("SpikeZIP QANN attention must expose quantizer level.")

    def _level_from_model(self, module: nn.Module) -> int:
        for child in module.modules():
            if not self._is_quantizer(child):
                continue
            if hasattr(child, "level"):
                return int(child.level)
            return int(float(child.pos_max) - float(child.neg_min) + 1)
        return self.time_steps
