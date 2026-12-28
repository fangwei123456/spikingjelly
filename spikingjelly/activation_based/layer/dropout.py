import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .. import base, functional
from .container import (
    _check_step_mode,
    _explicit_step,
    _require_single_step,
    _step_parts,
)


__all__ = ["Dropout", "Dropout2d", "DropConnectLinear"]


class Dropout(base.MemoryModule):
    def __init__(self, p=0.5, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <Dropout.__init__-cn>` | :ref:`English <Dropout.__init__-en>`

        ----

        .. _Dropout.__init__-cn:

        * **中文**

        与 ``torch.nn.Dropout`` 的几乎相同。区别在于，在每一轮的仿真中，被设置成0的位置不会发生改变；直到下一轮运行，即网络调用reset()函\
        数后，才会按照概率去重新决定，哪些位置被置0。

        .. tip::

            这种Dropout最早由 `Enabling Spike-based Backpropagation for Training Deep Neural Network Architectures
            <https://arxiv.org/abs/1903.06379>`_ 一文进行详细论述：

            There is a subtle difference in the way dropout is applied in SNNs compared to ANNs. In ANNs, each epoch of
            training has several iterations of mini-batches. In each iteration, randomly selected units (with dropout ratio of :math:`p`)
            are disconnected from the network while weighting by its posterior probability (:math:`1-p`). However, in SNNs, each
            iteration has more than one forward propagation depending on the time length of the spike train. We back-propagate
            the output error and modify the network parameters only at the last time step. For dropout to be effective in
            our training method, it has to be ensured that the set of connected units within an iteration of mini-batch
            data is not changed, such that the neural network is constituted by the same random subset of units during
            each forward propagation within a single iteration. On the other hand, if the units are randomly connected at
            each time-step, the effect of dropout will be averaged out over the entire forward propagation time within an
            iteration. Then, the dropout effect would fade-out once the output error is propagated backward and the parameters
            are updated at the last time step. Therefore, we need to keep the set of randomly connected units for the entire
            time window within an iteration.

        :param p: 每个元素被设置为0的概率
        :type p: float

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        ----

        .. _Dropout.__init__-en:

        * **English**

        This layer is almost same with ``torch.nn.Dropout``. The difference is that elements have been zeroed at first
        step during a simulation will always be zero. The indexes of zeroed elements will be update only after ``reset()``
        has been called and a new simulation is started.

        .. admonition:: Tip
            :class: tip

            This kind of Dropout is firstly described in `Enabling Spike-based Backpropagation for Training Deep Neural
            Network Architectures <https://arxiv.org/abs/1903.06379>`_:

            There is a subtle difference in the way dropout is applied in SNNs compared to ANNs. In ANNs, each epoch of
            training has several iterations of mini-batches. In each iteration, randomly selected units (with dropout ratio of :math:`p`)
            are disconnected from the network while weighting by its posterior probability (:math:`1-p`). However, in SNNs, each
            iteration has more than one forward propagation depending on the time length of the spike train. We back-propagate
            the output error and modify the network parameters only at the last time step. For dropout to be effective in
            our training method, it has to be ensured that the set of connected units within an iteration of mini-batch
            data is not changed, such that the neural network is constituted by the same random subset of units during
            each forward propagation within a single iteration. On the other hand, if the units are randomly connected at
            each time-step, the effect of dropout will be averaged out over the entire forward propagation time within an
            iteration. Then, the dropout effect would fade-out once the output error is propagated backward and the parameters
            are updated at the last time step. Therefore, we need to keep the set of randomly connected units for the entire
            time window within an iteration.

        :param p: probability of an element to be zeroed
        :type p: float

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str
"""
        super().__init__()
        self.step_mode = step_mode
        assert 0 <= p < 1
        self.register_memory("mask", None)
        self.p = p

    def extra_repr(self):
        return f"p={self.p}"

    def create_mask(self, x: Tensor) -> Tensor:
        return F.dropout(torch.ones_like(x), self.p, training=True)

    def single_step_functional_forward(
        self,
        inputs: tuple[Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[Tensor, ...], tuple[object, ...]]:
        x = inputs[0]
        mask = states[0]
        if self.training:
            if mask is None:
                mask = self.create_mask(x)
            x = x * mask
        return (x,), (mask,)

    def multi_step_functional_forward(
        self,
        inputs: tuple[Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[Tensor, ...], tuple[object, ...]]:
        x_seq = inputs[0]
        mask = states[0]
        if self.training:
            if mask is None:
                mask = self.create_mask(x_seq[0])
            x_seq = x_seq * mask
        return (x_seq,), (mask,)


class Dropout2d(Dropout):
    def __init__(self, p=0.2, step_mode="s"):
        r"""
        **API Language** - :ref:`中文 <Dropout2d.__init__-cn>` | :ref:`English <Dropout2d.__init__-en>`

        ----

        .. _Dropout2d.__init__-cn:

        * **中文**

        与 ``torch.nn.Dropout2d`` 的几乎相同。区别在于，在每一轮的仿真中，被设置成0的位置不会发生改变；直到下一轮运行，即网络调用reset()函\
        数后，才会按照概率去重新决定，哪些位置被置0。

        关于SNN中Dropout的更多信息，参见 :ref:`layer.Dropout <Dropout.__init__-cn>`。

        :param p: 每个元素被设置为0的概率
        :type p: float

        :param step_mode: 步进模式，可以为 `'s'` (单步) 或 `'m'` (多步)
        :type step_mode: str

        ----

        .. _Dropout2d.__init__-en:

        * **English**

        This layer is almost same with ``torch.nn.Dropout2d``. The difference is that elements have been zeroed at first
        step during a simulation will always be zero. The indexes of zeroed elements will be update only after ``reset()``
        has been called and a new simulation is started.

        For more information about Dropout in SNN, refer to :ref:`layer.Dropout <Dropout.__init__-en>`.

        :param p: probability of an element to be zeroed
        :type p: float

        :param step_mode: the step mode, which can be `s` (single-step) or `m` (multi-step)
        :type step_mode: str
"""
        super().__init__(p, step_mode)

    def create_mask(self, x: Tensor) -> Tensor:
        return F.dropout2d(torch.ones_like(x), self.p, training=True)


class DropConnectLinear(base.MemoryModule):
    _set_step_mode_visits_children = False

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        p: float = 0.5,
        samples_num: int = 1024,
        invariant: bool = False,
        activation: Optional[nn.Module] = nn.ReLU(),
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <DropConnectLinear.__init__-cn>` | :ref:`English <DropConnectLinear.__init__-en>`

        ----

        .. _DropConnectLinear.__init__-cn:

        * **中文**

        训练时，``DropConnectLinear`` 以概率 ``p`` 随机断开线性层的连接。
        每步输入为 ``[B, in_features]``，同一批次中各样本使用独立的掩码。

        评估时，按 `DropConnect 论文 <http://proceedings.mlr.press/v28/wan13.pdf>`_
        的算法 2，从高斯分布采样，将 ``[samples_num, ..., out_features]`` 传给
        激活层，再沿采样维取平均。若激活层有状态，在切换训练与评估模式时
        调用 ``functional.reset_net(module)``，以免复用形状不匹配的状态。

        :param in_features: 输入特征数。
        :type in_features: int
        :param out_features: 输出特征数。
        :type out_features: int
        :param bias: 是否学习偏置，默认为 ``True``。
        :type bias: bool
        :param p: 连接断开的概率，取值范围为 [0, 1]，默认为 0.5。
        :type p: float
        :param samples_num: 评估时每步的采样次数，默认为 1024。
        :type samples_num: int
        :param invariant: 训练时默认每步重新采样。设为 ``True`` 时，后续各步复用
            第一步采样的掩码。普通调用把掩码保存在模块中，``reset()`` 只清空掩码。
            显式调用通过返回值传递掩码，请将返回的状态传给下一步。
        :type invariant: bool
        :param activation: 单步激活层，默认为 ReLU。传入 ``None`` 跳过激活。
            有状态的激活层须支持显式状态转移。
        :type activation: Optional[torch.nn.Module]
        :param step_mode: 默认 ``"s"``。``"m"`` 按第 0 维逐步处理非空输入序列。
        :type step_mode: str
        :raises TypeError: 有状态的激活层不支持显式状态转移。
        :raises ValueError: 步进模式无效、激活层未使用单步模式，或同一状态有多个登记路径。

        ----

        .. _DropConnectLinear.__init__-en:

        * **English**

        During training, drop each connection of the linear layer with probability
        ``p``. Each step takes inputs of shape ``[B, in_features]`` and samples
        in the batch have independent masks.

        Evaluation follows Algorithm 2 in the `DropConnect paper
        <http://proceedings.mlr.press/v28/wan13.pdf>`_. The activation receives
        Gaussian samples of shape ``[samples_num, ..., out_features]`` before the
        layer averages over the sample dimension. For a stateful activation, call
        ``functional.reset_net(module)`` when switching between training and
        evaluation to avoid reusing states with the wrong shape.

        :param in_features: Number of input features.
        :type in_features: int
        :param out_features: Number of output features.
        :type out_features: int
        :param bias: Whether to learn a bias, by default ``True``.
        :type bias: bool
        :param p: Probability of dropping a connection, in [0, 1]. Defaults to 0.5.
        :type p: float
        :param samples_num: Gaussian samples per step during evaluation. Defaults to 1024.
        :type samples_num: int
        :param invariant: Resample each training step by default. With ``True``,
            reuse the first step's masks with the current parameters. Ordinary
            calls store the masks in the module. ``reset()`` clears only those masks.
            For explicit calls, pass the returned states to the next step.
        :type invariant: bool
        :param activation: Single-step activation, ReLU by default. Pass ``None`` to skip it.
            Stateful activations must support explicit state transitions.
        :type activation: Optional[torch.nn.Module]
        :param step_mode: Defaults to ``"s"``. In ``"m"`` mode, process a nonempty
            sequence one step at a time along dimension 0.
        :type step_mode: str
        :raises TypeError: A stateful activation lacks an explicit transition.
        :raises ValueError: The mode is invalid, the activation is not in single-step
            mode, or a state owner has multiple registration paths.

        """
        super().__init__()
        self.step_mode = step_mode
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(Tensor(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

        self.p = p
        self.register_memory("weight_mask", None)
        if bias:
            self.register_memory("bias_mask", None)
        self.samples_num = samples_num
        self.invariant = invariant
        if isinstance(activation, nn.Module):
            _check_step_mode(activation)
        self.activation = activation
        base._memory_owners(self)
        width, self._activation_parts = _step_parts(activation, "activation")
        self._num_states = len(self._memories) + width

    def _apply(self, fn: Callable[[Tensor], Tensor]) -> "DropConnectLinear":
        # Module.type casts boolean tensors too. Masks must remain boolean.
        masks = [
            (store, name)
            for store in (self._memories, self._memories_rv)
            for name in ("weight_mask", "bias_mask")
            if isinstance(store.get(name), Tensor) and store[name].dtype == torch.bool
        ]
        super()._apply(fn)
        for store, name in masks:
            store[name] = store[name].bool()
        return self

    def reset_parameters(self) -> None:
        r"""
        **API Language** - :ref:`中文 <DropConnectLinear.reset_parameters-cn>` | :ref:`English <DropConnectLinear.reset_parameters-en>`

        ----

        .. _DropConnectLinear.reset_parameters-cn:

        * **中文**


        初始化模型中的可学习参数。

        ----

        .. _DropConnectLinear.reset_parameters-en:

        * **English**


        Initialize the learnable parameters of this module.
        """
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def _sample_masks(self, batch_size: int) -> tuple[Tensor, Optional[Tensor]]:
        # Subclass hook for sampling boolean connection masks before applying parameters.
        mask_w = (
            torch.rand_like(
                self.weight.unsqueeze(0).expand(batch_size, *self.weight.shape)
            )
            >= self.p
        )

        if self.bias is not None:
            mask_b = (
                torch.rand_like(
                    self.bias.unsqueeze(0).expand(batch_size, *self.bias.shape)
                )
                >= self.p
            )
        else:
            mask_b = None
        return mask_w, mask_b

    def drop(self, batch_size: int) -> tuple[Tensor, Optional[Tensor]]:
        r"""
        **API Language** - :ref:`中文 <DropConnectLinear.drop-cn>` | :ref:`English <DropConnectLinear.drop-en>`

        ----

        .. _DropConnectLinear.drop-cn:

        * **中文**

        用新采样的连接掩码乘以当前参数，不修改缓存状态。非固定连接训练每步调用本方法。
        若要定制跨步复用的掩码，请重写 ``_sample_masks(batch_size)``。
        返回布尔权重掩码 ``[batch_size, out_features, in_features]`` 和布尔偏置掩码
        ``[batch_size, out_features]``，无偏置时第二项为 ``None``。

        :param batch_size: 独立连接掩码的数量。
        :type batch_size: int
        :return: 形状为 ``[batch_size, out_features, in_features]`` 的权重和
            形状为 ``[batch_size, out_features]`` 的偏置；无偏置时第二项为 ``None``。
        :rtype: tuple[torch.Tensor, Optional[torch.Tensor]]

        ----

        .. _DropConnectLinear.drop-en:

        * **English**

        Multiply current parameters by fresh connection masks without changing cached states.
        Non-invariant training calls this method on each step. To customize invariant
        training, override ``_sample_masks(batch_size)``. Return a boolean weight mask
        of shape ``[batch_size, out_features, in_features]`` and a boolean bias mask
        of shape ``[batch_size, out_features]`` or ``None`` if there is no bias.

        :param batch_size: Number of independent connection masks.
        :type batch_size: int
        :return: Weights of shape ``[batch_size, out_features, in_features]`` and
            biases of shape ``[batch_size, out_features]``, or ``None`` without bias.
        :rtype: tuple[torch.Tensor, Optional[torch.Tensor]]
        """
        weight_mask, bias_mask = self._sample_masks(batch_size)
        return (
            self.weight * weight_mask,
            None if self.bias is None else self.bias * bias_mask,
        )

    def _invariant_parameters(self, batch_size: int, states: tuple):
        weight_mask = states[0]
        bias_mask = states[1] if self.bias is not None else None
        if weight_mask is None and bias_mask is None:
            if (
                type(self).drop is not DropConnectLinear.drop
                and type(self)._sample_masks is DropConnectLinear._sample_masks
            ):
                raise ValueError(
                    "Override _sample_masks to customize invariant "
                    "DropConnectLinear training."
                )
            weight_mask, bias_mask = self._sample_masks(batch_size)
        if (
            not isinstance(weight_mask, Tensor)
            or weight_mask.dtype != torch.bool
            or weight_mask.shape != (batch_size, *self.weight.shape)
            or (
                self.bias is not None
                and (
                    not isinstance(bias_mask, Tensor)
                    or bias_mask.dtype != torch.bool
                    or bias_mask.shape != (batch_size, *self.bias.shape)
                )
            )
        ):
            raise ValueError(
                "DropConnectLinear states must be boolean connection masks "
                "matching the input batch and parameter shapes; reset the "
                "module or initialize fresh functional states."
            )
        masks = (weight_mask,) if self.bias is None else (weight_mask, bias_mask)
        return (
            self.weight * weight_mask,
            None if self.bias is None else self.bias * bias_mask,
            masks,
        )

    def _project(self, x: Tensor, masks: tuple):
        _require_single_step(self.activation)
        if self.training:
            if x.dim() != 2 or x.shape[1] != self.in_features:
                raise ValueError(
                    "DropConnectLinear training expects input of shape "
                    f"[B, in_features={self.in_features}], got {tuple(x.shape)}."
                )
            if self.invariant:
                dropped_w, dropped_b, masks = self._invariant_parameters(
                    x.shape[0], masks
                )
            else:
                dropped_w, dropped_b = self.drop(x.shape[0])
                masks = (None,) * len(masks)
            ret = torch.bmm(dropped_w, x.unsqueeze(-1)).squeeze(-1)
            if self.bias is not None:
                ret = ret + dropped_b
            return ret, masks

        if not 0 <= self.p <= 1:
            raise ValueError("p must be between 0 and 1")

        mu = (1 - self.p) * F.linear(x, self.weight, self.bias)
        sigma2 = (
            self.p
            * (1 - self.p)
            * F.linear(
                x.square(),
                self.weight.square(),
                None if self.bias is None else self.bias.square(),
            )
        )
        with torch.no_grad():
            samples = torch.normal(
                mu.expand(self.samples_num, *mu.shape),
                sigma2.sqrt().expand(self.samples_num, *sigma2.shape),
            )
        return samples, masks

    def single_step_forward(self, x: Tensor) -> Tensor:
        out, masks = self._project(x, tuple(self.memories()))
        if self.activation is not None:
            out = self.activation(out)
        base._commit_states(self._memories, masks)
        return out if self.training else out.mean(dim=0)

    def multi_step_forward(self, x_seq: Tensor) -> Tensor:
        if x_seq.ndim == 0 or x_seq.shape[0] == 0:
            raise ValueError("DropConnectLinear requires a non-empty time dimension.")
        return functional.multi_step_forward(x_seq, self.single_step_forward)

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <DropConnectLinear.single_step_functional_forward-cn>` | :ref:`English <DropConnectLinear.single_step_functional_forward-en>`

        ----

        .. _DropConnectLinear.single_step_functional_forward-cn:

        * **中文**

        训练时，``invariant=True`` 会复用已有掩码或在首次调用时采样。
        否则每步重新采样并将掩码状态置为 ``None``。
        评估时不使用掩码，原样返回掩码状态。只更新激活层的显式状态，
        对激活后的样本取平均。在训练与评估之间切换时，请为激活层提供形状匹配的状态。

        :param inputs: ``(x,)``，训练时形状为 ``[B, in_features]``，评估时为 ``[..., in_features]``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 训练时使用的布尔权重掩码 ``[B, out_features, in_features]``、可选的布尔
            偏置掩码 ``[B, out_features]``，随后是激活层状态。初始掩码为 ``None``。
        :type states: tuple[object, ...]
        :return: 输出元组和更新后的完整状态。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 状态数量、训练输入、掩码或评估概率不合法。

        ----

        .. _DropConnectLinear.single_step_functional_forward-en:

        * **English**

        With ``invariant=True``, training reuses masks after sampling them once.
        Otherwise it samples each step and returns ``None`` in the mask slots.
        Evaluation returns the masks unused and unchanged, advances only the
        activation state and averages the activated samples. Supply matching
        activation states when switching between training and evaluation.

        :param inputs: ``(x,)`` of shape ``[B, in_features]`` for training or
            ``[..., in_features]`` for evaluation.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: A boolean weight mask ``[B, out_features, in_features]`` and
            optional bias mask ``[B, out_features]`` for training, followed by
            activation states. Masks start at ``None``.
        :type states: tuple[object, ...]
        :return: Output tuple and updated subtree states.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: Invalid state count, training input, masks or evaluation probability.
        """
        if len(states) != self._num_states:
            raise ValueError(
                f"Expected {self._num_states} DropConnect states, got {len(states)}."
            )
        n = len(self._memories)
        (x,) = inputs
        out, masks = self._project(x, states[:n])
        tail = states[n:]
        if self.activation is not None:
            out, tail = _explicit_step(
                self.activation, (out,), tail, self._activation_parts
            )
        if not self.training:
            out = out.mean(dim=0)
        return (out,), (*masks, *tail)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <DropConnectLinear.multi_step_functional_forward-cn>` | :ref:`English <DropConnectLinear.multi_step_functional_forward-en>`

        ----

        .. _DropConnectLinear.multi_step_functional_forward-cn:

        * **中文**

        沿时间维执行 :meth:`single_step_functional_forward`。训练时仅在
        ``invariant=True`` 时跨步保留掩码。评估时掩码不变，只推进激活层状态。

        :param inputs: ``(x_seq,)``，训练时形状为 ``[T, B, in_features]``，
            评估时为 ``[T, ..., in_features]``，``T`` 必须为正。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 训练时使用的布尔权重掩码 ``[B, out_features, in_features]``、可选的布尔
            偏置掩码 ``[B, out_features]``，随后是激活层状态。初始掩码为 ``None``。
        :type states: tuple[object, ...]
        :return: 输出元组和更新后的完整状态。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: 时间维缺失或为空，或状态数量、训练输入、掩码或评估概率不合法。

        ----

        .. _DropConnectLinear.multi_step_functional_forward-en:

        * **English**

        Run :meth:`single_step_functional_forward` along the time dimension.
        Training carries masks across steps only when ``invariant=True``.
        Evaluation preserves masks and advances only the activation state.

        :param inputs: ``(x_seq,)`` of shape ``[T, B, in_features]`` for training or
            ``[T, ..., in_features]`` for evaluation, with positive ``T``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: A boolean weight mask ``[B, out_features, in_features]`` and
            optional bias mask ``[B, out_features]`` for training, followed by
            activation states. Masks start at ``None``.
        :type states: tuple[object, ...]
        :return: Output tuple and updated subtree states.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises ValueError: Missing or empty time dimension, invalid state count,
            training input, masks or evaluation probability.
        """
        (xs,) = inputs
        if xs.ndim == 0 or xs.shape[0] == 0:
            raise ValueError("DropConnectLinear requires a non-empty time dimension.")
        outputs = []
        for x in xs:
            (out,), states = self.single_step_functional_forward((x,), states)
            outputs.append(out)
        return (torch.stack(outputs),), states

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, p={self.p}, invariant={self.invariant}"
