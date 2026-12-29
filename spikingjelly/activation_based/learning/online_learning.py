import math
from contextlib import AbstractContextManager, contextmanager
from typing import Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import base
from ..layer.dropout import DropConnectLinear, Dropout

__all__ = ["FPTTRegularizer"]


class FPTTRegularizer:
    def __init__(self, optimizer: torch.optim.Optimizer, alpha: float) -> None:
        r"""
        **API Language** - :ref:`中文 <fptt-reg-cn>` | :ref:`English <fptt-reg-en>`

        ----

        .. _fptt-reg-cn:

        * **中文**

        管理前向时间传播（FPTT，Kag 与 Saligrama 算法 2）的动态正则项。
        按优化器顺序复制参数初值作为运行平均值，初始辅助梯度为零。
        调用方控制反传、优化器更新和模型状态重置。参见 :ref:`fptt-loop`。

        :param optimizer: 主更新的优化器。构造前完成模型设备与类型转换，
            此后保持参数对象和顺序不变。支持冻结参数。
        :type optimizer: torch.optim.Optimizer
        :param alpha: 有限正数，控制正则项强度和平均值更新。
        :type alpha: float
        :raises ValueError: 系数非正或非有限。

        ----

        .. _fptt-reg-en:

        * **English**

        Track the dynamic regularizer for Forward Propagation Through Time
        (FPTT, Kag and Saligrama, Algorithm 2). The running averages start as
        independent parameter copies in optimizer order. Auxiliary gradients
        start at zero. The caller runs backward, steps the optimizer and resets
        the model. See :ref:`fptt-loop`.

        :param optimizer: Optimizer for the main update. Move and cast the model
            before construction. Keep parameter identities and order fixed.
            Parameters can be frozen.
        :type optimizer: torch.optim.Optimizer
        :param alpha: Finite positive coefficient for the penalty and average update.
        :type alpha: float
        :raises ValueError: The coefficient is nonpositive or nonfinite.
        """
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = alpha
        self._params = tuple(
            p for group in optimizer.param_groups for p in group["params"]
        )
        self._averages = [p.detach().clone() for p in self._params]
        self.start_sequence()

    def start_sequence(self) -> None:
        r"""
        **API Language** - :ref:`中文 <fptt-start-cn>` | :ref:`English <fptt-start-en>`

        ----

        .. _fptt-start-cn:

        * **中文**

        独立序列开始时清除上一步的辅助梯度，保留运行平均值。
        模型记忆和参数的 ``.grad`` 不变。

        ----

        .. _fptt-start-en:

        * **English**

        Clear the previous auxiliary gradients for a new sequence. Keep the
        running averages, model memories and parameter ``.grad`` fields intact.
        """
        self._gradients: list[Optional[torch.Tensor]] = [None] * len(self._params)

    def penalty(self) -> torch.Tensor:
        r"""
        **API Language** - :ref:`中文 <fptt-loss-cn>` | :ref:`English <fptt-loss-en>`

        ----

        .. _fptt-loss-cn:

        * **中文**

        主更新前，按当前参数、运行平均和上一步辅助梯度计算动态正则项。
        对全部参数元素求和。此调用不修改状态。

        :return: 与逐步任务损失相加的标量，梯度只流向当前可训练参数。
        :rtype: torch.Tensor

        ----

        .. _fptt-loss-en:

        * **English**

        Before the main update, sum the dynamic penalty over all parameter
        elements using the running averages and previous auxiliary gradients.
        This leaves state unchanged.

        :return: Scalar to add to the step loss. Only current trainable
            parameters receive gradients.
        :rtype: torch.Tensor
        """
        return (self.alpha / 2) * sum(
            F.mse_loss(
                p, avg if g is None else avg + g / (2 * self.alpha), reduction="sum"
            )
            for p, avg, g in zip(self._params, self._averages, self._gradients)
        )

    @torch.no_grad()
    def update(self) -> None:
        r"""
        **API Language** - :ref:`中文 <fptt-update-cn>` | :ref:`English <fptt-update-en>`

        ----

        .. _fptt-update-cn:

        * **中文**

        非末步主更新后，先清梯度，再重放同一步并仅反传任务损失。
        本方法从 ``.grad`` 复制未缩放、未裁剪的辅助梯度并更新运行平均值。
        缺失梯度按零处理。冻结期间平均值不变，清除旧辅助梯度。不修改参数或其梯度。

        ----

        .. _fptt-update-en:

        * **English**

        After each nonfinal main update, clear gradients and backpropagate
        only the replayed task loss. This method copies unscaled, unclipped
        auxiliary gradients from ``.grad`` and updates the running averages.
        Missing gradients count as zero. For frozen parameters, keep the
        averages and clear the stored gradient. Parameters and their
        ``.grad`` fields remain unchanged.
        """
        for i, p in enumerate(self._params):
            if not p.requires_grad:
                self._gradients[i] = None
                continue
            g = p.grad.detach().clone() if p.grad is not None else None
            self._gradients[i] = g
            avg = (self._averages[i] + p) / 2
            self._averages[i] = avg if g is None else avg - g / (2 * self.alpha)

    @staticmethod
    def snapshot(model: nn.Module) -> AbstractContextManager[None]:
        r"""
        **API Language** - :ref:`中文 <fptt-snap-cn>` | :ref:`English <fptt-snap-en>`

        ----

        .. _fptt-snap-cn:

        * **中文**

        在主前向前复制步前记忆并断图。主更新后进入返回的上下文，重放同一步。
        复用 SpikingJelly Dropout、Dropout2d 和不变 DropConnectLinear 的序列掩码。
        即使重放抛出异常，也恢复主前向的登记记忆和电压记录。
        参数、梯度、BN 缓冲区、随机数和自定义钩子副作用不回滚。

        :param model: 单步模型。从快照到重放结束须独占模型并保持记忆布局不变。
        :type model: torch.nn.Module
        :return: 仅使用一次的辅助重放上下文。
        :rtype: contextlib.AbstractContextManager
        :raises ValueError: 同一有状态模块出现在多个路径下。

        ----

        .. _fptt-snap-en:

        * **English**

        Copy and detach the incoming memories before the main forward.
        Enter the returned context after the main update to replay that step.
        SpikingJelly Dropout, Dropout2d and invariant DropConnectLinear reuse
        their sequence masks. Even on failure, exit restores the main forward's
        registered memories and voltage history. Parameters, gradients, BN
        buffers, RNG and custom hook effects are outside this guarantee.

        :param model: Single-step model. Keep its memory layout fixed and use
            it exclusively from capture through replay.
        :type model: torch.nn.Module
        :return: Single-use context for auxiliary replay.
        :rtype: contextlib.AbstractContextManager
        :raises ValueError: A stateful module occurs at multiple paths.
        """
        owners = tuple(base._memory_owners(model))
        incoming = base._clone_memories(
            base._snapshot_memories(owners), preserve_grad=False
        )
        return _replay(base._MemoryBinding(owners, incoming))

    def state_dict(self) -> dict:
        r"""
        **API Language** - :ref:`中文 <fptt-save-cn>` | :ref:`English <fptt-save-en>`

        ----

        .. _fptt-save-cn:

        * **中文**

        :return: 包含 ``alpha``、运行平均和辅助梯度的浅拷贝字典。张量按优化器参数
            顺序排列，未使用的梯度为 ``None``。另存模型和优化器状态。
        :rtype: dict

        ----

        .. _fptt-save-en:

        * **English**

        :return: Shallow dictionary of ``alpha``, running averages and auxiliary
            gradients in optimizer order. Missing gradients are ``None``.
            Save the model and optimizer separately.
        :rtype: dict
        """
        return {
            "alpha": self.alpha,
            "averages": tuple(self._averages),
            "gradients": tuple(self._gradients),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        r"""
        **API Language** - :ref:`中文 <fptt-load-cn>` | :ref:`English <fptt-load-en>`

        ----

        .. _fptt-load-cn:

        * **中文**

        :param state_dict: 相同 ``alpha`` 和参数顺序下保存的正则器状态。按当前参数的
            设备和类型复制并替换运行平均和辅助梯度。
        :type state_dict: dict
        :raises ValueError: 系数、参数数量或形状不匹配，或平均值及非空梯度中含非张量。
        :raises KeyError: 缺少必需字段。

        ----

        .. _fptt-load-en:

        * **English**

        :param state_dict: Regularizer state saved with the same ``alpha`` and
            parameter order. Replace averages and gradients with copies on
            the device and dtype of each current parameter.
        :type state_dict: dict
        :raises ValueError: Coefficient, parameter count or shape mismatch,
            or an average or non-None gradient is not a tensor.
        :raises KeyError: A required field is missing.
        """
        if state_dict["alpha"] != self.alpha:
            raise ValueError("FPTT alpha differs from the checkpoint")
        averages, gradients = [], []
        for p, avg, g in zip(
            self._params, state_dict["averages"], state_dict["gradients"], strict=True
        ):
            if not torch.is_tensor(avg) or (g is not None and not torch.is_tensor(g)):
                raise ValueError("FPTT averages and non-None gradients must be tensors")
            if avg.shape != p.shape or (g is not None and g.shape != p.shape):
                raise ValueError("FPTT state shape differs from the parameter shape")
            averages.append(avg.detach().to(p, copy=True))
            gradients.append(None if g is None else g.detach().to(p, copy=True))
        self._averages, self._gradients = averages, gradients


@contextmanager
def _replay(binding: base._MemoryBinding) -> Iterator[None]:
    # A sequence mask may first appear during the main forward.
    for owner, state in zip(binding.owners, binding.values):
        if not isinstance(owner, (Dropout, DropConnectLinear)):
            continue
        for name in ("mask", "weight_mask", "bias_mask"):
            if name in state and state[name] is None:
                state[name] = getattr(owner, name)
    with binding:
        yield
