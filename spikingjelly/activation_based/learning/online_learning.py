import collections
import copy
from typing import Callable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import base
from ..functional.net_config import detach_net


__all__ = [
    "fptt_online_training_init_w_ra",
    "fptt_online_training",
    "ottt_online_training",
]


def fptt_online_training_init_w_ra(optimizer: torch.optim.Optimizer) -> list:
    """
    **API Language** - :ref:`中文 <fptt_online_training_init_w_ra-cn>` | :ref:`English <fptt_online_training_init_w_ra-en>`

    ----

    .. _fptt_online_training_init_w_ra-cn:

    * **中文**

    初始化 :func:`fptt_online_training` 使用的 ``w_ra`` 列表。返回列表中的元素顺序与
    ``optimizer.param_groups`` 中参数的遍历顺序一致，列表元素是各参数当前值的独立 detached snapshot。

    :param optimizer: 网络使用的优化器
    :type optimizer: torch.optim.Optimizer

    :return: 与优化器参数顺序对齐的运行平均列表，列表元素为各参数当前值的独立 detached snapshot
    :rtype: list[torch.Tensor]

    ----

    .. _fptt_online_training_init_w_ra-en:

    * **English**

    Initialize the ``w_ra`` list used by :func:`fptt_online_training`. The
    returned list follows the traversal order of parameters in
    ``optimizer.param_groups`` and stores an independent detached snapshot of
    each parameter's current value.

    :param optimizer: the optimizer for the network
    :type optimizer: torch.optim.Optimizer

    :return: a list aligned with optimizer parameter order whose elements are
        independent detached snapshots of the current parameter values
    :rtype: list[torch.Tensor]
    """
    return [
        w.detach().clone() for group in optimizer.param_groups for w in group["params"]
    ]


# Dropout and DropConnect masks sampled once for the whole sequence: the auxiliary forward
# must reuse the main forward's mask instead of drawing a new subnetwork.
_SEQUENCE_MASKS = ("mask", "weight_mask", "bias_mask")


def _detached_copy(value):
    """Deep copy of a memory value whose tensors are detached clones.

    ``copy.deepcopy`` keeps every container type (dict subclasses, namedtuples, custom
    objects) but refuses tensors that are still part of an autograd graph, so each tensor
    reachable from ``value`` is entered in the memo as its detached clone first.
    """
    memo: dict = {}
    seen: set = set()
    stack = [value]
    while stack:
        item = stack.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            memo[id(item)] = item.detach().clone()
            continue
        if isinstance(item, type):
            continue
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset, collections.deque)):
            stack.extend(item)
        # Instance attributes, also of dict and list subclasses.
        if hasattr(item, "__dict__"):
            stack.extend(vars(item).values())
        for klass in type(item).__mro__:
            for slot in getattr(klass, "__slots__", ()):
                if isinstance(slot, str) and hasattr(item, slot):
                    stack.append(getattr(item, slot))
    return copy.deepcopy(value, memo)


def _replay_state(module: nn.Module, incoming: dict, after_main: dict) -> dict:
    from ..layer.dropout import DropConnectLinear, Dropout

    if not isinstance(module, (Dropout, DropConnectLinear)):
        return incoming
    state = dict(incoming)
    for name in _SEQUENCE_MASKS:
        if state.get(name) is None and after_main.get(name) is not None:
            state[name] = after_main[name]
    return state


def fptt_online_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_seq: torch.Tensor,
    target_seq: torch.Tensor,
    f_loss_t: Callable,
    alpha: float,
    w_ra: list,
) -> None:
    r"""
    **API Language** - :ref:`中文 <fptt_online_training-cn>` | :ref:`English <fptt_online_training-en>`

    ----

    .. _fptt_online_training-cn:

    * **中文**

    使用 FPTT 在线训练方法沿 ``x_seq.shape[0]`` 对应的时间维逐步训练网络。每个时间步都会执行一次
    前向、损失计算、参数更新与 ``detach_net``，并对
    :class:`spikingjelly.activation_based.base.MemoryModule` 的内部状态进行保存和恢复。

    该函数要求 ``x_seq`` 与 ``target_seq`` 的时间维均位于第 0 维，且长度一致。
    ``w_ra`` 应由 :func:`fptt_online_training_init_w_ra` 初始化，并与 ``optimizer``
    当前参数顺序保持一致。优化器中冻结的参数保留其 ``w_ra`` 槽位，
    不更新对应的运行平均值。

    除最后一步外，每个时间步在主前向之后还会用该步开始时的入站状态重放一次辅助前向，
    用于计算本步的 FPTT 梯度，并在重放结束后恢复主前向的出站状态。
    状态快照中的张量是 detached 副本，因此仍挂在调用方计算图上的记忆不会使快照失败。

    重放会复用主前向采样得到的序列掩码，该行为仅对
    :class:`spikingjelly.activation_based.layer.Dropout` （含
    :class:`spikingjelly.activation_based.layer.Dropout2d`）和 ``invariant=True`` 的
    :class:`spikingjelly.activation_based.layer.DropConnectLinear` 生效；
    普通 ``nn.Dropout`` 与 ``invariant=False`` 的 ``DropConnectLinear`` 在重放时仍重新采样。

    辅助前向的梯度以副本保存，``optimizer.zero_grad(set_to_none=False)``
    的就地清零不会改变后续更新。重放步未使用某个参数时，该参数的梯度按零处理；
    重放输出不依赖任何参数时，重放损失没有计算图，此时跳过 ``backward``，
    所有参数的梯度都按零处理。

    :param model: 神经网络
    :type model: nn.Module

    :param optimizer: 网络使用的优化器
    :type optimizer: torch.optim.Optimizer

    :param x_seq: 输入序列
    :type x_seq: torch.Tensor

    :param target_seq: 目标序列
    :type target_seq: torch.Tensor

    :param f_loss_t: 单个时间步的损失函数，调用形式应为 ``f_loss_t(y_t, target_t) -> torch.Tensor``
    :type f_loss_t: Callable

    :param alpha: Kag 和 Saligrama 算法 2 中动态正则项的正系数。每步将
        ``w - w_ra - g / (2 * alpha)`` 在所有参数元素上的平方和乘以
        ``alpha / 2`` 后加入损失。 ``g`` 为上一步重放得到的梯度，每次调用的首步取零。
        若曾按旧版的逐张量均值调节 ``alpha``，请重新调参。
    :type alpha: float

    :param w_ra: 由 :func:`fptt_online_training_init_w_ra` 初始化的运行平均列表，
        其中每个元素与一个优化器参数对应。每次重放后更新可训练参数的对应项，
        最后一个时间步不更新此列表。
    :type w_ra: list[torch.Tensor]


    :raises IndexError: 若 ``target_seq`` 短于 ``x_seq``，或 ``w_ra`` 短于优化器参数列表
    :raises Exception: 任何模型前向、损失计算、反向传播或优化器更新异常都会原样向上传播

    ----

    .. _fptt_online_training-en:

    * **English**

    The FPTT online learning method proposed by `Training Recurrent Neural Networks via Forward Propagation Through Time <https://proceedings.mlr.press/v139/kag21a.html>`_ and used for SNN in `Accurate online training of dynamical spiking neural networks through Forward Propagation Through Time <https://arxiv.org/abs/2112.11231>`_ .
    This function iterates over the time dimension ``x_seq.shape[0]`` and
    performs forward, loss computation, parameter update, and ``detach_net`` at
    every time step. It also stores and restores the internal states of
    :class:`spikingjelly.activation_based.base.MemoryModule`.

    The function expects both ``x_seq`` and ``target_seq`` to place the time
    axis at dimension 0 and to share the same temporal length. ``w_ra`` should
    be initialized by :func:`fptt_online_training_init_w_ra` and remain aligned
    with the current parameter order of ``optimizer``. Frozen parameters retained
    in the optimizer keep their slots and their running averages unchanged.

    Except for the last step, each time step replays an auxiliary forward from
    the step's incoming state after the main forward to compute that step's FPTT
    gradient, and restores the main forward's outgoing state afterwards. Tensors
    in a state snapshot are detached copies, so a memory still attached to a
    caller's graph does not make the snapshot fail.

    The replay reuses the sequence mask sampled by the main forward, which
    applies only to :class:`spikingjelly.activation_based.layer.Dropout`
    (including :class:`spikingjelly.activation_based.layer.Dropout2d`) and
    :class:`spikingjelly.activation_based.layer.DropConnectLinear` with
    ``invariant=True``; plain ``nn.Dropout`` and ``DropConnectLinear`` with
    ``invariant=False`` still sample fresh masks during the replay.

    The gradient of the auxiliary forward is stored as a copy, so clearing it in
    place with ``optimizer.zero_grad(set_to_none=False)`` does not change later
    updates. A parameter that the replayed step does not use contributes a zero
    gradient; when the replayed output does not depend on any parameter, the
    replayed loss has no graph, ``backward`` is skipped and every parameter
    contributes a zero gradient.

    :param model: the neural network
    :type model: nn.Module

    :param optimizer: the optimizer for the network
    :type optimizer: torch.optim.Optimizer

    :param x_seq: the input sequence
    :type x_seq: torch.Tensor

    :param target_seq: the target sequence
    :type target_seq: torch.Tensor

    :param f_loss_t: the loss function, which should have the formulation of
        ``def f_loss_t(y_t, target_t) -> torch.Tensor``
    :type f_loss_t: Callable

    :param alpha: positive coefficient of the dynamic regularizer in Algorithm 2
        of Kag and Saligrama. Each step adds ``alpha / 2`` times the sum of squares
        of ``w - w_ra - g / (2 * alpha)`` over all parameter elements to the loss.
        ``g`` is the previous step's replay gradient, initially zero on each call.
        Retune ``alpha`` if you used the previous per-tensor mean.
    :type alpha: float

    :param w_ra: the running-average list initialized by
        :func:`fptt_online_training_init_w_ra`, where each element corresponds
        to one optimizer parameter. Each replay updates the entries for trainable
        parameters. The last time step leaves the list unchanged.
    :type w_ra: list[torch.Tensor]


    :raises IndexError: Raised when ``target_seq`` is shorter than ``x_seq`` or
        ``w_ra`` is shorter than the optimizer parameter list
    :raises Exception: Any exception raised during model forward, loss computation, backward pass, or optimizer update is propagated unchanged

    ----

    * **代码示例 | Example**

    .. code-block:: python

        import torch
        from torch import nn
        from torch.nn import functional as F
        from spikingjelly.activation_based import functional, neuron
        from spikingjelly.activation_based.learning.online_learning import (
            fptt_online_training,
            fptt_online_training_init_w_ra,
        )

        net = nn.Sequential(
            nn.Linear(8, 4), neuron.IFNode(), nn.Linear(4, 2), neuron.IFNode()
        )

        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)

        T = 4
        N = 2
        w_ra = fptt_online_training_init_w_ra(optimizer)
        for epoch in range(2):
            x_seq = torch.rand([T, N, 8])
            target_seq = torch.rand([T, N, 2])

            fptt_online_training(
                model=net,
                optimizer=optimizer,
                x_seq=x_seq,
                target_seq=target_seq,
                f_loss_t=F.mse_loss,
                alpha=0.1,
                w_ra=w_ra,
            )
            functional.reset_net(net)
    """
    parameters = [
        parameter for group in optimizer.param_groups for parameter in group["params"]
    ]
    previous_gradients = [0.0] * len(parameters)
    memory_modules = tuple(
        module for module in model.modules() if isinstance(module, base.MemoryModule)
    )

    for t, x_t in enumerate(x_seq):
        target_t = target_seq[t]
        optimizer.zero_grad()

        # Detached copies: the incoming state may still be part of a caller's graph.
        incoming_states = [
            _detached_copy(module._memories) for module in memory_modules
        ]
        y_t = model(x_t)
        loss = f_loss_t(y_t, target_t)
        loss += (alpha / 2.0) * sum(
            F.mse_loss(
                parameter,
                w_ra[i] + previous_gradients[i] / (2.0 * alpha),
                reduction="sum",
            )
            for i, parameter in enumerate(parameters)
        )
        loss.backward()

        optimizer.step()
        detach_net(model)

        states = [_detached_copy(module._memories) for module in memory_modules]

        optimizer.zero_grad()
        if t < x_seq.shape[0] - 1:
            for module, state, after_main in zip(
                memory_modules, incoming_states, states
            ):
                module._memories = _replay_state(module, state, after_main)
            y_t = model(x_t)
            loss_t = f_loss_t(y_t, target_t)
            # A replayed step whose output does not depend on the parameters has no graph:
            # every parameter then gets the zero gradient below.
            if loss_t.requires_grad:
                loss_t.backward()
            with torch.no_grad():
                for i, parameter in enumerate(parameters):
                    if not parameter.requires_grad:
                        continue
                    # A parameter the replayed step does not use has no gradient: it is zero.
                    grad = (
                        parameter.grad
                        if parameter.grad is not None
                        else torch.zeros_like(parameter)
                    )
                    previous_gradients[i] = grad.clone()
                    w_ra[i] = (w_ra[i] + parameter) / 2.0 - grad / (2.0 * alpha)
        optimizer.zero_grad()

        for module, state in zip(memory_modules, states):
            module._memories = state


def ottt_online_training(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x_seq: torch.Tensor,
    target_seq: torch.Tensor,
    f_loss_t: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    online: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    **API Language** - :ref:`中文 <ottt_online_training-cn>` | :ref:`English <ottt_online_training-en>`

    ----

    .. _ottt_online_training-cn:

    * **中文**

    沿时间维逐步计算损失、反传并调用 ``detach_net`` 截断时间梯度。模型中的层决定
    学习规则。每步更新或序列末更新都不会自动重置网络。独立序列间由调用方执行
    ``reset_net``。异常会直接传出，已完成的更新不会回滚。

    :param model: 单步网络，每步返回一个张量。多输出模型须显式选择训练输出。
    :type model: torch.nn.Module
    :param optimizer: 优化器，本函数在每次梯度累积开始前清除梯度。
    :type optimizer: torch.optim.Optimizer
    :param x_seq: 输入，形状 ``[B, T, ...]``，T 为正的时间步数。
    :type x_seq: torch.Tensor
    :param target_seq: 目标，前两维须与输入的批量和时间步数一致。
    :type target_seq: torch.Tensor
    :param f_loss_t: 以当前输出和目标为参数，返回标量损失。求时间平均时在此除以 T。
    :type f_loss_t: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    :param online: True 表示每步更新参数，False 表示逐步累积梯度并在序列末更新一次。
    :type online: bool
    :return: 断图后的损失之和及按第 1 维堆叠的输出 ``[B, T, ...]``。
    :rtype: tuple[torch.Tensor, torch.Tensor]
    :raises ValueError: 批量或时间维缺失、不匹配、序列为空或损失不是标量。
    :raises TypeError: 模型或损失函数未返回张量。

    ----

    .. _ottt_online_training-en:

    * **English**

    Compute the loss, backpropagate and call ``detach_net`` at each step to cut
    temporal gradients. Layers in the model determine the learning rule. Neither
    update schedule resets the network. Call ``reset_net`` between independent
    sequences. Exceptions propagate without rolling back completed updates.

    :param model: Single-step network returning one tensor per step. Select the
        training output explicitly for a multi-output model.
    :type model: torch.nn.Module
    :param optimizer: Optimizer. Gradients are cleared before each accumulation.
    :type optimizer: torch.optim.Optimizer
    :param x_seq: Input of shape ``[B, T, ...]`` with T positive time steps.
    :type x_seq: torch.Tensor
    :param target_seq: Targets with the same batch and time dimensions as the input.
    :type target_seq: torch.Tensor
    :param f_loss_t: Return a scalar loss given the current output and target.
        Divide by T here for a time average.
    :type f_loss_t: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    :param online: True updates parameters at every step. False accumulates
        gradients step by step and updates once at the end of the sequence.
    :type online: bool
    :return: Detached sum of losses and detached outputs stacked along dimension 1
        with shape ``[B, T, ...]``.
    :rtype: tuple[torch.Tensor, torch.Tensor]
    :raises ValueError: Missing or mismatched batch or time dimensions, an empty
        sequence or a non-scalar loss.
    :raises TypeError: The model or loss function does not return a tensor.

    ----

    * **代码示例 | Example**

    .. code-block:: python

        import torch
        from torch import nn
        from spikingjelly.activation_based import functional, layer
        from spikingjelly.activation_based.learning import online_learning

        net = nn.Sequential(layer.OTTTLIF(nn.Linear(8, 4)), nn.Linear(4, 2))
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
        x = torch.rand(3, 4, 8)
        target = torch.rand(3, 4, 2)
        loss, outputs = online_learning.ottt_online_training(
            net,
            optimizer,
            x,
            target,
            lambda y, t: nn.functional.mse_loss(y, t) / x.size(1),
            online=False,
        )
        functional.reset_net(net)
    """
    if x_seq.ndim < 2 or x_seq.shape[:2] != target_seq.shape[:2] or x_seq.size(1) == 0:
        raise ValueError(
            "x_seq and target_seq must share [B, T, ...] dimensions with T > 0, "
            f"got {tuple(x_seq.shape)} and {tuple(target_seq.shape)}"
        )

    batch_loss = 0.0
    outputs = []
    if not online:
        optimizer.zero_grad()
    for x, target in zip(x_seq.transpose(0, 1), target_seq.transpose(0, 1)):
        if online:
            optimizer.zero_grad()
        y = model(x)
        if not isinstance(y, torch.Tensor):
            raise TypeError("model must return one tensor per step")
        loss = f_loss_t(y, target.contiguous())
        if not isinstance(loss, torch.Tensor):
            raise TypeError("f_loss_t must return a tensor")
        if loss.ndim != 0:
            raise ValueError(f"f_loss_t must return a scalar, got {tuple(loss.shape)}")
        loss.backward()
        if online:
            optimizer.step()
        # Other stateful layers in a mixed network may still carry a graph.
        detach_net(model)
        batch_loss += loss.detach()
        outputs.append(y.detach())

    if not online:
        optimizer.step()
    return batch_loss, torch.stack(outputs, dim=1)
