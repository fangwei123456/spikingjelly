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
    f_loss_t: Callable,
    online: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    **API Language** - :ref:`中文 <ottt_online_training-cn>` | :ref:`English <ottt_online_training-en>`

    ----

    .. _ottt_online_training-cn:

    * **中文**

    使用 OTTT 在线训练方法训练网络，也可用于文献中提到的 SLTT 训练。函数会先将
    ``x_seq`` 和 ``target_seq`` 从 ``[B, T, ...]`` 转置为 ``[T, B, ...]``，然后沿时间维逐步执行
    前向与反向传播。每个时间步在 ``backward`` 之后都会调用 ``detach_net``，将神经元状态从当
    前计算图中分离，避免下一步再次 ``backward`` 时触发二次反传。若 ``online`` 为 ``True``，
    则每个时间步都会执行一次参数更新；否则先累积整段序列的梯度，再在最后统一更新。

    该函数要求 ``x_seq`` 与 ``target_seq`` 的前两维分别表示 batch 和 time，且
    两者在这两维上的长度一致。

    :param model: 神经网络
    :type model: nn.Module

    :param optimizer: 网络使用的优化器
    :type optimizer: torch.optim.Optimizer

    :param x_seq: 输入序列，形状为 ``[B, T, ...]``
    :type x_seq: torch.Tensor

    :param target_seq: 目标序列，形状为 ``[B, T, ...]``
    :type target_seq: torch.Tensor

    :param f_loss_t: 单个时间步的损失函数，调用形式应为 ``f_loss_t(y_t, target_t) -> torch.Tensor``
    :type f_loss_t: Callable

    :param online: 是否在每个时间步在线更新参数；若为 ``False``，则仅在整段序列结束后更新一次
    :type online: bool

    :return: ``(batch_loss, y_all)``，其中 ``batch_loss`` 是各时间步损失之和，
        ``y_all`` 是形状为 ``[B, T, ...]`` 的按时间堆叠且已 detach 的输出
    :rtype: tuple[torch.Tensor, torch.Tensor]

    :raises IndexError: 若 ``target_seq`` 与 ``x_seq`` 在时间维长度不一致，则按时间步索引时会抛出异常
    :raises Exception: 任何模型前向、损失计算、反向传播或优化器更新异常都会原样向上传播

    ----

    .. _ottt_online_training-en:

    * **English**

    The OTTT online training method is proposed by `Online Training Through Time for Spiking Neural Networks <https://openreview.net/forum?id=Siv3nHYHheI>`_.
    This function can also be used for SLTT training method proposed by `Towards Memory- and Time-Efficient Backpropagation for Training Spiking Neural Networks <https://openaccess.thecvf.com/content/ICCV2023/html/Meng_Towards_Memory-_and_Time-Efficient_Backpropagation_for_Training_Spiking_Neural_Networks_ICCV_2023_paper.html>`_ .
    It first transposes ``x_seq`` and ``target_seq`` from ``[B, T, ...]`` to
    ``[T, B, ...]`` and then runs forward and backward passes step by step along
    the time dimension. After each ``backward``, ``detach_net`` is called so that
    neuron states are disconnected from the current graph; otherwise the next
    time step raises ``RuntimeError`` for a second backward through the same
    graph. If ``online`` is ``True``, the optimizer updates
    parameters at every time step; otherwise, gradients are accumulated through
    the whole sequence and applied once at the end.

    The function expects ``x_seq`` and ``target_seq`` to use batch and time as
    the first two dimensions and to share the same sizes on those dimensions.

    :param model: the neural network
    :type model: nn.Module

    :param optimizer: the optimizer for the network
    :type optimizer: torch.optim.Optimizer

    :param x_seq: the input sequence with ``shape=[B, T, ...]``
    :type x_seq: torch.Tensor

    :param target_seq: the target sequence with ``shape=[B, T, ...]``
    :type target_seq: torch.Tensor

    :param f_loss_t: the loss function, which should have the formulation of
        ``def f_loss_t(y_t, target_t) -> torch.Tensor``
    :type f_loss_t: Callable

    :param online: whether to update parameters online at each time step or to
        accumulate gradients through time steps
    :type online: bool

    :return: ``(batch_loss, y_all)``, where ``batch_loss`` is the sum of per-step
        losses and ``y_all`` is the detached stacked output with
        ``shape=[B, T, ...]``
    :rtype: tuple[torch.Tensor, torch.Tensor]

    :raises IndexError: Raised when ``target_seq`` and ``x_seq`` do not match on the time dimension
    :raises Exception: Any exception raised during model forward, loss computation, backward pass, or optimizer update is propagated unchanged

    ----

    * **代码示例 | Example**

    .. code-block:: python

        import torch
        from torch import nn
        from torch.nn import functional as F
        from spikingjelly.activation_based import functional, neuron, layer
        from spikingjelly.activation_based.learning import online_learning

        net = layer.OTTTSequential(
            nn.Linear(8, 4), neuron.OTTTLIFNode(), nn.Linear(4, 2), neuron.LIFNode()
        )

        optimizer = torch.optim.SGD(net.parameters(), lr=0.1)

        T = 4
        N = 2
        online = True
        for epoch in range(2):
            x_seq = torch.rand([N, T, 8])
            target_seq = torch.rand([N, T, 2])

            online_learning.ottt_online_training(
                model=net,
                optimizer=optimizer,
                x_seq=x_seq,
                target_seq=target_seq,
                f_loss_t=F.mse_loss,
                online=online,
            )
            functional.reset_net(net)
    """

    x_seq = x_seq.transpose(0, 1)
    target_seq = target_seq.transpose(0, 1)

    batch_loss = 0.0
    y_all = []
    if not online:
        optimizer.zero_grad()
    for t, x_t in enumerate(x_seq):
        target_t = target_seq[t]
        if online:
            optimizer.zero_grad()

        y_t = model(x_t)
        if isinstance(y_t, (list, tuple)):
            y_t = y_t[0]
        loss = f_loss_t(y_t, target_t.contiguous())

        loss.backward()

        if online:
            optimizer.step()

        # OTTT/SLTT only use the current-step graph. Hidden states (membrane,
        # traces) must be detached, or the next time step's backward tries to
        # traverse an already-freed graph (issue #593).
        detach_net(model)

        batch_loss += loss.detach()
        y_all.append(y_t.detach())

    if not online:
        optimizer.step()

    y_all = torch.stack(y_all, dim=1)

    return batch_loss, y_all
