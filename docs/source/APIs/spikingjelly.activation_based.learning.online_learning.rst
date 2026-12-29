Forward Propagation Through Time (FPTT)
++++++++++++++++++++++++++++++++++++++++++

.. _fptt-loop:

训练循环 | Training loop
------------------------

``learning.FPTTRegularizer`` 管理平均参数和辅助梯度，训练循环负责两次反传与参数更新。
正则器状态与网络记忆分开保存，``reset_net`` 不会清除它们。为每个优化器构造一次正则器。
每段独立序列开始时重置网络并调用 ``start_sequence()``，清除上一步的辅助梯度
:math:`g`，保留跨序列的平均参数 :math:`\bar W`。主损失加上以下正则项。

``learning.FPTTRegularizer`` owns the running averages and auxiliary gradients.
The training loop runs both backward passes and steps the optimizer. Save the
regularizer state separately from network memories. ``reset_net`` leaves it
intact. Construct the regularizer once per optimizer.
For each independent sequence, reset the network and call ``start_sequence()``.
This clears the previous auxiliary gradient :math:`g` and keeps the running
averages :math:`\bar W`. Add the following penalty to the main task loss.

.. math::

    R(W) = \frac{\alpha}{2}
    \left\|W-\bar W-\frac{g}{2\alpha}\right\|_2^2.

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import functional, learning, neuron

    net = nn.Sequential(nn.Linear(8, 4), neuron.LIFNode(), nn.Linear(4, 2))
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    reg = learning.FPTTRegularizer(optimizer, alpha=0.1)
    criterion = nn.MSELoss()
    x_seq = torch.randn(4, 2, 8)
    targets = torch.randn(4, 2, 2)

    functional.reset_net(net)
    reg.start_sequence()
    for t, (x, target) in enumerate(zip(x_seq, targets, strict=True)):
        replay = reg.snapshot(net) if t + 1 < len(x_seq) else None
        optimizer.zero_grad()
        loss = criterion(net(x), target) + reg.penalty()
        loss.backward()
        optimizer.step()
        functional.detach_net(net)

        if replay is not None:
            optimizer.zero_grad()
            with replay:
                auxiliary = criterion(net(x), target)
                if auxiliary.requires_grad:
                    auxiliary.backward()
            reg.update()

除了末步，用更新后的权重从该步开始时的记忆重放同一输入。只反传任务损失。
``update()`` 读取辅助梯度并按下式更新平均参数。重放期间不再调用
``optimizer.step()``。若使用混合精度，确保 ``update()`` 读取未缩放、未裁剪的
梯度。训练态 BN 的统计量也会在重放时更新。

Except on the last step, replay the same input with the new weights and the
step's incoming memories. Backpropagate only the task loss. Call ``update()``
with unscaled, unclipped gradients in ``.grad``, including under mixed precision.
It updates the averages as follows. Do not step the optimizer during replay.
Training BatchNorm updates its running statistics on both forwards.

.. math::

    g \leftarrow \nabla_W \ell_t(W), \qquad
    \bar W \leftarrow (\bar W + W)/2 - g/(2\alpha).

可以在独立序列之间保存 ``reg.state_dict()``，同时保存模型和优化器。
用相同参数顺序和系数重建正则器后，调用 ``reg.load_state_dict(...)``。
如果旧检查点只保存了 ``w_ra``，可在序列边界按下例迁移。
旧版按每个张量的均方差调节过的 ``alpha`` 需要重新调节。

Save ``reg.state_dict()`` alongside the model and optimizer between sequences.
Recreate the regularizer with the same parameter order and coefficient before
calling ``reg.load_state_dict(...)``. To migrate a legacy ``w_ra`` list at a
sequence boundary, use the following after constructing a fresh regularizer.
Retune ``alpha`` if you used the older per-tensor mean penalty.

.. code-block:: python

    reg.load_state_dict({**reg.state_dict(), "averages": w_ra})

Reference: `Kag and Saligrama, Algorithm 2 <https://proceedings.mlr.press/v139/kag21a/kag21a.pdf#page=5>`_.

API
---

.. automodule:: spikingjelly.activation_based.learning.online_learning
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr, jit_*
