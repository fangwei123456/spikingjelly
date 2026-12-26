Online Learning Modules
+++++++++++++++++++++++

一个配对层保留传入投影的参数。选择需要历史输入的投影，其余层用普通
PyTorch 模块或 :class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`。
无状态读出只用当前脉冲。训练循环见
:func:`~spikingjelly.activation_based.learning.online_learning.ottt_online_training`。

A pair keeps the parameters of the supplied projection. Use traces only where
needed. Other layers can use ordinary PyTorch operations and
:class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`.
A stateless readout uses only current spikes. For a training loop, see
:func:`~spikingjelly.activation_based.learning.online_learning.ottt_online_training`.

SLTT、OTTT 和 DPET 层自行管理时间状态。投影和替代函数的子树中不能有
``MemoryModule``。需要独立状态的模块放在外层网络中。局部 ``functional_forward``
按注册顺序接收与 ``tuple(leaf.memories())`` 等长的状态，保留额外登记的状态。
训练和评估均校验历史状态的形状。整网请使用 ``base.to_functional_forward(net)``
和 ``tuple(base.extract_memories(net))``。

SLTT, OTTT and DPET own their temporal state. Projections and surrogates must
contain no ``MemoryModule`` at any depth. Place stateful operations in the outer
network. Local ``functional_forward`` accepts exactly one state per registered
memory in registration order and preserves additional registered states.
Training and evaluation both validate history shapes. For a network use
``base.to_functional_forward(net)`` with
``tuple(base.extract_memories(net))``.

规则与更新时机 | Rules and update timing
--------------------------------------------

SLTT 仅保留当前步的空间梯度。OTTT 和 DPET 都用投影实际收到的输入更新迹，
只在计算权重梯度时替换输入。记 :math:`h_t` 为放电前电压，:math:`g'` 为替代导数，
:math:`\theta` 为阈值。DPET 对每个样本在所有输出通道和位置上取平均。
偏置使用批内平均衰减，权重迹按样本保留各自的衰减。

SLTT keeps only current-step spatial gradients. OTTT and DPET trace the actual
input to the projection and substitute it only for the weight gradient. In DPET,
:math:`h_t` is the pre-reset voltage, :math:`g'` the surrogate derivative and
:math:`\theta` the threshold. The mean is over all output channels and positions
of one sample. Only the bias trace uses a batch-averaged decay.

.. math::

    e_t = x_t + \phi_t e_{t-1}, \qquad
    \phi_{t+1} =
    \begin{cases}
      0 & \text{SLTT},\\
      1 - 1/\tau & \text{OTTT},\\
      (1 - 1/\tau)(1 - \theta\,\mathrm{mean}(g'(h_t-\theta))) & \text{DPET}.
    \end{cases}

选中层直接接收一个已有的投影实例。下例保留第一层 BN 的位置，
第二层在神经元之后做 BN。移动 BN 会改变前向计算，框架不会自动调整。
``online=False`` 在序列内保持参数不变，每步反传平均损失的一项，最后只更新一次。
``online=True`` 每步都更新。两者都截断时间梯度。

Pass an existing projection to each selected layer. The first block below keeps
BN before the neuron. The second places it after the pair. Moving BN changes the
forward computation, so the framework leaves placement to the model author.
With ``online=False``, the example holds weights fixed, backpropagates one term
of the mean loss per step and updates once at the end. With ``online=True``,
weights change every step. Both schedules truncate temporal gradients.

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import functional, layer, neuron
    from spikingjelly.activation_based.learning.online_learning import ottt_online_training

    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        neuron.SLTTLIFNode(decay_input=False, v_reset=None),
        layer.DPETLIF(nn.Conv2d(8, 16, 3)),
        nn.BatchNorm2d(16),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        layer.OTTTLIF(nn.Linear(16, 32)),
        nn.Linear(32, 10),
    )
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    x = torch.randn(4, 3, 1, 8, 8)
    labels = torch.randint(10, (4, 1)).expand(-1, x.size(1))
    loss, logits = ottt_online_training(
        net, optimizer, x, labels,
        lambda y, target: nn.functional.cross_entropy(y, target) / x.size(1),
        online=False,
    )
    assert logits.shape == (4, 3, 10)
    functional.reset_net(net)

查看 ``net[3].projection.weight.grad`` 获取第二个卷积的梯度。训练时投影的
前向钩子不会触发。监控脉冲时把钩子挂在配对层上，电压从 ``v`` 读取。
模型训练时即使跳过反传也会推进迹。评估前应重置网络，避免沿用训练样本的电压。
保存的输入迹不随序列长度增长，返回的 ``logits`` 和可选的电压历史则会增长。

Inspect ``net[3].projection.weight.grad`` for the second convolution's gradient.
Training bypasses the inner projection's forward hooks. Monitor spikes on the
pair and read its voltage from ``v``. Training advances traces even on steps
without backward. Reset before evaluation to avoid carrying training voltages
into new samples. The input trace has a fixed size as the sequence grows.
The returned ``logits`` and optional voltage history grow with sequence length.

局部显式调用不写 ``v_seq``。整网显式调用和 checkpoint 可能跳过前向钩子，
也可能经普通前向追加电压历史。重放时从返回状态读取电压，将影响输出的计算写进
``forward``。

Local explicit calls leave ``v_seq`` untouched. Network-level explicit calls and
checkpointing may skip forward hooks or run a managed forward that appends to
the voltage history. Read replayed voltages from returned states and put
output transformations in ``forward``.

单步评估和 SLTT 一样使用硬阈值。CUDA 上默认训练内核按 FP32 充电后判阈，
评估的 Torch 参考路径使用当前数据类型。半精度下，阈值附近的脉冲可能随模式改变。

Single-step evaluation uses a hard threshold as in SLTT. On CUDA, the default
training kernel charges in FP32 before thresholding. The Torch evaluation path
uses the current dtype. With half precision, spikes near threshold can differ
between training and evaluation.

CIFAR-100 训练 | CIFAR-100 training
-----------------------------------

示例按需下载 CIFAR-100，使用八个卷积块的 VGG11，每个块在 LIF 发放后做批归一化。
同一批图像输入六步，各步的 TET 损失等权累加，序列末更新一次参数。
日志报告每步平均损失，以及初始模型和每轮末模型在测试集上的 top-1 准确率。
支持 BF16 的 CUDA 设备使用混合精度，其他设备使用 FP32。

The example downloads CIFAR-100 if needed and trains VGG11 with eight convolutional
blocks, each applying batch normalization after LIF firing. It repeats each image
for six steps, sums the equally weighted TET losses and updates the weights once.
It reports mean loss per step and test top-1 accuracy before training and after
each epoch. CUDA devices supporting BF16 use mixed precision. Other devices use FP32.

.. code-block:: bash

    python -m spikingjelly.activation_based.examples.online_learning \
        --data-dir ./data --rule dpet --epochs 300 --checkpoint ./runs/dpet.pt

比较三种规则时，将 ``dpet`` 换成 ``sltt`` 或 ``ottt``，每种规则使用独立的检查点。
``--checkpoint`` 可省略。指定时每轮保存最新进度，以相同命令重启可从下一轮继续。
总轮数决定余弦调度，续训时应保持不变。

To compare rules, replace ``dpet`` with ``sltt`` or ``ottt`` and use a separate
checkpoint for each rule. The optional ``--checkpoint`` saves the latest completed
epoch. Run the same command to resume at the next epoch. Keep the total epoch
count unchanged because it sets the cosine schedule.

参考文献 | References
---------------------

* `Spatial Learning Through Time <https://arxiv.org/abs/2302.14311>`_
* `Online Training Through Time for Spiking Neural Networks <https://openreview.net/forum?id=Siv3nHYHheI>`_
* *Dynamics-Projected Eligibility Traces for Online Training of Spiking Neural Networks*

API
---

.. automodule:: spikingjelly.activation_based.layer.online_learning
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr


.. _online-learning-vgg-weights:

迁移旧版 VGG 权重 | Migrating VGG weights
------------------------------------------

下例适用于旧版默认 OTTT VGG。使用相同的工厂、分类头、Dropout 和类别数创建新模型。
每个配对层取代相邻的两个模块。示例按实际拓扑匹配名称，不依赖检查点的键顺序。
保留原始权重，只在新序列开始时切换。若不能确认优化器参数组和顺序一致，重新创建优化器。

For a legacy default OTTT VGG, build the new model with the same factory, head,
dropout and class count. Each pair replaces two adjacent modules. The example
matches names from the model topology, independently of checkpoint key order.
Keep the original weights and switch at a sequence boundary. Recreate the optimizer
unless you have verified the parameter groups and their order.

.. code-block:: python

    def convert_vgg_weights(old_state, model):
        from spikingjelly.activation_based import layer

        names = {}
        for name in ("features", "classifier"):
            old_index = 0
            for index, module in enumerate(getattr(model, name)):
                paired = isinstance(module, (layer.OTTTLIF, layer.DPETLIF))
                source = module.projection if paired else module
                for key in source.state_dict():
                    old = f"{name}.{old_index}.{key}"
                    prefix = "projection." if paired else ""
                    names[old] = f"{name}.{index}.{prefix}{key}"
                old_index += 2 if paired else 1
        if old_state.keys() != names.keys() or len(set(names.values())) != len(names):
            raise ValueError("Check the VGG configuration and checkpoint keys")
        return {new: old_state[old] for old, new in names.items()}

对可信来源的旧权重字典 ``old_state``，执行
``model.load_state_dict(convert_vgg_weights(old_state, model), strict=True)``。
在相同输入上核对评估输出，再将新权重另存。请勿复用旧的显式记忆元组。

For a trusted legacy weight dictionary ``old_state``, call
``model.load_state_dict(convert_vgg_weights(old_state, model), strict=True)``.
Compare evaluation outputs on identical inputs before saving the new weights
separately. Start with fresh explicit states.
