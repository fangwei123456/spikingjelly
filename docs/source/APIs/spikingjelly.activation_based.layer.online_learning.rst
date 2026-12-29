Online Learning Modules
+++++++++++++++++++++++

将需要输入资格迹的投影与其驱动的 LIF 配对，保留原有参数。其余层用普通
PyTorch 模块或 :class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`。
无状态读出只用当前脉冲。

Pair each projection that needs an input eligibility trace with the LIF it drives.
The pair retains the supplied parameters. Other layers can use ordinary PyTorch
operations and
:class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`.
A stateless readout uses only current spikes.

SLTT、OTTT 和 DPET 自行登记电压及所需的迹。投影和替代函数只接收张量，
不能持有时间状态。可以把在线层放入循环容器，容器的反馈状态排在子层状态之前。
对单层或复合模块调用原生 ``functional_forward`` 时，按
``tuple(base.extract_memories(module))`` 的顺序传入完整子树状态。
整网重放请使用 ``base.to_functional_forward(net)``。

SLTT, OTTT and DPET register their own voltage and any required traces.
Projections and surrogates take tensors only and cannot own temporal state.
In a recurrent container, the feedback state precedes the online layer's states.
For native ``functional_forward`` on a layer or composite, supply the entire
subtree state in the order of ``tuple(base.extract_memories(module))``.
Use ``base.to_functional_forward(net)`` for network replay.

.. _online-learning-loop:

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
示例在序列开始前清空梯度，每步反传时间平均损失的一项并断图，序列末更新一次。
若要每步更新，将 ``zero_grad()`` 和 ``step()`` 分别移到循环体开头和末尾。

Pass an existing projection to each selected layer. The first block below keeps
BN before the neuron. The second places it after the pair. Moving BN changes the
forward computation, so the framework leaves placement to the model author.
Clear gradients before the sequence, backpropagate one term of the mean loss
and detach state at each step, then update once. To update every step, move
``zero_grad()`` and ``step()`` to the start and end of the loop body.

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import functional, layer, neuron

    net = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        neuron.SLTTLIFNode(decay_input=False, v_reset=None),
        layer.DPETProjLIF(nn.Conv2d(8, 16, 3)),
        nn.BatchNorm2d(16),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        layer.OTTTProjLIF(nn.Linear(16, 32)),
        nn.Linear(32, 10),
    )
    optimizer = torch.optim.SGD(net.parameters(), lr=0.01)
    x = torch.randn(4, 3, 1, 8, 8)
    labels = torch.randint(10, (4, 1)).expand(-1, x.size(1))
    functional.reset_net(net)
    optimizer.zero_grad()
    outputs = []
    for t in range(x.size(1)):
        y = net(x[:, t])
        loss = nn.functional.cross_entropy(y, labels[:, t]) / x.size(1)
        loss.backward()
        functional.detach_net(net)
        outputs.append(y.detach())
    optimizer.step()
    logits = torch.stack(outputs, dim=1)
    assert logits.shape == (4, 3, 10)

查看 ``net[3].projection.weight.grad`` 获取第二个卷积的梯度。训练时自定义反向
直接使用投影参数，内部投影的前向钩子不会触发；评估时正常调用投影模块及其钩子。
配对层自身继承 ``BaseNode``，内部不嵌套 ``LIFNode``。
监控脉冲时把钩子挂在配对层上，电压从 ``v`` 读取。
模型训练时即使跳过反传也会推进迹。评估前应重置网络，避免沿用训练样本的电压。
保存的输入迹不随序列长度增长，堆叠的 ``logits`` 和可选的电压历史则会增长。

Inspect ``net[3].projection.weight.grad`` for the second convolution's gradient.
During training, the custom backward uses projection parameters directly and
bypasses the inner projection's forward hooks. Evaluation calls the projection
module and its hooks. The pair inherits from ``BaseNode`` and has no nested
``LIFNode``. Monitor spikes on the pair and read its voltage from ``v``.
Training advances traces even on steps
without backward. Reset before evaluation to avoid carrying training voltages
into new samples. The input trace has a fixed size as the sequence grows.
The stacked ``logits`` and optional voltage history grow with sequence length.

原生显式调用不写 ``v_seq``。整网重放与 checkpoint 执行普通前向钩子并恢复原有
电压记录。钩子可能在反向重算时再次触发。

Native transitions leave ``v_seq`` untouched. Network replay and checkpointing
run ordinary forward hooks and restore the previous voltage history. Hooks
may fire again during backward recomputation.

单步评估和 SLTT 一样使用硬阈值。CUDA 上默认训练内核按 FP32 充电后判阈，
评估的 Torch 参考路径使用当前数据类型。半精度下，阈值附近的脉冲可能随模式改变。

Single-step evaluation uses a hard threshold as in SLTT. On CUDA, the default
training kernel charges in FP32 before thresholding. The Torch evaluation path
uses the current dtype. With half precision, spikes near threshold can differ
between training and evaluation.

CIFAR-100 训练 | CIFAR-100 training
-----------------------------------

示例按需下载 CIFAR-100，使用八个卷积块的 VGG11，每个块在 LIF 发放后做批归一化。
SLTT、OTTT 和 DPET 对同一批图像输入六步，各步的 TET 损失等权累加，序列末更新一次参数。
日志报告每步平均损失，以及初始模型和每轮末模型在测试集上的 top-1 准确率。
支持 BF16 的 CUDA 设备使用混合精度，其他设备使用 FP32。

The example downloads CIFAR-100 if needed and trains VGG11 with eight convolutional
blocks, each applying batch normalization after LIF firing. For SLTT, OTTT and
DPET it repeats each image
for six steps, sums the equally weighted TET losses and updates the weights once.
It reports mean loss per step and test top-1 accuracy before training and after
each epoch. CUDA devices supporting BF16 use mixed precision. Other devices use FP32.

.. code-block:: bash

    python -m spikingjelly.activation_based.examples.online_learning \
        --data-dir ./data --rule dpet --epochs 300 --checkpoint ./runs/dpet.pt

使用 ``--rule fptt`` 时，同一 VGG11 使用普通软重置 LIF 和
:ref:`动态正则项 <fptt-loop>` （``alpha=0.1``）。每步裁剪主梯度并更新一次，
前五步重放任务损失。每批训练态 BN 更新十一次。日志仅统计六步主任务损失，
检查点还保存正则器状态。

With ``--rule fptt``, VGG11 uses ordinary soft-reset LIF neurons and
:ref:`dynamic regularization <fptt-loop>` (``alpha=0.1``). It clips the main
gradients and steps the optimizer at each of six steps. The first five steps
also replay the task loss, giving eleven training BatchNorm updates per batch.
Logs include only the six main task losses. Checkpoints include regularizer state.

可将 ``dpet`` 换成 ``sltt``、``ottt`` 或 ``fptt``。每种规则使用独立的检查点。
``--checkpoint`` 可省略。指定时每轮保存最新进度，以相同命令重启可从下一轮继续。
总轮数决定余弦调度，续训时应保持不变。

Replace ``dpet`` with ``sltt``, ``ottt`` or ``fptt`` and use a separate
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
                paired = isinstance(module, (layer.OTTTProjLIF, layer.DPETProjLIF))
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
