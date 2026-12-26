自连接和有状态突触
======================================

本教程作者： `fangwei123456 <https://github.com/fangwei123456>`_

English version: :doc:`../en/recurrent_connection_and_stateful_synapse`

自连接模块
-----------------------
自连接指的是从输出到输入的连接，例如 [#Effective]_ 一文中的脉冲循环神经网络（SRNN），如下图所示：

.. image:: ../../_static/tutorials/15_recurrent_connection_and_stateful_synapse/SRNN_example.*
    :width: 100%

:class:`~spikingjelly.activation_based.layer.RecurrentContainer` 将上一步的输出
和本步输入依次交给 ``combine(previous, current)``，再用 ``sub_module``
计算本步输出。默认的 ``torch.add`` 要求每步输入、输出同形。
若输出末维的宽度不同，请传入 ``out_features`` 和能处理这两种宽度的
``combine``。有状态的组合函数应写成 ``nn.Module``，以便一起管理其状态。

记本步外部输入为 :math:`x[t]`，子模块的输入和输出分别为 :math:`i[t]` 和
:math:`y[t]`，则

.. math::

    i[t] = f(y[t-1], x[t])

其中 :math:`f` 是用户自定义的逐元素操作。默认 :math:`y[-1] = 0`。

用 ``RecurrentContainer`` 包装一个 IF 神经元，逐元素操作设置为加法，因而

.. math::

    i[t] = x[t] + y[t-1].

输入序列为 :math:`x[t]=[1.5, 0, ..., 0]`：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, functional, neuron

    T = 8
    N = 1

    net = layer.RecurrentContainer(neuron.IFNode())
    print(net)
    x = torch.zeros([T, N])
    x[0] = 1.5
    for t in range(T):
        print(t, f'x[t]={x[t]}, s[t]={net(x[t])}')

    functional.reset_net(net)

脉冲输出如下。

.. code-block:: bash

    0 x[t]=tensor([1.5000]), s[t]=tensor([1.])
    1 x[t]=tensor([0.]), s[t]=tensor([1.])
    2 x[t]=tensor([0.]), s[t]=tensor([1.])
    3 x[t]=tensor([0.]), s[t]=tensor([1.])
    4 x[t]=tensor([0.]), s[t]=tensor([1.])
    5 x[t]=tensor([0.]), s[t]=tensor([1.])
    6 x[t]=tensor([0.]), s[t]=tensor([1.])
    7 x[t]=tensor([0.]), s[t]=tensor([1.])

反馈 ``history.y`` 和神经元的 ``sub_module.v`` 分别登记。
``net.history.reset()`` 仅清除反馈，``functional.reset_net(net)`` 重置两者。
截断反向传播时用 ``functional.detach_net(net)`` 同时分离两条梯度路径。
若普通前向在序列中途失败，请在复用前重置网络。显式调用时即使抛出异常，
也会恢复调用前的状态。

.. code-block:: python

    import torch
    from spikingjelly.activation_based import base, layer, neuron

    net = layer.RecurrentContainer(neuron.IFNode())
    step = base.to_functional_forward(net)
    initial = tuple(base.extract_memories(net))
    x = torch.tensor([[0.625]])
    (first,), state = step((x,), initial)
    (second,), _ = step((x,), state)
    assert first.item() == 0 and second.item() == 1
    assert tuple(base.extract_memories(net)) == initial

可以发现，由于存在自连接，即便 :math:`t \ge 1` 时 :math:`x[t]=0`，由于输出的脉冲能传回到输入，神经元也能持续释放脉冲。

可以使用 :class:`spikingjelly.activation_based.layer.LinearRecurrentContainer` 实现更复杂的全连接形式的自连接。

有状态的突触
-----------------------

[#Unsupervised]_ [#Exploiting]_ 等文章使用有状态的突触。将 :class:`spikingjelly.activation_based.layer.SynapseFilter` 放在普通无状
态突触的后面，对突触输出的电流进行滤波，就可以得到有状态的突触，例如：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import layer, functional, neuron

    stateful_conv = nn.Sequential(
        layer.Conv2d(3, 16, kernel_size=3, padding=1, stride=1),
        layer.SynapseFilter(tau=100.)
    )

Sequential FashionMNIST上的对比实验
-------------------------------------
你将用三个网络对Sequential FashionMNIST进行分类。每张图像按列输入，网络需要保留之前各列的信息，才能判断图像类别：

.. image:: ../../_static/tutorials/recurrent_connection_and_stateful_synapse/samples/a.*
    :width: 50%

下图中展示了被读入的列：

.. image:: ../../_static/tutorials/recurrent_connection_and_stateful_synapse/samples/b.*
    :width: 50%

首先导入相关的包：

.. code:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import neuron, surrogate, layer, functional

我们定义一个普通的前馈网络 ``PlainNet``：

.. code:: python

    class PlainNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                layer.Linear(28, 32),
                neuron.IFNode(surrogate_function=surrogate.ATan()),
                layer.Linear(32, 10),
                neuron.IFNode(surrogate_function=surrogate.ATan())
            )

        def forward(self, x: torch.Tensor):
            return self.fc(x).mean(0)

我们在 ``PlainNet`` 的第一层脉冲神经元后增加一个 :class:`spikingjelly.activation_based.layer.SynapseFilter`，得到一个新的网络 ``StatefulSynapseNet``：

.. code:: python

    class StatefulSynapseNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Sequential(
                layer.Linear(28, 32),
                neuron.IFNode(surrogate_function=surrogate.ATan()),
                layer.SynapseFilter(tau=2., learnable=True),
                layer.Linear(32, 10),
                neuron.IFNode(surrogate_function=surrogate.ATan())
            )

        def forward(self, x: torch.Tensor):
            return self.fc(x).mean(0)

我们给 ``PlainNet`` 的第一层脉冲神经元增加一个反馈连接 :class:`spikingjelly.activation_based.layer.LinearRecurrentContainer` 得到 ``FeedBackNet``：

.. code:: python

    class FeedBackNet(nn.Module):
        def __init__(self):
            super().__init__()

            self.fc = nn.Sequential(
                layer.Linear(28, 32),
                layer.LinearRecurrentContainer(
                    neuron.IFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
                    in_features=32, out_features=32, bias=True
                ),
                layer.Linear(32, 10),
                neuron.IFNode(surrogate_function=surrogate.ATan())
            )

        def forward(self, x: torch.Tensor):
            return self.fc(x).mean(0)

这三个网络都按列读取图像，因此输入是一个以图像宽度为时间维的序列。三者的使用方式相同：

.. code:: python

    net = FeedBackNet()
    # 'functional.set_step_mode' 不会把 LinearRecurrentContainer 内的神经元设为 step_mode = 'm'
    functional.set_step_mode(net, step_mode='m')
    img = torch.rand(2, 1, 28, 28)
    img = img.squeeze(1).permute(2, 0, 1)  # [N, 1, H, W] -> [W, N, H]，视作 [T, N, H]
    out_fr = net(img)
    print(out_fr.shape)  # torch.Size([2, 10])
    # SNN 的神经元带有“记忆”，因此每个 batch 结束后需要重置
    functional.reset_net(net)

下图展示了3种网络的结构：

.. image:: ../../_static/tutorials/recurrent_connection_and_stateful_synapse/ppt/nets.png
    :width: 100%

完整的代码位于 `spikingjelly.activation_based.examples.rsnn_sequential_fmnist <https://github.com/fangwei123456/spikingjelly/blob/master/spikingjelly/activation_based/examples/rsnn_sequential_fmnist.py>`_。我们可以通过命令行直接运行。运行参数为：

.. code-block:: shell

    python -m spikingjelly.activation_based.examples.rsnn_sequential_fmnist --help

分别训练3个模型：

.. code:: shell

    python -m spikingjelly.activation_based.examples.rsnn_sequential_fmnist -device cuda:0 -b 256 -epochs 64 -data-dir /datasets/FashionMNIST/ -amp -opt sgd -lr 0.1 -j 8 -model plain

    python -m spikingjelly.activation_based.examples.rsnn_sequential_fmnist -device cuda:0 -b 256 -epochs 64 -data-dir /datasets/FashionMNIST/ -amp -opt sgd -lr 0.1 -j 8 -model fb

    python -m spikingjelly.activation_based.examples.rsnn_sequential_fmnist -device cuda:0 -b 256 -epochs 64 -data-dir /datasets/FashionMNIST/ -amp -opt sgd -lr 0.1 -j 8 -model ss

上述三条训练命令的参考结果：

.. image:: ../../_static/tutorials/recurrent_connection_and_stateful_synapse/rsnn_train_acc.*
    :width: 100%


.. image:: ../../_static/tutorials/recurrent_connection_and_stateful_synapse/rsnn_test_acc.*
    :width: 100%


在这些训练中，``StatefulSynapseNet`` 和 ``FeedBackNet`` 在逐列分类任务上的正确率高于 ``PlainNet``。

.. [#Effective] Yin B, Corradi F, Bohté S M. Effective and efficient computation with multiple-timescale spiking recurrent neural networks[C]//International Conference on Neuromorphic Systems 2020. 2020: 1-8.

.. [#Unsupervised] Diehl P U, Cook M. Unsupervised learning of digit recognition using spike-timing-dependent plasticity[J]. Frontiers in computational neuroscience, 2015, 9: 99.

.. [#Exploiting] Fang H, Shrestha A, Zhao Z, et al. Exploiting Neuron and Synapse Filter Dynamics in Spatial Temporal Learning of Deep Spiking Neural Network[J].
