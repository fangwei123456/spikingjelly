自连接和有状态突触
======================================

本教程作者： `fangwei123456 <https://github.com/fangwei123456>`_

English version: :doc:`../en/recurrent_connection_and_stateful_synapse`

自连接模块
-----------------------
自连接指的是从输出到输入的连接，例如 [#Effective]_ 一文中的脉冲循环神经网络（SRNN），如下图所示：

.. image:: ../../_static/tutorials/15_recurrent_connection_and_stateful_synapse/SRNN_example.*
    :width: 100%

:class:`~spikingjelly.activation_based.layer.ElementWiseRecurrentContainer`
先计算 ``element_wise_function(previous, current)``，再将结果传给子模块。
每步输入和输出的形状必须相同。

有状态的子模块和反馈函数需要提供显式前向接口。构造容器时会检查这些接口，
对于普通的 ``nn.Sequential`` 则逐层检查。构造成功后，还应实际调用一次
``net.functional_forward``。例如，若继承 ``SimpleIFNode`` 并只重写
``neuronal_charge``，构造容器时不会报错，但显式调用会抛出 ``NotImplementedError``。
请同时实现 ``single_step_functional_forward``，见 :doc:`neuron`。

记本步外部输入为 :math:`x[t]`，子模块的输入和输出分别为 :math:`i[t]` 和
:math:`y[t]`，则

.. math::

    i[t] = f(y[t-1], x[t])

其中 :math:`f` 是用户自定义的逐元素操作。默认 :math:`y[-1] = 0`。

用 ``ElementWiseRecurrentContainer`` 包装一个 IF 神经元，逐元素操作设置为加法，因而

.. math::

    i[t] = x[t] + y[t-1].

第一个时间步输入 1.5，后续时间步的外部输入均为 0。

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, functional, neuron

    T = 8
    N = 1

    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add)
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

第一步的脉冲会反馈到下一步。即使后续外部输入均为零，神经元仍能持续发放脉冲。

容器在 ``y`` 中保存反馈，神经元在 ``sub_module.v`` 中保存膜电位。
``net.reset()`` 仅清除反馈。用 ``functional.reset_net(net)`` 重置两者，
用 ``functional.detach_net(net)`` 同时截断两条梯度路径。

若普通前向在序列中途失败，请在复用前重置网络。
原生 ``functional_forward`` 不修改已登记的状态。
重放示例见 :doc:`../../APIs/spikingjelly.activation_based.base`。

:class:`~spikingjelly.activation_based.layer.LinearRecurrentContainer`
将当前输入与上一步输出拼接后进行线性投影。
当 ``bias=False`` 且权重固定为 :math:`[I\;R]` 时，
子模块输入的每一行是 :math:`x[t]+y[t-1]R^\top`。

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
