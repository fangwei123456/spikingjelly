.. _qatari:

使用深度脉冲 Q 网络玩 Atari 游戏
====================================

本教程作者： `Ding Chen <https://github.com/lucifer2859>`_

本页暂无英文版，欢迎参与翻译。

你将用替代梯度训练深度脉冲 Q 网络（DSQN），根据 Atari 游戏画面选择动作。替代梯度用平滑函数的导数近似脉冲发放函数的导数，让网络能够反向传播。

从头搭建一个简单的深度脉冲 Q 网络
------------------------------------

在 PyTorch 中，用 ``nn.Sequential`` 将多个网络层串联起来，输入数据会依次流经各层。

将 Atari 游戏画面预处理成 :math:`84\times 84` 的灰度帧，再堆叠 4 帧，让网络能判断物体的运动方向。输出维度由环境的离散动作数决定。以 4 个动作为例：

.. code-block:: python

    import torch.nn as nn

    input_shape = (4, 84, 84)
    n_actions = 4
    net = nn.Sequential(
        nn.Conv2d(input_shape[0], 32, 8, 4),
        nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 512),
        nn.ReLU(),
        nn.Linear(512, n_actions)
    )

将 ReLU 替换成 LIF 神经元，并使用 ``spikingjelly.activation_based.layer`` 中的连接层，即可搭建对应的脉冲网络：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer, neuron, surrogate

    input_shape = (4, 84, 84)
    n_actions = 4
    net = nn.Sequential(
        layer.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
        neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
        layer.Conv2d(32, 64, kernel_size=4, stride=2),
        neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
        layer.Conv2d(64, 64, kernel_size=3, stride=1),
        neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
        layer.Flatten(),
        layer.Linear(64 * 7 * 7, 512),
        neuron.LIFNode(surrogate_function=surrogate.ATan(), detach_reset=True),
        layer.Linear(512, n_actions),
        neuron.NonSpikingLIFNode(decode="max-mem")
    )

输入中的 4 个通道对应堆叠的灰度帧，``n_actions`` 应与环境的动作数一致。将同一批画面重复输入 ``T`` 步，网络会为每个动作输出一个 Q 值，即该动作的预期累计回报：

.. code-block:: python

    functional.set_step_mode(net, step_mode="m")
    T = 8
    frames = torch.rand(2, *input_shape)
    q = net(frames.unsqueeze(0).expand(T, -1, -1, -1, -1))
    print(q.shape)  # torch.Size([2, 4])
    functional.reset_net(net)


``neuron.NonSpikingLIFNode`` 的 ``decode`` 参数决定如何从膜电压序列中取出 Q 值。脉冲层使用 ``surrogate.ATan`` 计算替代梯度。完整脚本还支持 ``fr-mlp``：对最后一层 LIF 的脉冲在时间维取平均，再接 ``nn.Linear`` 输出 Q 值。

膜电压解码有四种选择：

- ``last-mem`` 取最后一步的膜电压。
- ``max-mem`` 取最大膜电压。
- ``max-abs-mem`` 取绝对值最大的膜电压，保留原符号。
- ``mean-mem`` 取平均膜电压。

训练 DSQN
-----------

先设置学习率和仿真步数 ``T``。训练脚本使用 Adam 优化器，第一个卷积层与随后的脉冲神经元层构成可学习的编码器。

DSQN 沿用 DQN 的损失函数。每次决策时，网络仿真 ``T`` 步并解码输出。仿真结束后调用 ``functional.reset_net(net)`` 重置网络，避免上一次决策的状态影响下一次决策。

DSQN 的完整代码位于 ``spikingjelly/activation_based/examples/dsqn``。在仓库根目录安装强化学习依赖，再进入示例目录运行脚本，以便加载本地 ``ptan`` 和 ``utils`` 包。

.. code-block:: shell

    uv pip install -e ".[rl]"
    cd spikingjelly/activation_based/examples/dsqn
    python train.py --cuda --game breakout --T 8 --dec_type max-mem --seed 123

在 CPU 上运行时，去掉 ``--cuda``。示例通过 Gymnasium 和 ALE 运行 Atari。训练时丢失一条生命就结束当前回合，评估时则按整局游戏计分。
环境返回由四张灰度图组成的元组，相邻经验可共享其中的图像。用 ``np.asarray(obs)`` 可得到
形状为 ``(4, 84, 84)`` 的单条观测数组。

``--frame_num`` 指定累计训练步数，每步对应一条经验。即使回合尚未结束，达到上限也会保存检查点并停止。
断点续训时会先补充经验回放缓冲区，这部分交互不计入训练步数。

增大仿真步数 ``T`` 会增加反向传播时保存的中间状态和显存占用。过长的序列还可能导致随时间反向传播（BPTT）时梯度衰减或爆炸，因此应根据验证结果选择 ``T``。

训练结果
--------

详细的训练结果与分析可以参见 `相关论文 <https://arxiv.org/abs/2201.09754>`_。
