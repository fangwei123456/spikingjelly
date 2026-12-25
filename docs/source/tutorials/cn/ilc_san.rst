使用层内连接增强的脉冲行动器网络进行连续动作空间下的强化学习
=================================================================

本教程作者： `Ding Chen <https://github.com/lucifer2859>`_

本页暂无英文版，欢迎参与翻译。

你将用替代梯度训练层内连接增强的脉冲行动器网络（ILC-SAN），将环境状态映射为连续动作。替代梯度用平滑函数的导数近似脉冲发放函数的导数，让网络能够反向传播。

从头搭建一个 `层内连接增强的脉冲行动器网络 <https://ieeexplore.ieee.org/document/10423179>`_
-----------------------------------------------------------------------------------------------

TD3 算法联合训练一个行动器和两个评价器（critic）。行动器先将状态编码为脉冲序列，再用骨干 SNN 处理，最后通过群体解码器输出连续动作：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import encoding
    from spikingjelly.activation_based.examples.ilc_san.ilc_san import SpikeMLP, PopDecoder

    class PopSpikeActor(nn.Module):
        def __init__(self, obs_dim, act_dim, enc_pop_dim, dec_pop_dim, hidden_sizes,
                     mean_range, std, spike_ts, encode, decode, act_limit):
            super().__init__()
            self.act_limit = act_limit
            self.obs_dim = obs_dim
            self.act_dim = act_dim
            self.spike_ts = spike_ts

            if encode == 'pop-det':
                self.encoder = encoding.PopSpikeEncoderDeterministic(obs_dim, enc_pop_dim, spike_ts, mean_range, std)
            elif encode == 'pop-ran':
                self.encoder = encoding.PopSpikeEncoderRandom(obs_dim, enc_pop_dim, spike_ts, mean_range, std)
            else: # 'pop-raw'
                self.encoder = encoding.PopEncoder(obs_dim, enc_pop_dim, spike_ts, mean_range, std)
            self.snn = SpikeMLP(obs_dim * enc_pop_dim, act_dim, dec_pop_dim, hidden_sizes)
            self.decoder = PopDecoder(act_dim, dec_pop_dim, spike_ts, decode)

        def forward(self, obs):
            in_pop_vals = self.encoder(obs)
            out_pop_spikes = self.snn(in_pop_vals)
            return self.act_limit * torch.tanh(self.decoder(out_pop_spikes))

群体编码用多个神经元表示一个状态分量。输入形状为 ``[N, obs_dim]``，编码后的形状为 ``[spike_ts, N, obs_dim * enc_pop_dim]``。``pop-det`` 生成确定性脉冲，``pop-ran`` 随机采样脉冲，``pop-raw`` 直接输出高斯响应。确定性编码器的实现如下，``pop_dim`` 须大于 1，``std`` 须为正数：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, neuron, surrogate

    class PopSpikeEncoderDeterministic(nn.Module):
        """ Learnable Population Coding Spike Encoder with Deterministic Spike Trains"""

        def __init__(self, obs_dim, pop_dim, spike_ts, mean_range, std):
            super().__init__()
            self.obs_dim = obs_dim
            self.pop_dim = pop_dim
            self.encoder_neuron_num = obs_dim * pop_dim
            self.spike_ts = spike_ts

            # Compute evenly distributed mean and variance
            tmp_mean = torch.zeros(1, obs_dim, pop_dim)
            delta_mean = (mean_range[1] - mean_range[0]) / (pop_dim - 1)
            for num in range(pop_dim):
                tmp_mean[0, :, num] = mean_range[0] + delta_mean * num
            tmp_std = torch.zeros(1, obs_dim, pop_dim) + std

            self.mean = nn.Parameter(tmp_mean)
            self.std = nn.Parameter(tmp_std)

            self.neurons = neuron.IFNode(v_threshold=0.999, v_reset=None, surrogate_function=surrogate.DeterministicPass(), detach_reset=True)

            functional.set_step_mode(self, step_mode='m')

        def forward(self, obs):
            obs = obs.view(-1, self.obs_dim, 1)

            # Receptive Field of encoder population has Gaussian Shape
            pop_act = torch.exp(-(1. / 2.) * (obs - self.mean).pow(2) / self.std.pow(2)).view(-1, self.encoder_neuron_num)
            pop_act = pop_act.unsqueeze(0).repeat(self.spike_ts, 1, 1)

            return self.neurons(pop_act)

编码器使用软重置的 IF 神经元，替代函数为 ``surrogate.DeterministicPass``。

骨干 SNN 采用基于电流的 LIF 神经元：

.. code-block:: python

    from collections import OrderedDict
    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer, neuron, surrogate

    class SpikeMLP(nn.Module):
        def __init__(self, in_pop_dim, act_dim, dec_pop_dim, hidden_sizes):
            super().__init__()
            self.in_pop_dim = in_pop_dim
            self.out_pop_dim = act_dim * dec_pop_dim
            self.act_dim = act_dim
            self.hidden_sizes = hidden_sizes
            self.hidden_num = len(hidden_sizes)

            # Define Layers
            hidden_layers = OrderedDict([
                ('Linear0', layer.Linear(in_pop_dim, hidden_sizes[0])),
                ('CUBALIFNode0', neuron.CUBALIFNode(surrogate_function=surrogate.Rect()))
            ])
            if self.hidden_num > 1:
                for hidden_layer in range(1, self.hidden_num):
                    hidden_layers['Linear' + str(hidden_layer)] = layer.Linear(hidden_sizes[hidden_layer-1], hidden_sizes[hidden_layer])
                    hidden_layers['CUBALIFNode' + str(hidden_layer)] = neuron.CUBALIFNode(surrogate_function=surrogate.Rect())

            hidden_layers['Linear' + str(self.hidden_num)] = layer.Linear(hidden_sizes[-1], self.out_pop_dim)
            hidden_layers['ILCCUBALIFNode' + str(self.hidden_num)] = neuron.ILCCUBALIFNode(act_dim, dec_pop_dim, surrogate_function=surrogate.Rect())

            self.hidden_layers = nn.Sequential(hidden_layers)

            functional.set_step_mode(self, step_mode='m')

        def forward(self, in_pop_spikes):
            return self.hidden_layers(in_pop_spikes)

群体解码器采用可学习层与非脉冲神经元层，其具体代码如下：

.. code-block:: python

    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer, neuron

    class PopDecoder(nn.Module):
        """ Learnable Population Coding Decoder """
        def __init__(self, act_dim, pop_dim, spike_ts, decode='last-mem'):
            super().__init__()
            self.act_dim = act_dim
            self.pop_dim = pop_dim
            self.spike_ts = spike_ts
            self.decode = decode

            if decode == 'fr-mlp':
                self.decoder = nn.Conv1d(act_dim, act_dim, pop_dim, groups=act_dim)
            else:
                self.decoder = nn.Sequential(
                    layer.Conv1d(act_dim, act_dim, pop_dim, groups=act_dim),
                    neuron.NonSpikingIFNode(decode=decode)
                )

                functional.set_step_mode(self, step_mode='m')

        def forward(self, out_pop_spikes):
            if self.decode == 'fr-mlp':
                out_pop_fr = out_pop_spikes.mean(dim=0).view(-1, self.act_dim, self.pop_dim)
                return self.decoder(out_pop_fr).view(-1, self.act_dim)

            out_pop_spikes = out_pop_spikes.view(self.spike_ts, -1, self.act_dim, self.pop_dim)
            return self.decoder(out_pop_spikes).view(-1, self.act_dim)

``decode`` 指定如何将膜电压序列解码为连续值：

- ``last-mem`` 取最后一步的膜电压。
- ``max-mem`` 取最大膜电压。
- ``max-abs-mem`` 取绝对值最大的膜电压，保留原符号。
- ``mean-mem`` 取平均膜电压。

解码结果的形状为 ``[N, act_dim]``。行动器通过 ``tanh`` 和 ``act_limit`` 将动作限制在环境允许的范围内。

训练 ILC-SAN
----------------

先设置学习率和仿真步数 ``T``。训练脚本使用 Adam 优化器。

ILC-SAN 沿用 TD3 的损失函数。每次决策时，网络仿真 ``T`` 步并解码输出。仿真结束后调用 ``functional.reset_net(net)`` 重置网络，避免上一次决策的状态影响下一次决策。

ILC-SAN 的完整代码位于 ``spikingjelly/activation_based/examples/ilc_san``。在仓库根目录安装强化学习依赖，再进入示例目录训练并评估一个模型。

.. code-block:: shell

    uv pip install -e ".[rl]"
    cd spikingjelly/activation_based/examples/ilc_san
    python hybrid_td3_cuda_norm.py --env HalfCheetah-v5 --num_model 1 --epochs 100
    python test_hybrid_td3_cpu.py --env HalfCheetah-v5 --num_model 1

训练需要 CUDA，可用 ``--device_id`` 选择显卡。评估优先使用 CUDA，也可在没有 CUDA 的机器上使用 CPU。
评估时，环境 ID、编解码器、``--root_dir`` 和 ``--start_model_idx`` 需与训练时一致。
不同版本的 MuJoCo 环境可能改变观测、动力学和奖励，复现旧实验时请使用原环境。

增大仿真步数 ``T`` 会增加反向传播时保存的中间状态和显存占用。过长的序列还可能导致随时间反向传播（BPTT）时梯度衰减或爆炸，因此应根据验证结果选择 ``T``。

训练结果
--------

详细的训练结果与分析可以参见 `相关论文 <https://ieeexplore.ieee.org/document/10423179>`_。
