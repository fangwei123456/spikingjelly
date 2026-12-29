训练显存优化
=========================================

本教程作者： `黄一凡 (AllenYolk) <https://github.com/AllenYolk>`_

English version: :doc:`../en/memopt`

使用 ``spikingjelly.activation_based.memopt``，你可以减少 SNN 训练时保存的激活值。
你可以手工选择检查点边界，也可以用 ``optimize_memory`` 自动搜索。
该方法结合梯度检查点和脉冲压缩，详见 ICLR 2026 论文
`Towards Lossless Memory-efficient Training of Spiking Neural Networks via Gradient Checkpointing and Spike Compression <https://openreview.net/forum?id=nrBJ0Uvj7c>`_
（研究实现位于 `GitHub <https://github.com/AllenYolk/snn-gradient-checkpointing>`_）。

方法原理
+++++++++++++++++++++++

显存占用分析
---------------------

从图1可以看出，SNN的训练显存峰值远大于结构相似的ANN。中间特征（下图浅蓝色部分）占据了SNN峰值显存的绝大部分（图 1 中的模型和配置下超过 96%）；这些中间特征在前向传播期间被缓存下来，以供反向传播计算梯度时使用。因此，减少中间特征显存占用是降低SNN训练显存的关键。

.. figure:: ../../_static/tutorials/memopt/memory-bar.png
    :width: 100%

    图1. 在ImageNet训练期间，不同ANN和SNN在达到峰值显存时的显存构成 [#huang2026gc]_ 。

若将深度SNN视作若干个“权重-归一化-神经元”模块（下文简称“层”）的堆叠，那么中间特征又可以细分成两个部分：

1. 输入：通常是二值脉冲向量。但也有例外，如网络的输入通常是浮点值，以及SEW ResNet [#fang2021sew]_ 中可能含非二值整数值。
2. 内部状态：权重和归一化层的中间计算结果，以及神经元的内部状态等。

梯度检查点 + 脉冲压缩
------------------------

为了降低内部状态的显存占用，可以对每一层施加梯度检查点（gradient checkpointing，GC） [#chen2016gc]_ 。具体而言，在执行第 :math:`l` 层的前向传播时，只缓存其输入 :math:`\mathbf{S}^{l-1}` 以及其他必要的权重；所有内部状态在完成计算后立即丢弃，不再缓存。在执行第 :math:`l` 层的反向传播时，首先使用 :math:`\mathbf{S}^{l-1}` 和权重重新计算该层前向传播以获得内部状态（即重构该层计算图），然后再计算梯度。重算减少了需要保存的中间结果；峰值显存还包括输入、参数、梯度和正在重算的部分。我们称施加了上述变换的、只有输入被缓存的层为梯度检查点片段（GC segment）；将常规层转换为梯度检查点片段后，需要多进行一次额外前向传播，故训练耗时增加。

即使施加了逐层梯度检查点，每层的输入仍需缓存。前文提到，深度SNN中绝大多数层的输入都是二值脉冲张量。然而，在 spikingjelly 等框架内部，二值张量使用浮点（``float32``、``float16`` 等）表示；这保证了计算的兼容性，却带来了存储上的巨大冗余。为此，可以在缓存每层输入之前先进行无损脉冲压缩，将二值浮点张量 :math:`\mathbf{S}^{l-1}` 压缩到更紧凑的形式 :math:`\tilde{\mathbf{S}}^{l-1}` 以节省显存；重新计算前向传播时，解压 :math:`\tilde{\mathbf{S}}^{l-1}` 即可无损恢复出原始输入 :math:`\mathbf{S}^{l-1}` 。实验表明，基于比特表示的压缩器（用1比特表示一个0/1值）兼具速度和压缩率，因此自动预设对二值输入使用比特压缩。手工检查点默认不压缩，需要显式传入压缩器。

图2(b)展示了梯度检查点+脉冲压缩施加后的前向/反向传播计算流程。更多细节，参见原文算法1 [#huang2026gc]_ 。

.. figure:: ../../_static/tutorials/memopt/method.png
    :width: 100%

    图2. 方法流程图。带有虚线黑框的灰色方形表示检查点片段 [#huang2026gc]_ 。

检查点结构自适应调整
-------------------------

施加逐层梯度检查点和脉冲压缩后，一次训练迭代内的显存变化如图 3 的橙色折线所示。优化后，峰值显存虽然已明显低于传统 BPTT（蓝色折线），但全局峰值仍远高于其他层运行时的临时显存占用。为继续压低峰值，我们将关键检查点片段切得更小，代价是缓存更多输入；也可以选择性地将部分检查点片段还原为常规层，在不抬高峰值的前提下换取更快的训练速度。具体流程为：

1. 空间分割：找出峰值显存开销所在的检查点片段，将其沿空间分割成两个更小的检查点片段。重复此步骤，直到无法进一步降低峰值显存。见图2(c)。
2. 时间分割：找出峰值显存开销所在的检查点片段，将其沿时间轴分割成 :math:`k` 个更小的检查点片段。重复此步骤，直到无法进一步降低峰值显存。见图2(d)。
3. 贪心还原：测量每个检查点片段的前向传播用时，并降序排列。按序尝试将每个检查点片段还原为常规层。一步变换后，若峰值显存不增加，则保留；否则撤销这一步变换。

更多细节，参见原文算法2 [#huang2026gc]_ 。

.. figure:: ../../_static/tutorials/memopt/curve.png
    :width: 100%

    图3. Spiking VGG在CIFAR10-DVS上训练的一个迭代内显存消耗变化情况 [#huang2026gc]_ 。

.. note::

    搜索先尝试空间分割，再尝试时间分割，因为时间分割与时间维度并行方法不兼容；而且，这限制了沿着时间步的内核融合（原本可将 :math:`T` 步融合到一个内核，分割后则需运行 :math:`k` 个 :math:`T/k` 步的内核），降低了速度。

使用说明
++++++++++++++++++++++++

选择使用方式
------------

``memopt`` 有两种入口：

* 已经知道网络的哪一段适合重算时，直接使用 ``checkpoint`` 或
  ``checkpoint_module``。
* 希望自动寻找检查点结构时，使用 ``optimize_memory``。

建议先尝试手工检查点。它更直接，也不需要额外的搜索。论文中的自动调整策略已封装为
``optimize_memory``，作为可选的高层预设。

手工设置检查点
--------------

如果检查点范围不是一个完整模块，直接把函数或可调用对象传给
:func:`checkpoint <spikingjelly.activation_based.memopt.checkpoint>`：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = torch.nn.Linear(8, 4)
    x = torch.randn(2, 8, requires_grad=True)
    y = memopt.checkpoint(block, x)
    y.sum().backward()
    print(y.shape)  # torch.Size([2, 4])

对于包含神经元状态或 BatchNorm 统计量等可变缓冲区的模块，使用 :func:`checkpoint_module
<spikingjelly.activation_based.memopt.checkpoint_module>`：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = memopt.checkpoint_module(torch.nn.Linear(8, 4))
    x = torch.randn(2, 8, requires_grad=True)
    block(x).sum().backward()

``checkpoint_module`` 不改变参数对象、参数名或 ``state_dict`` 键，因此可以在
包装前后使用同一份权重。它还会显式传递神经元状态。BatchNorm 的 running
statistics 等缓冲区在每次前向调用中更新一次，反向重算不会重复更新。

压缩检查点输入
--------------

检查点仍需保存输入。如果输入是脉冲，可以同时压缩以位置参数传入的第一个
tensor：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = memopt.checkpoint_module(
        torch.nn.Linear(8, 4),
        compressor=memopt.BitSpikeCompressor(),
    )
    spikes = torch.randint(0, 2, (2, 8)).float().requires_grad_()
    block(spikes).sum().backward()

内置压缩器的用途如下：

* ``BitSpikeCompressor`` 将 8 个二值脉冲打包到 1 字节。
* ``BooleanSpikeCompressor`` 将二值脉冲保存为 ``bool``。
* ``Uint8SpikeCompressor`` 保存能由 ``uint8`` 表示的整数脉冲。
* ``SparseSpikeCompressor`` 只保存非零位置，适合非常稀疏的二值脉冲。

Bit、Boolean 和 Sparse 压缩要求输入严格为 0 或 1。手工选择压缩器时，memopt
不会检查输入值。普通浮点激活若误用这些压缩器，解压后的数值会改变。

自定义压缩器必须继承 ``SpikeCompressor``，并实现 ``compress`` 和
``decompress``。例如，输入保证为 int16 范围内的整数脉冲时：

.. code-block:: python

    from spikingjelly.activation_based import memopt

    class Int16SpikeCompressor(memopt.SpikeCompressor):
        def compress(self, tensor):
            return tensor.short(), tensor.dtype

        def decompress(self, payload):
            tensor, dtype = payload
            return tensor.to(dtype)

shape、dtype 和 device 等本次调用所需的信息应放在 payload 中，不要保存在压缩器
实例上。这样同一个压缩器就能用于并发调用。

沿时间维分块
------------

``checkpoint_module`` 可以把序列分成多个时间块，依次重算：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional, memopt, neuron

    node = memopt.checkpoint_module(
        neuron.IFNode(step_mode="m"),
        chunks=2,
        chunked_args=(0,),
        time_dim=0,
    )
    x = torch.rand(4, 2, 8, requires_grad=True)
    y = node(x)
    y.sum().backward()
    print(y.shape)  # torch.Size([4, 2, 8])
    functional.reset_net(node)

时间分块会改变模块的执行顺序。只有按时间顺序分块计算仍
保持原有语义时才能使用。普通多步神经元会在块之间传递状态，适合这种方式；训练态
BatchNorm、跨时间注意力以及依赖完整序列统计量的运算通常不适合。

所有被切分的输入必须具有相同且非零的时间长度，``chunks`` 不能大于该长度。
tensor 输出沿 ``time_dim`` 拼接；非 tensor 输出必须在各块中保持相同。

使用自动预设
------------

:func:`optimize_memory <spikingjelly.activation_based.memopt.optimize_memory>`
会原地修改模型，并返回同一个对象。你可以在 CUDA 设备上用两个残差块尝试自动搜索：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, memopt, neuron

    class ResidualBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = layer.Linear(128, 128, step_mode="m")
            self.neuron = neuron.IFNode(step_mode="m")

        def forward(self, x):
            return x + self.neuron(self.conv(x))

    def split_residual(module):
        if isinstance(module, ResidualBlock):
            return module.conv, module.neuron
        return ()

    # Probe with representative non-binary inputs; all-zero inputs would enable spike compression.
    sample = torch.rand(4, 8, 128, device="cuda")
    model = torch.nn.Sequential(ResidualBlock(), ResidualBlock()).cuda()
    memopt.optimize_memory(
        model,
        targets=ResidualBlock,
        example_forward=lambda current: current(sample),
        level=3,
        checkpoint_budget="balanced",
        split_fn=split_residual,
        can_chunk=lambda module: isinstance(module, neuron.BaseNode),
    )

``example_forward`` 应使用与真实训练相同的 shape、dtype、device 和训练模式，并
返回至少一个可求导的浮点 tensor。自动搜索只依据这次运行做决定，因此样本必须能
代表实际训练负载。

``level`` 控制搜索深度，各级包含前一级的结果：

``0``
    不做任何修改，也不需要 ``example_forward``。
``1``
    观察各个 target 的第一个 tensor 输入，优先为输入较大的模块设置检查点。
``2``
    尝试用 ``split_fn`` 把一个大检查点拆成多个小检查点。只有峰值显存下降时才保留。
``3``
    对 ``can_chunk`` 认可的检查点尝试时间分块。
``4``
    测量各检查点的前向开销，在不增加当前峰值显存的前提下移除代价较高的检查点。

``checkpoint_budget`` 决定 level 1 覆盖多少候选模块：``"speed"``、
``"balanced"`` 和 ``"memory"`` 分别选择 50%、75% 和 100%。候选模块按输入
大小排序，选中数量向上取整；大小相同时保持模型中的原顺序。

默认开启位压缩（``compress=True``）。所有 rank 都必须在探测时观察到严格二值的输入。
如果提供了 ``can_compress``，任一 rank 返回 ``False`` 都会禁止压缩该模块的输入。

例如，CIFAR10-DVS 示例用全零样本探测，但缩放后的帧可能包含小数和大于 1 的值。
示例将首个 VGG 块记为 ``first_block``，传入 ``can_compress=lambda m: m is not first_block``
以保留原始帧。后续块仍可压缩收到的脉冲。使用 ``--model.compress_x false`` 可关闭
压缩并保留梯度检查点。

``split_fn`` 应返回至少两个互不重叠的已注册后代模块。搜索接受切分后会再次访问
这些模块，因此对无法继续切分的模块应返回 ``()``。只有返回的第一个模块可以继承
父模块的压缩设置，且它自身也必须满足压缩条件。时间切分保留原压缩设置。
``can_chunk`` 只应对可以安全地沿时间维切分的模块返回 ``True``。

``level=2..4`` 会反复运行前向和反向，因此只适合在训练开始前搜索一次，并要求模型和
样本位于 CUDA。每次尝试后，框架会恢复随机数状态、buffer、神经元状态和已有
梯度。显存不足会撤销本次尝试。分割必须降低峰值显存；移除检查点可以保持峰值不变。

分布式训练
----------

应在 DDP 或 FSDP 包装模型之前调用 ``optimize_memory``。使用 PP 时，
``process_group`` 必须包含当前 pipeline stage 的全部 DP 和 TP rank。各 rank 必须
按相同顺序调用该函数。memopt 会汇总组内观测，让所有 rank 生成相同的模型结构。

内置的分布式视觉训练会自动创建这个进程组，并提供
``memopt_level``、``memopt_checkpoint_budget`` 和
``memopt_compress_inputs``。输入压缩只在模型 recipe 能保证候选输入严格二值时启用。
MCore 训练提供 level 和 budget 配置，但只在预先确定的 Transformer 边界设置检查点，
不会强行进行空间或时间切分。

评测、预测、生成和模型导出不会保留训练期的检查点包装。由于
``checkpoint_module`` 保持 ``state_dict`` 兼容，推理时不需要转换权重。

神经元执行与 ``torch.compile``
--------------------------------

memopt 不改变神经元执行路径。神经元实现会根据设备自动选择；正式训练前，应使用
实际模型、dtype 和分布式拓扑完成一次前向与反向测试。

``memopt.checkpoint`` 使用 PyTorch non-reentrant checkpoint。无压缩、
Boolean 压缩和 bit 压缩路径支持 ``torch.compile(..., fullgraph=True)``。Sparse
压缩后的大小随输入变化，编译时可能需要动态 shape。

二值投影与融合投影
----------------------------

普通 Linear/Conv 训练可以用 memopt 节省显存。对于二值输入或融合神经元投影，
可以选择以下函数接口：

* ``if_linear``／``lif_linear`` 在 CUDA FP32 上融合神经元和 Linear，返回投影输出
  与最终电位，支持输入、初态、权重和偏置的一阶梯度。反向重新计算脉冲。
* ``packed_spike_linear`` 使用逐行打包的二值输入，CUDA 权重支持 FP32/FP16/BF16；
  仅权重和偏置可微。
* ``sparse_linear(strategy="sparse")`` 使用未打包的二维二值 CUDA 输入，支持
  FP32/FP16/BF16 及输入、权重和偏置梯度。``strategy`` 选择投影算法。

扩展可用时运行原生 CUDA，否则运行 Torch 参考公式。原生融合前向省去中间脉冲的
物化；参考路径可能仍分配它们。七种内置替代梯度支持融合投影的 fullgraph 训练，
自定义替代梯度只支持 eager。下面是 CUDA 示例：

.. code-block:: python

    import torch
    import torch.nn.functional as F
    from spikingjelly.activation_based import functional, surrogate

    device = torch.device("cuda:0")
    x = torch.rand(2, 2, 8, device=device, requires_grad=True)  # [T, M, K]
    v0 = torch.zeros(2, 8, device=device, requires_grad=True)
    weight_t = torch.nn.Parameter(torch.randn(8, 4, device=device))  # [K, N]
    for project in (functional.if_linear, functional.lif_linear):
        y, v_final = project(x, v0, weight_t, surrogate_function=surrogate.ATan())
        gradients = torch.autograd.grad(y.sum() + v_final.sum(), (x, v0, weight_t))
        assert y.shape == (2, 2, 4) and all(torch.isfinite(g).all() for g in gradients)
    # Keep v_final for a continuous segment; reset explicitly for independent batches.

    binary = torch.randint(0, 2, (2, 9), device=device).float().requires_grad_()
    weight = torch.nn.Parameter(torch.randn(4, 9, device=device))  # [N, K]
    packed = functional.bit_pack_spike_dense(binary.detach())
    assert packed.shape == (2, 2)  # Each row pads independently to ceil(9/8) bytes.
    packed_y = functional.packed_spike_linear(packed, weight)
    sparse_y = functional.sparse_linear(binary, weight, strategy="sparse")
    torch.testing.assert_close(packed_y, F.linear(binary.detach(), weight))
    torch.testing.assert_close(sparse_y, F.linear(binary, weight))
    torch.autograd.grad(packed_y.sum(), weight)  # No gradient to the packed input.
    torch.autograd.grad(sparse_y.sum(), (binary, weight))

融合接口的 ``weight_t`` 为 ``[K, N]``，packed/sparse 的 ``weight`` 为 ``[N, K]``。
需要缓存转置权重时，注意训练参数更新和 autograd，不能长期复用已失效的图。
全局 ``bit_spike_compress`` 是一维最低位优先格式，逐行 ``bit_pack_spike_dense``
会逐行补零；输入宽度不是 8 的倍数时尤其不能互换。memopt 的压缩器独立管理保存张量。
完整形状、布局与设备约束见 :doc:`/APIs/spikingjelly.activation_based.functional.spike`。

性能实测
--------

参考结果（2026-08-29，SpikingJelly 2.0.0rc1，RTX 4090）：

每个配置都从新进程启动并独立运行三次。表中给出中位数，括号内
为最小值到最大值。显存记录
``torch.cuda.max_memory_allocated`` 返回的峰值，不记录 reserved memory。单卡和
双卡测试来自不同的 Vast.ai on-demand 实例，软件环境分别写在对应小节中。

简单单卡场景
^^^^^^^^^^^^

单卡模型包含 3 个 ``Linear-IF-Linear-IF`` block，输入 shape 为
``[T=16, N=512, C=512]``，使用 FP32。测试机配备 RTX 4090 24 GiB，软件为
PyTorch 2.11.0 和 CUDA 12.8。每次运行先预热 10 step，再测量 50 step：

.. code-block:: bash

    CUDA_VISIBLE_DEVICES=0 python benchmark/benchmark_memopt.py \
        --model-kind block --T 16 --N 512 --C 512 \
        --warmup 10 --iters 50

.. list-table:: 单卡训练结果
    :header-rows: 1

    * - level
      - 峰值显存 (MiB)
      - 相对 level 0
      - 每 step 用时 (ms)
      - 一次性搜索耗时 (ms)
    * - 0
      - 462.3
      - --
      - 48.9 (47.9--50.3)
      - --
    * - 1
      - 249.3
      - -46.1%
      - 93.5 (66.5--95.1)
      - 66.4
    * - 2
      - 249.3
      - -46.1%
      - 66.5 (65.5--67.0)
      - 833.2
    * - 3
      - 249.3
      - -46.1%
      - 66.8 (65.4--67.5)
      - 684.9
    * - 4
      - 248.8
      - -46.2%
      - 60.1 (59.8--60.3)
      - 1687.5

这个测试里，更深的空间和时间搜索没有继续降低显存；level 4 在相同显存水平
下把每 step 用时从 level 1 的中位数 93.5 ms 降到 60.1 ms。搜索只在调用
``optimize_memory`` 时运行一次，不计入训练 step 用时。

双卡并行场景
^^^^^^^^^^^^

双卡测试使用 2 张 RTX 4090 24 GiB，卡间没有 NVLink；软件为 PyTorch
2.13.0+cu130、CUDA 13.0 和 NCCL 2.29.7。模型为 DDP2 SEW-ResNet34，使用 BF16、
``T=4`` 和 224 × 224 随机合成输入。校准从每卡 batch 64 开始，以 8 为步长增加；
batch 72 的 baseline 峰值为 9.71 GiB，batch 80 为 10.75 GiB，因此正式测试选择
每卡 batch 80、global batch 160。

每次运行 60 step，前 10 step 只预热，后 50 step 计时。baseline 使用
``memopt_level=0``；memopt 配置使用 level 1 和默认的 memory budget。默认的
``ADD`` 残差不能保证 block 输入严格二值，因此这个模型不会自动做 bit 压缩：

.. code-block:: bash

    torchrun --standalone --nproc-per-node=2 benchmark/vision_distributed.py \
        --model sew-resnet34 --dataset synthetic --data-parallel ddp \
        --precision bf16 --time-steps 4 --image-size 224 --classes 1000 \
        --batch-size 80 --samples 9600 --workers 0 \
        --max-steps 60 --timing-warmup-steps 10 --memopt-level 1

将最后一个参数改为 ``--memopt-level 0`` 即可复现 baseline。

.. list-table:: 双卡 DDP 训练结果
    :header-rows: 1

    * - 配置
      - 单卡峰值显存 (GiB)
      - 相对 baseline
      - 总吞吐 (images/s)
    * - baseline
      - 10.75 (10.75--10.75)
      - --
      - 595.3 (594.0--595.6)
    * - memopt level 1
      - 6.20 (6.20--6.20)
      - -42.3%
      - 482.8 (481.6--486.6)

三次运行中，baseline 和 memopt 的 loss 完全一致。Level 1 将每卡峰值 allocated
memory 降低 42.3%，总吞吐降低 18.9%。表中的显存和速度变化只适用于上述模型和
输入；正式训练前应使用实际模型、输入和拓扑重测。

选择接口
---------------

.. list-table::
    :header-rows: 1

    * - 任务
      - 接口
    * - 重算可调用对象，并按需压缩输入
      - ``checkpoint(..., compressor=...)``
    * - 重算模块，并按需沿时间维分块
      - ``checkpoint_module``
    * - 搜索检查点边界
      - ``optimize_memory``
    * - 为搜索定义空间分割方式
      - 调用 ``optimize_memory`` 时传入 ``split_fn``


.. [#huang2026gc] Huang, Y., Fang, W., Hao, Z., Ma, Z., & Tian Y. (2026). Towards Lossless Memory-efficient Training of Spiking Neural Networks via Gradient Checkpointing and Spike Compression. The Fourteenth International Conference on Learning Representations.
.. [#fang2021sew] Fang, W., Yu, Z., Chen, Y., Huang, T., Masquelier, T., & Tian, Y. (2021). Deep residual learning in spiking neural networks. Advances in neural information processing systems, 34, 21056-21069.
.. [#chen2016gc] Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. arXiv preprint arXiv:1604.06174.
