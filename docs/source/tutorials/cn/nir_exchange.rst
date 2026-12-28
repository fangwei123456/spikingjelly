与 NIR 相互转换
#########################

本教程作者： `黄一凡 (AllenYolk) <https://github.com/AllenYolk>`_

English version: :doc:`../en/nir_exchange`

`Neuromorphic intermediate representation (NIR) <https://neuroir.org/docs/index.html>`_ 是一组计算原语，以图（节点+边）的形式描述了 SNN 的模块和连接，在不同的神经形态框架和技术栈之间通用。目前，NIR `被多个模拟器和硬件平台支持 <https://neuroir.org/docs/support/>`_ 。SpikingJelly 的 ``nir_exchange`` 包支持在可转换的 SpikingJelly 模型与 NIR 图之间双向转换。

.. figure:: ../../_static/tutorials/nir_exchange/nir-schema.png
    :width: 100%

    图片来源： `What is the Neuromorphic Intermediate Representation (NIR)? <https://neuroir.org/docs/what/>`_

SpikingJelly 的 ``nir_exchange`` 包提供了两个转换接口：

* :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` ：将 SpikingJelly 模型导出为 NIR 图；
* :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` ：将 NIR 图导入为 SpikingJelly 模型。

.. note::

    使用以下命令安装 NIR exchange 可选依赖：

    .. code:: shell

        uv pip install "spikingjelly[nir]"

从 SpikingJelly 到 NIR
==========================

:func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` 支持转换以下模块：

* ``torch.nn.Linear``、:class:`layer.Linear <spikingjelly.activation_based.layer.Linear>`
* ``torch.nn.Conv1d``、:class:`layer.Conv1d <spikingjelly.activation_based.layer.Conv1d>`
* ``torch.nn.Conv2d``、:class:`layer.Conv2d <spikingjelly.activation_based.layer.Conv2d>`
* ``torch.nn.AvgPool2d``、:class:`layer.AvgPool2d <spikingjelly.activation_based.layer.AvgPool2d>`
* ``torch.nn.AdaptiveAvgPool2d``、:class:`layer.AdaptiveAvgPool2d <spikingjelly.activation_based.layer.AdaptiveAvgPool2d>`
* ``ann2snn.modules.VoltageScaler``, ``ann2snn.modules.ChannelVoltageScaler``
* :class:`layer.Delay <spikingjelly.activation_based.layer.Delay>`
* ``torch.nn.Flatten``、:class:`layer.Flatten <spikingjelly.activation_based.layer.Flatten>`
* :class:`IFNode <spikingjelly.activation_based.neuron.IFNode>`
* :class:`LIFNode <spikingjelly.activation_based.neuron.LIFNode>` 和 :class:`ParametricLIFNode <spikingjelly.activation_based.neuron.ParametricLIFNode>`
* :class:`CUBALIFNode <spikingjelly.activation_based.neuron.CUBALIFNode>`
* ``layer.ElementWiseRecurrentContainer`` 和 ``layer.LinearRecurrentContainer``
  （实验性单步推理）

先搭建一个接收 ``[B, 3, 32, 32]`` 图像的 SNN，其中 ``B`` 是批大小：

.. code:: python

    import torch.nn as nn
    from spikingjelly.activation_based import layer, neuron

    net = nn.Sequential(
        layer.Conv2d(3, 16, 3, 1, 1, step_mode="s"),
        neuron.IFNode(),
        nn.AvgPool2d((2, 2)),
        layer.Flatten(step_mode="s"),
        nn.Linear(4096, 10),
        neuron.ParametricLIFNode(10., decay_input=False, v_reset=0.0),
    )

你可以混用原生 PyTorch 层与 SpikingJelly 层。这里用 ``nn.AvgPool2d`` 和 ``nn.Linear`` 搭配 ``layer.Conv2d``、``layer.Flatten``，并使用 IF 和参数化 LIF 神经元。

调用 :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` ，即可将上述模型转换成 NIR 图并保存为 HDF5 文件：

.. code:: python

    import torch
    from spikingjelly.activation_based import nir_exchange

    graph = nir_exchange.export_to_nir(
        net,
        example_input=torch.rand(8, 3, 32, 32),
        save_path="./example.nir",
        dt=1e-4
    )
    print(graph)

:func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` 参数的含义为：

* ``net`` ：SpikingJelly 模型；
* ``example_input`` ：模型输入的样例，用于确定子模块输入和输出的形状；
* ``save_path`` ：HDF5 文件路径，用于保存 NIR 图（若为 ``None`` ，则不保存）；
* ``dt`` 为有限正时间步长，单位为秒，默认 ``1e-4``。导入时使用相同的值。
* ``fuse_bn=True`` 在评估模式下将紧跟在匹配的 Conv1d 或 Conv2d 后的 BatchNorm 融入卷积。默认值为 ``False``。

不支持层的诊断会标明实际调用的未映射 FX 叶模块及内置 SpikingJelly 原子步进层的名称和类型，包括批量归一化和最大池化。已知内置层无法追踪时立即报错；其他层诊断在追踪成功后报告。模型、自定义模块及组合容器的追踪异常原样传播。未调用的模块，以及作为子层且处于评估模式的 ``layer.Dropout``，不会阻止导出。此诊断不检查任意 FX 运算的支持情况。

导出会解析符号链接，在可写的目标目录中暂存 HDF5 文件，序列化成功后原子替换目标。
在 POSIX 上，只要目录权限允许，即使目标文件只读也能被替换。其他硬链接和已打开的
文件句柄仍指向原文件。请重新打开目标路径读取新图。

示例在当前目录生成 ``example.nir``。终端打印出的结果大致为：

.. code:: text

    NIRGraph(
        nodes={
            'input_1': Input(input_type={'input': array([ 3, 32, 32])}, metadata={}),

            '_0': Conv2d(input_shape=(32, 32), weight=array(...), stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1, bias=array(...), metadata={}),

            '_1': IF(r=array(...), v_threshold=array(...), v_reset=array(...), input_type={'input': array([16, 32, 32])}, output_type={'output': array([16, 32, 32])}, metadata={}),

            '_2': AvgPool2d(kernel_size=array([2, 2]), stride=array([2, 2]), padding=array([0, 0]), metadata={}),

            '_3': Flatten(input_type={'input': array([16, 16, 16])}, start_dim=0, end_dim=-1, output_type={'output': array([4096])}, metadata={}),

            '_4': Affine(weight=array(...), bias=array(...), input_type={'input': array([4096])}, output_type={'output': array([10])}, metadata={}),

            '_5': LIF(tau=array(...), r=array(...), v_leak=array(...), v_threshold=array(...), v_reset=array(...), input_type={'input': array([10])}, output_type={'output': array([10])}, metadata={}),

            'output': Output(output_type={'output': array([10])}, metadata={})
        },

        edges=[
            ('input_1', '_0'), ('_0', '_1'), ('_1', '_2'), ('_2', '_3'),
            ('_3', '_4'), ('_4', '_5'), ('_5', 'output')
        ],

        input_type={'input_1': array([ 3, 32, 32])},
        output_type={'output': array([10])},
        metadata={}
    )

NIR 图由节点 ``nodes`` 和边 ``edges`` 组成。节点对应 SNN 模块，边表示模块之间的数据流；上方输出省略了参数数组的具体数值。

.. note::

    导出会将 ``ParametricLIFNode`` 转为 ``nir.LIF``，使用导出时的膜电位时间常量 ``tau``。重新导入后，时间常量不再是可学习参数。
    原参数精度下的 ``sigmoid(w)`` 必须严格介于 0 和 1 之间，才能得到有限且大于一个时间步的时间常量。

.. note::

    NIR 节点记录单个样本、单个时间步的输入输出形状。例如，``'_3': Flatten(...)`` 将 ``[16, 16, 16]`` 展平为 ``[4096]``，``'_5': LIF(...)`` 的输入和输出均为 ``[10]``。这些形状不含时间维度 ``T`` 和批量维度 ``B``。

    提供 ``example_input`` 时，应按模型要求保留批量维度和时间维度，并匹配模型的设备与数据类型。导出函数通过 PyTorch 的 `ShapeProp <https://github.com/pytorch/pytorch/blob/main/torch/fx/passes/shape_prop.py>`_ 运行样例输入，推导各层形状。


.. warning::

    追踪和形状推导会临时替换已注册的记忆，包括延迟队列。请先等同一实例上的推理和训练结束，
    导出期间暂停调用，或使用独立实例。导出结束时会恢复已注册的记忆和神经元的 ``v_seq`` 引用，
    并发更新可能丢失。请自行保护或恢复其他可变属性，例如 ``forward`` 中递增的 Python 计数器。

    NIR 无法区分 SpikingJelly 的软重置与硬重置，因此会拒绝 ``v_reset=None`` 的神经元。
    不支持分组卷积。若 NIR 推导的 Conv2d 输出形状与 PyTorch 实际输出不符，导出会在写文件前停止。
    对于非方形卷积核，请在两端使用包含 `上游形状修复 <https://github.com/neuromorphs/NIR/pull/201>`_ 的版本并重新导出。

    每个有状态层须使用独立实例。展平仅限特征维。每个图只允许一个输入和一个输出，输出节点只有一条入边。
    导出时拒绝参与计算的额外参数和作为独立输入的常量张量。
    加法需要两个不同的、未缩放的张量来源，并由后续层对传入的边求和。
    导出会跳过 ``nn.Identity`` 以及处于评估模式的 ``nn.Dropout``、``nn.Dropout1d``、
    ``nn.Dropout2d`` 和 ``nn.Dropout3d``。

缩放、池化与延迟
------------------

导出时，``VoltageScaler`` 的标量和 ``ChannelVoltageScaler`` 的通道系数
按示例输入的特征形状展开为 ``nir.Scale``。通道轴不能是批量轴。
导入时按特征逐元素相乘，允许负数及零。内存中的图、原模型和导入模型各自持有独立的权重。

使用 ``layer.AvgPool2d(2, divisor_override=1)`` 可以把各个窗口的求和操作导出为
``nir.SumPool2d``。普通平均池化对应 ``nir.AvgPool2d``。两者均要求 ``ceil_mode=False``。
有填充时，平均池化的除数必须计入填充位置。
``AdaptiveAvgPool2d`` 导出为固定窗口的平均池化。每个空间维的输出尺寸须为正且不超过输入尺寸，
输入尺寸除以输出尺寸的余数须为 0 或 1。例如，从 ``9 × 10`` 池化到 ``2 × 3`` 时，
窗口为 ``5 × 4``，步幅为 ``4 × 3``。改变空间尺寸后需重新导出。

SpikingJelly 的 ``dt`` 和神经元时间常量使用秒。按照
`NIR Delay 定义 <https://neuroir.org/docs/primitives/>`_ ，延迟字段使用毫秒。
当 ``dt=0.00025`` 时，两步对应 ``0.5`` 毫秒。导入时各位置的延迟必须相同、有限，且恰好对应非负整数步。
图中保存延迟时长。队列初始为空，缺失的输入用零填充。
连续执行时，每个延迟 D 步的节点最多保留 D 个单步输入张量的引用。运行外部模型前，
请按延迟步数、批量大小、特征形状和数据类型核对内存预算。张量视图还可能保留整个输入块的底层存储。
NIRTorch 在反馈边上已经读取上一步输出。为避免额外延迟，导入时会拒绝位于反馈环内的延迟节点。

在张量出队前，原地修改它或共享存储的视图会改变后续输出。下面的示例传入缓冲区的副本，
因此可以立即清零缓冲区，两个时间步后仍会收到原脉冲。

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, nir_exchange

    buffer = torch.ones(1, 2)
    node = nir_exchange.export_to_nir(layer.Delay(2), buffer, dt=0.00025)
    model = nir_exchange.import_from_nir(node, dt=0.00025)
    y0, state = model(buffer.clone())
    buffer.zero_()
    y1, state = model(buffer, state)
    y2, state = model(buffer, state)
    assert torch.equal(y0, buffer) and torch.equal(y1, buffer)
    assert torch.equal(y2, torch.ones_like(buffer))
    assert torch.equal(model(buffer, None)[0], buffer)

直接导出单个映射层时返回对应的 NIR 节点，保存的文件始终包含带输入和输出节点的图。
连续调用时应将上一次返回的状态传给下一次调用，分段执行多步序列时也一样。

循环反馈（实验性）
------------------

导出前将网络设为评估模式和单步模式。每个循环块从一条边接收当前输入，
内部使用硬复位的 ``IFNode`` 或 ``LIFNode``，可在 ``nn.Sequential`` 中先执行若干线性层。
使用内置的二值阈值发放函数，保留默认初态 ``y=None`` 和 ``v=v_reset``。
循环块可以置于更大的网络中。``Delay`` 须放在反馈环外。

如果直接反馈上一步脉冲，向 ``ElementWiseRecurrentContainer`` 传入 ``torch.add`` 或
``operator.add``。如需在神经元之间传递脉冲，可以传入一个无状态模块，
其 FX 计算图须为 ``current + Linear(previous)``。下例中第一个神经元在第 0 步发放，
第 1 步外部输入为零，第二个神经元仍会收到反馈并发放。

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import layer, neuron, nir_exchange

    class Feedback(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(2, 2, bias=False).requires_grad_(False)
            self.project.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))

        def forward(self, previous, current):
            return current + self.project(previous)

    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), Feedback()).eval()
    x = torch.tensor([[1., 0.]])
    nir_exchange.export_to_nir(net, x, "feedback.nir")
    model = nir_exchange.import_from_nir("feedback.nir").eval()
    with torch.no_grad():
        y0, state = model(x)
        y1, state = model(torch.zeros_like(x), state)
        assert y0.tolist() == [[1., 0.]]
        assert y1.tolist() == [[0., 1.]]
        assert not model(torch.zeros_like(x), None)[0].any()

图中反馈从零开始，不包含源网络运行中的电压、队列和脉冲。分段运行时继续传入上一段返回的状态。
调用会原地更新状态字典。在 ``torch.no_grad()`` 下推理时，可在续跑前用
``copy.deepcopy(state)`` 保留快照。开始新序列或切换批量时传入 ``None``。

原网络用当前权重投影上一步脉冲，导入的图会为下一步保存已投影的脉冲。
当权重保持不变且零输入映射为零时，二者等价。反馈层应使用输入输出等宽、
无偏置的 ``nn.Linear`` 或 ``layer.Linear``，权重须有限且 ``requires_grad=False``。
重放时也要保持权重不变。导出会拒绝任意回调和有状态的组合模块。

``LinearRecurrentContainer`` 的输入输出可以不等宽。两种线性反馈都接收
``[批量大小, 特征数]``。为保持浮点规约顺序，线性容器用两个 ``nir.Linear`` 节点补零，
将当前输入和上一步输出放在互不重叠的区间，再执行一次原有的 ``rc`` 并保留可选偏置。
输入宽度为 :math:`m`、输出宽度为 :math:`n` 时，两个额外矩阵共含 :math:`(m+n)^2` 个元素。
每个循环块的补零权重超过 1 MiB 时，导出会在分配前报错。使用 FP32 时要求
:math:`m+n \leq 512`。此上限只适用于拼接。

每步传入该容器的当前输入和 ``rc`` 的权重、偏置须有限。补零矩阵中的零乘以无穷大会
产生 NaN，可能改变发放的神经元。导出只检查参数和形状推导时观察到的当前输入。
即使外部输入有限，上游计算仍可能溢出。重放时不会逐步检查后续输入。

从 NIR 到 SpikingJelly
==========================

函数 :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` 可以将已有的 NIR 图转换成 SpikingJelly 模型。以上一节生成的 NIR 图为例：

.. code:: python

    import torch
    from spikingjelly.activation_based import nir_exchange

    gm = nir_exchange.import_from_nir(graph="./example.nir", dt=1e-4)
    x = torch.rand(9, 3, 32, 32) # [B, C, H, W]
    y, state = gm(x) # state=None 表示从初始状态开始
    print("y.shape =", y.shape)

    # 将返回的状态传回模型以继续运行。
    y, state = gm(x, state)

输出形状为 ``[9, 10]``，每张图像对应 10 个输出神经元。:func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` 参数的含义是：

* ``graph`` 接受 NIR 图、输入形状已知的单个受支持节点或 HDF5 NIR 图文件路径。
* ``dt`` ：NIR 图的模拟时间步长。与 :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` 的 ``dt`` 参数一致。

返回的 ``torch.fx.GraphModule`` 使用显式状态。以 ``state=None`` 调用时总是从神经元和图的初始状态开始。逐步循环必须将返回的状态传入下一次调用，否则每一步都会从初始状态重新运行。:func:`functional.reset_net <spikingjelly.activation_based.functional.reset_net>` 不会重置已经返回的显式状态；若要重新开始，应传入 ``state=None``。循环 NIR 图只能使用单步模式，每次调用推进一个时间步。

目前， :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` 仅支持以下 NIR 节点类型：

* ``nir.Linear``、``nir.Affine``
* ``nir.Conv1d``
* ``nir.Conv2d``
* ``nir.AvgPool2d``、``nir.SumPool2d``
* ``nir.Scale``
* ``nir.Delay``
* ``nir.Flatten``
* ``nir.IF``
* ``nir.LIF``
* ``nir.CubaLIF``

.. note::

    :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` 还提供了 ``dtype`` ， ``device`` 和 ``step_mode`` 参数，用于控制所返回的 SpikingJelly 模型的数据类型、设备、步进模式。默认值分别为 ``torch.float32``、``"cpu"`` 和 ``"s"``。以下代码以多步模式导入，输出形状为 ``[7, 9, 10]``：

    .. code:: python

        import torch
        from spikingjelly.activation_based import nir_exchange

        gm = nir_exchange.import_from_nir(
            "./example.nir", dt=1e-4, step_mode="m"
        )
        x = torch.rand(7, 9, 3, 32, 32) # [T, B, C, H, W]
        y, state = gm(x)
        print("y.shape =", y.shape)
