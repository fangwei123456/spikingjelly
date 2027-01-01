算子计数与能耗估计
=========================================

作者： `黄一凡 (AllenYolk) <https://github.com/AllenYolk>`_

English version: :doc:`../en/op_counter`

使用 ``spikingjelly.activation_based.op_counter`` 统计一次真实执行中的 FLOPs、访存、SynOps、MACs 和 ACs，并基于这些计数估算能耗。结果取决于输入形状、
脉冲稀疏度和 ``train``/``eval`` 模式，因此应使用能代表目标场景的配置。

概述
++++++++++++++++++++++++

运行时统计方式
--------------

内置计数器按 PyTorch 实际执行的 ATen 算子计数。``nn.Linear`` 内部调用
``F.linear``，这次投影只计一次。同一层调用两次，两次投影都计入。

* ``DispatchCounterMode`` 拦截 ATen 算子。
* ``FunctionCounterMode`` 对 ``torch.*`` 函数执行自定义规则。
* ``ModuleCounterMode`` 将计数器绑定到模型，并支持自定义模块规则。

多个计数器可以观察同一次执行。每个算子同时记在 ``Global`` 和各级模块作用域中，
取总量时直接读取 ``Global``。前向传播可能更新神经元状态和训练缓冲区。

每次测量独立序列前调用 ``functional.reset_net(model)``。对同一条连续数据流分段测量时，
保留段间状态。单独使用的计数器会累计结果，要重新计数请调用 ``counter.reset()``。
计数为零也可能是有效结果。检查 ``counter.get_counts()`` 中的层名和算子，
再通过 ``mode.get_unsupported(counter)`` 确认这个计数器跳过了哪些操作。

基础计数工作流
++++++++++++++++++++++++

使用 ``DispatchCounterMode``
------------------------------

把计数器传入 ``DispatchCounterMode``，在上下文里执行前向传播。
要统计反向传播，也在这里调用 ``backward()``。用 ``get_total()`` 读取全局总数，
用 ``get_total("Sequential.1")`` 读取指定层的总数。
``get_counts()[scope][op]`` 给出某个作用域内单个算子的计数。

自定义规则可返回整数或浮点数。要分别累加多个指标，请在子类中声明
``metric_names``，并让规则返回字典。详见 :ref:`示例 <op-counter-named-metrics>`。

``train()`` 和 ``eval()`` 都可以统计。若模型包含随机失活或批归一化，
应选择与目标场景一致的模式。

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, neuron, op_counter

    model = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        neuron.IFNode(),
        nn.Linear(16, 4, bias=False),
    )
    x = (torch.rand(2, 8) > 0.5).float()

    flop_counter = op_counter.FlopCounter()
    mem_counter = op_counter.MemoryAccessCounter()
    state = op_counter.NeuronStateCounter()

    functional.reset_net(model)
    with op_counter.DispatchCounterMode(
        [flop_counter, mem_counter, state], strict=False
    ) as mode:
        _ = model(x)

    print("FLOPs:", flop_counter.get_total())
    print("Memory access (bytes):", mem_counter.get_total())
    print("First layer FLOPs:", flop_counter.get_total("Sequential.0"))
    print("Skipped by FlopCounter:", mode.get_unsupported(flop_counter))
    print(state.get_total("Sequential.1")["state_reads"])
    print(state.get_projection_counts()["Global"]["potential_buffer_bytes"])

``NeuronStateCounter`` 跟踪神经元的状态张量，包括 ``SimpleIFNode`` 和
``SimpleLIFNode`` 的膜电位。多次前向传播的 ``state_reads`` 相加，
``potential_buffer_bytes`` 取该作用域内的缓冲区峰值。

以默认的硬复位为例，IF 每个元素每步计 7 FLOPs，LIF 计 10 FLOPs。
软复位时分别为 5 和 8。若 PyTorch 只派发一个注册的 IF 或 LIF 前向算子，
``FlopCounter`` 按参考方程计数，``MemoryAccessCounter`` 只看算子的输入和
输出张量。因此即使 FLOPs 相同，算子融合后可见的访存字节数也可能不同。

包级日志会以 ``DEBUG`` 级别输出逐算子记录。该日志在大型模型上开销较高，
只应在排查计数问题时启用：

.. code-block:: python

    from spikingjelly.logger import logger

    logger.enable("spikingjelly")

默认情况下，每个计数器会跳过自己没有规则的算子。
设为 ``strict=True`` 后，只要有一个计数器缺少规则，就会抛出 ``NotImplementedError``。

使用 ``ModuleCounterMode``
----------------------------

``NeuromorphicMemoryAccessCounter`` 统计绑定模型前向传播中的逻辑读写，
包括函数式投影。钩子提供活跃模块、时间步和状态大小。若无法确定矩阵乘法中
哪个操作数是权重，计数器会将该操作记为不支持。设置 ``strict=True`` 时会直接报错。

自定义规则以 ``("forward" | "backward", module_type)`` 为键。要统计梯度，
请在同一个 ``ModuleCounterMode`` 上下文中执行前向和反向传播。退出上下文时，
钩子会移除，计数会保留。模块作用域以根模块的类名开头，后接子模块的完整路径。

.. code-block:: python

    memory_counter = op_counter.NeuromorphicMemoryAccessCounter()
    from spikingjelly.activation_based import functional

    functional.reset_net(model)
    with op_counter.ModuleCounterMode(
        [memory_counter], model=model, strict=True
    ) as mode:
        _ = model(x)

    totals = memory_counter.get_total()
    print(totals["weight_read_bytes"], totals["bias_read_bytes"])
    print(sum(totals.values()))
    print(mode.get_unsupported(memory_counter))

四个内置指标的单位都是字节，相加得到逻辑访存总量。读取某层的汇总时，
请把 ``memory_counter.get_counts()[scope]`` 改为 ``memory_counter.get_total(scope)``。
该计数器的自定义模块规则须返回由已声明指标组成的字典。

三种模式都可在上下文结束后调用 ``mode.get_unsupported(counter)``，查看非严格
模式跳过的目标。

可用的计数器
----------------

* :class:`FlopCounter <spikingjelly.activation_based.op_counter.flop.FlopCounter>`：
  统计浮点运算次数。
* :class:`MemoryAccessCounter <spikingjelly.activation_based.op_counter.memory_access.MemoryAccessCounter>`：
  按张量大小估算理想读写字节数。
* :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`：
  统计矩阵乘法和卷积等投影中的突触累加次数。
* :class:`MACCounter <spikingjelly.activation_based.op_counter.mac.MACCounter>`：
  统计乘累加次数（MAC）。
* :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`：
  统计累加次数（AC），包括 SynOps 和残差相加等操作。

计数器按张量的值判断输入和权重是否为二元张量。只要所有元素都是 0 或 1，
即使是浮点张量也算。对于线性层，输入和权重都不是二元张量时，乘累加计入 MAC。
其中一个是二元张量时，值为 1 的位置会触发突触累加。两者都是二元张量时，
只有输入和权重同时为 1 的位置才计入 SynOps。矩阵乘法直接统计这些配对，
因此输出的舍入或溢出不影响计数。

例如，一个输出神经元的权重为 ``[0., 1.]``。输入 ``[0.5, 0.2]`` 时记 1 次 SynOp，
输入 ``[1., 0.]`` 时记 0 次。后一种情况仍然需要读取第一个权重。

二元残差加减按广播后两个操作数中 1 的总数计 AC。给形状为 ``[8, 3]`` 的
全零张量加上 ``[1., 0., 1.]``，每行触发 2 次累加，共 16 次 AC。
用 ``add_`` 原地相加，结果相同。这些 AC 不计入 SynOps。

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Linear(8, 4, bias=False)
    spike_x = (torch.rand(2, 8) > 0.5).float()

    synop_counter = op_counter.SynOpCounter()
    with op_counter.DispatchCounterMode([synop_counter], strict=False):
        _ = model(spike_x)

    print("SynOps:", synop_counter.get_total())

Roofline 分析示例
-------------------

下面的示例统计一个训练步的 FLOPs、访存和算术强度。推理分析可去掉
``backward()``。

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Sequential(
        nn.Conv2d(2, 4, kernel_size=3, padding=1, bias=False),
        nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False),
    )
    x = torch.rand(1, 2, 16, 16)

    flop_counter = op_counter.FlopCounter()
    mem_counter = op_counter.MemoryAccessCounter()

    with op_counter.DispatchCounterMode([flop_counter, mem_counter], strict=False):
        y = model(x)
        y.sum().backward()

    flops = flop_counter.get_total()
    mem_bytes = mem_counter.get_total()
    intensity = flops / mem_bytes if mem_bytes > 0 else float("inf")

    print("total FLOPs:", flops)
    print("total memory access (bytes):", mem_bytes)
    print("arithmetic intensity (FLOPs/byte):", intensity)

绘制 roofline 图还需要硬件峰值算力和带宽。每个 MAC 计 2 FLOPs。
理想访存按每个算子读取一次输入、写入一次输出计算，实际 DRAM 流量还受缓存和分块影响。

要看各层的反向开销，请像上例一样把前向和反向放在同一个上下文中。
分支各自承担本层的梯度计算，合并共享梯度的开销记在共同的上级作用域中。

比较注意力模型时，请检查 PyTorch 实际派发的算子。若一次调用只派发一个
缩放点积注意力算子，FLOPs 只计两次矩阵乘法，访存计入 Q、K、V、可选掩码和输出。
若 PyTorch 将它拆开执行，计数还会包括单独执行的缩放、Softmax 及中间张量读写。

能耗估计示例
++++++++++++++++++++++++

Simple Energy 示例
-------------------

面向推理的估计器应在 ``model.eval()`` 后运行。下面先使用 Simple Energy：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import op_counter

    model = nn.Linear(8, 4, bias=False).eval()
    x = torch.rand(2, 8)

    report = op_counter.estimate_simple_energy(model, x)

    print("total energy (pJ):", report.energy_total_pj)
    print("compute energy (pJ):", report.energy_compute_pj)
    print("MAC energy (pJ):", report.energy_mac_pj)
    print("AC energy (pJ):", report.energy_ac_pj)
    print("memory energy (pJ):", report.energy_memory_pj)
    print("counts:", report.counts)

要查看上面线性层中各 ATen 算子的 MAC 次数和权重读取字节数，可以用
``profiler.counter`` 读取原始计数。

.. code-block:: python

    profiler = op_counter.SimpleEnergyProfiler()
    profiler.bind_model(model)
    with profiler:
        model(x)

    print(profiler.counter.get_total()["mac"])
    for op, counts in profiler.counter.get_counts()["Linear"].items():
        print(op, counts["mac"], counts["weight_read_bytes"])

``profiler.get_counts()`` 会检查报告完整性，并将四项访存量合计为
``memory_access_bytes``。如需自定义单项规则，请使用独立计数器。

可显式切换成本口径：

.. code-block:: python

    cfg = op_counter.SimpleEnergyConfig(
        cost_config=op_counter.SimpleEnergyCostConfig.fp16()
    )
    report_fp16 = op_counter.estimate_simple_energy(model, x, config=cfg)
    print("FP16-regime energy (pJ):", report_fp16.energy_total_pj)

Lemaire 估计器还会计入寻址和神经元状态：

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import neuron, op_counter

    model_snn = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        neuron.IFNode(),
        nn.Linear(16, 4, bias=False),
    ).eval()
    spike_x = (torch.rand(2, 8) > 0.5).float()

    lemaire_report = op_counter.estimate_lemaire_energy(model_snn, spike_x)
    print("Lemaire total (pJ):", lemaire_report.total_pj)
    print("Lemaire breakdown:", lemaire_report.breakdown_pj)

高层能耗模型
++++++++++++++++++++++++

模型概览
--------

.. list-table::
   :header-rows: 1
   :widths: 26 27 47

   * - 模型
     - 入口
     - 计价范围
   * - Simple Energy
     - ``estimate_simple_energy``
     - 前向传播中的网络 MAC、AC、参数读取和神经元状态读写
   * - Lemaire
     - ``estimate_lemaire_energy``
     - 按层估算推理时的算术、寻址、FIFO 和 SRAM 访问
   * - NeuroMC
     - ``estimate_neuromc_runtime_energy``
     - 将前向、反向和优化器操作映射到指定硬件配置
   * - SpikeSim dense
     - ``estimate_spikesim_energy``
     - 按作者的处理单元周期公式估算 Conv2d 推理
   * - SpikeSim event
     - 同上，传入 ``config=SpikeSimEnergyConfig(activity_mode="event")``
     - 按 SpikingJelly 的分块活动量估算 Conv2d 推理

估算网络运算和逻辑访存时选 Simple。需要考虑本地 SRAM 容量和寻址时选 Lemaire。
训练阶段用 NeuroMC，交叉阵列上的卷积阶段用 SpikeSim。比较两个网络时固定时间步、
批大小、精度和执行模式。同一批内混入非二元值，可能改变整个投影的分类。

报告中的 ``model_info`` 记录模型 ID、出处、工艺、精度和适用范围。
``fidelity`` 说明公式与来源的关系，详见下文的模型来源。比较能耗时，请使用
同一模型、执行阶段和成本配置，并注明输入类型和稀疏度。成本配置见
``config``，NeuroMC 使用 ``memory_config``。

简单运行时能耗模型
--------------------

``estimate_simple_energy`` 执行一次前向传播，按
``MAC * E_MAC + AC * E_AC + bytes * E_memory`` 估算能耗。

* 二元输入只读取脉冲触发的连接权重，其他输入按全部连接计算。
  每个持久神经元状态张量每步读取和写回各一次。
* 输入电流和输出脉冲按片上信号流处理。估计不包含 FIFO、寻址、路由、缓存复用和硬件映射。
* ``SynOps`` 是 AC 的子集，不重复计入能耗。
* 默认 FP32 单价为 4.6 pJ/MAC 和 0.9 pJ/AC。STEP 表 9 给出 16 MB 缓存的
  访问单价 3.12 pJ/bit，换算为 24.96 pJ/byte。FP16 和 INT8 预设只更换算术
  单价，字节数取决于运行时的张量类型。

Simple 的覆盖范围与严格模式
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

使用相同操作数时，模块调用和直接调用 ``F.linear`` 或 ``F.conv2d`` 的逻辑读取量相同。
以 FP32 的 ``nn.Linear(2, 3)`` 为例，保留偏置，将权重全部设为 0.5。
输入 ``[[1., 0.]]`` 触发 3 次突触累加，读取 12 字节权重和 12 字节偏置。

接上 IF 或 LIF 后，三个膜电位每步多读 12 字节、写 12 字节。
神经元的充电、泄漏、发放和复位属于状态更新，不计入网络 MAC、AC 或 SynOps。
合计为 3 次 AC、0 次 MAC 和 48 字节访存，按默认单价为
``3 × 0.9 + 48 × 24.96 = 1200.78 pJ``。

如果 PyTorch 把偏置加法拆成独立操作，Simple 会额外计入每个输出元素的一次 AC。
无论加法是否融合，每个输出元素都只读一次偏置。

神经元的前向钩子也在神经元作用域内。在钩子里执行 ``out + 0.25`` 不计入网络 AC。
要统计残差相加，请在神经元返回后执行。神经元或钩子里调用的线性层和卷积仍计入投影。
单独的矩阵乘法可能用于更新状态，计数器不会据此认定它是线性层。

单独的乘除、比较、ReLU、类型转换和 ``PoissonEncoder`` 的采样没有单价。
这些操作可以返回零能耗且没有告警。
如果乘数是模型参数或与它共享存储的视图，例如 ``self.scale.view(1, -1)``，
漏计参数读取仍会触发告警。遇到可能包含累加的未知算子时，Simple 也会告警。
默认报告保留已知成本，``report.warnings`` 按作用域、算子和次数列出缺项。

未融合的 BatchNorm 可能缺少参数和运行统计量的读取成本。如果部署时会把
BatchNorm 折入卷积，可从 ``spikingjelly.activation_based.functional.conv_bn_fusion``
导入 ``fuse_conv_bn_eval_modules``，对支持 FX 追踪的模型调用
``fuse_conv_bn_eval_modules(model.eval())``，再统计返回的网络。

设置 ``strict=True`` 后，读取不完整的报告会抛出 ``RuntimeError``。空上下文和
中断的执行也会报错。只在模型外分配张量或只执行反向传播，视为空上下文。
恒等映射和已支持的布局变换可以返回零能耗。报告出错时，
前向传播对模型状态的更新仍然生效。

手动使用 ``SimpleEnergyProfiler`` 时，上下文中的损失计算等前向操作会计入，
反向传播及其触发的检查点重算不计入。直接调用函数式神经元转换会绕过状态钩子。
使用 ``inference_mode()``、编译、算子融合、自动混合精度或权重变换时，
覆盖范围取决于 PyTorch 实际暴露的操作。

Lemaire 解析式推理能耗
------------------------

``estimate_lemaire_energy`` 用 Lemaire 解析式估算一次前向推理的算术、
寻址和访存能耗，无需逐周期仿真。

* 模块和函数式投影都按每层实际使用的权重和偏置计算本地参数 SRAM 容量。
  单独执行的偏置加法归入同一层。参数、FIFO 和膜电位访问逐层计价后再汇总。
* 运算和访存固定使用论文的 32 位精度，不随张量类型改变。每个 SNN FIFO
  默认容纳 1000 条消息，可通过 ``snn_fifo_capacity_elements`` 修改。
* SpikingJelly 假设每步复用同一块缓冲区。例如每步 2 个样本，
  每个样本 128 个膜电位，容量为 ``2 × 128 × 4 = 1024`` 字节。
  执行 8 步仍需 1024 字节，读写量则累计 8 步。
* 用 ``step_mode="m"`` 声明 ``[T, B, ...]`` 输入。普通张量的首维不会自动当成时间。
  如果自定义变形会混淆时间、批量和位置维，可用 ``MultiStepContainer`` 逐步调用，
  或用 ``SeqToANNContainer`` 合并时间和批量维来执行无状态层。
* 论文公式（1）按每个输出脉冲计一次复位 AC，按每个 LIF 神经元每步计一次泄漏 MAC。
  SpikingJelly 在 Lemaire 模型的卷积层和全连接层上都采用这条规则。
* 二元输入使用 SNN 事件公式。非二元输入即使稀疏，也按 FNN 稠密公式计算。
  分组卷积和深度卷积按每组输出通道数计算脉冲扇出。
* 默认 ``strict=True``，遇到无法确定权重的矩阵乘法、转置卷积或超出论文
  IF/LIF 范围的 ``BaseNode`` 类型时直接报错。设为 ``False`` 时告警并跳过未支持的成本。

NeuroMC 运行时能耗
--------------------

``estimate_neuromc_runtime_energy`` 记录实际执行的算子，分别估算前向（FE）、
输入梯度（BE）和权重梯度（WE）的成本。未执行的分支不计入。

Conv1d、Conv2d、Linear 和 BatchNorm 的模块调用与函数调用都通过 ATen 追踪。
即使多次调用共享权重、形状相同，每次调用也只计一次。卷积反向按实际请求的
梯度计数。对于矩阵乘法，分析器根据对应自动求导节点返回的梯度，将观测到的
乘法区分为输入梯度和权重梯度。检查点重算提供梯度信息，不额外计一次前向能耗。

按算子读取结果时，卷积使用 ``aten.convolution.default`` 和
``aten.convolution_backward.default``，线性层使用 ``aten.mm.default``、
``aten.addmm.default`` 或 ``aten.bmm.default``。在 ``torch.inference_mode()`` 下，
PyTorch 也可能直接派发 ``aten.conv1d``、``aten.conv2d`` 或 ``aten.linear``，
报告使用实际派发的名称。在 ``mapping_summary`` 中，
通过 ``phase`` 和 ``core_type`` 区分前向、输入梯度和权重梯度。这些条目的
``source="trace"``，``T=1``。例如，4 个时间步、每步 2 个样本合并执行卷积时，
``B=8``。矩阵乘法的 ``B`` 是各批次的总行数。BatchNorm 保留 ``bn.forward``
和 ``bn.backward`` 名称，来源为 ``trace``。多步 BatchNorm 保留时间维，
用于计算逐时间步的统计量。

模型中注册的神经元通过 ``node(x)`` 或 ``node.functional_forward(...)`` 执行时，
每次调用产生一条 ``soma.forward`` 记录（``source="trace"``）。损失可以使用脉冲、
末态电压或记录的电压序列。即使同时使用多项，一次反传也只为该调用计一条
``soma.backward`` 记录（``source="module"``）。如果
``torch.autograd.grad(loss, spike)`` 在输出脉冲处停止，胞体反向不计费。

报告中的 ``neuromc_712c66_runtime_v3`` 采用以下口径。

* IF、LIF 及其 Simple 版本共用模拟器的 LIF 胞体和梯度公式，代理梯度的具体指令
  不另计价。该公式只适用于二元脉冲。调用 ``LIAFNode``、``ILIFNode``、
  ``ParametricLIFNode`` 或使用 ``spiking=False`` 的神经元会报错。
* 步长为 2 时，作者的
  `FPGA 驱动 <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/software_toolchain/src/fpga_driver/many_core/snn_eng_compute.c#L101-L111>`_
  启用梯度行列间插。例如，56×56 的输入经卷积得到 28×28 的输出，
  输入梯度和权重梯度都按 56×56 的网格计算。更大步长按各轴输入尺寸外推。
* 多步 BatchNorm 和 ``SeqToANNContainer`` 内的 BatchNorm 都保留时间步数。
  未折叠的 BatchNorm 在训练和推理时都按模拟器的完整公式计价。
* Adam 和 AdamW 共用
  `更新公式 <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L999-L1002>`_。
  每个有梯度的标量计 4 次加法、11 次乘法和 1 次开方，与参数形状无关。
  SGD 沿用 SpikingJelly 的估算。与旧报告比较前，请用同一版本重算。

SpikingJelly 按运行时张量形状和 16×16 阵列的数据流推算访存量。前向和输入梯度
计算复用驻留权重，权重梯度在阵列中累加。各 SRAM 存储区和寄存器的读写单价取自
`模拟器的硬件配置 <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L305-L382>`_。
例如，读出 16 个 16 位膜电位共需 256 位，按该存储区一次 256 位读取计
92.68 pJ。传输量不足一次时按比例计价。默认不计 DRAM 和片上网络能耗。
报告里的 ``technology_nm=32`` 来自模拟器的存储配置，论文中的 28 nm 用于 RTL 评估。

便捷入口始终执行前向；提供 ``target`` 和 ``loss_fn``
时继续执行反向，另提供 ``optimizer`` 时估算优化器阶段。损失构造不计入前向能耗，
但会保留反向所需的矩阵乘法和 BatchNorm 信息。手工分阶段统计可使用
:class:`NeuroMCEnergyProfiler <spikingjelly.activation_based.op_counter.neuromc.core.NeuroMCEnergyProfiler>`。

主要限制如下：

* 不支持的能耗相关算子会拒绝生成总量；
* 手工分析使用 ``stage(name, phase=..., reuse_weights=...,
  batch_norm_backward=...)`` 显式传递映射语义；同一
  上下文内复用阶段名称时必须使用相同选项；
* 便捷入口会清空已有梯度，但不会调用 ``optimizer.step()`` 或修改模型参数；
* 不支持转置卷积和三维卷积。无法关联到已记录前向调用的矩阵梯度会导致报错；
* 重复调用卷积、线性层和 BatchNorm 时，可以只对部分调用反传。即使保留
  计算图，BatchNorm 的每次反传也使用对应前向的输入精度和维度。若矩阵乘法
  或 BatchNorm 的前向发生在分析上下文之外或 ``suspend()`` 期间，反传会使报告无效；
* 使用 ``create_graph=True`` 时仍统计一阶梯度。若无法区分检查点重算和
  梯度计算，或已记录的反向执行中断，``get_report()`` 会抛出
  ``ValueError``。若异常发生在首个 ATen 操作之前，请在退出反向阶段后再捕获，
  以便分析器识别中断。要单独统计重试，请重新绑定模型并进入新的分析上下文；
* 结果来自硬件模型，不是真实芯片功耗测量。

SpikeSim 运行时能耗
-------------------

``estimate_spikesim_energy`` 在关闭梯度的情况下统计 ``nn.Conv2d`` 和
``F.conv2d`` 推理阶段。请先将模型设为 ``eval`` 模式。同一作用域内的函数式卷积按
卷积核形状、步幅、填充、膨胀率和输入空间尺寸分组累加。同一 ``nn.Conv2d``
层多次调用时仍需保持输入输出形状一致。

使用 ``SpikeSimEnergyProfiler`` 时，``profiler.counter.get_total()["dense_pe_cycle_count"]``
给出 PE 周期总数，``profiler.counter.get_stage_stats()`` 给出各阶段的分块行数。

* ``activity_mode="dense"`` 是默认模式。每个处理单元周期的单价已包含神经元成本，
  输入中的零值不会减少周期数。作者脚本假设卷积核和输出为正方形，
  SpikingJelly 对矩形卷积核和输出使用实际面积。
* ``activity_mode="event"`` 使用相同的硬件系数。对于二元输入，SpikingJelly
  分别统计活跃的输入分块、交叉阵列行和输出分块位置。其他输入采用稠密计数。
* 模型不支持分组卷积和转置卷积。默认 ``strict=True``，遇到不支持的阶段或空报告时
  报错。
* 默认 ``require_if_lif_neurons=True``。SpikeSim 会检查当前线程在分析期间通过
  ``node(x)`` 和 ``node.functional_forward(...)`` 调用的神经元。直接执行底层
  张量运算时，SpikeSim 无法判断神经元类型。

通过配置对象选择 event 模式。以下结果只覆盖卷积阶段。末个输入分块未填满时，
分块的阵列能耗由实际通道分摊。

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import op_counter

    model = nn.Conv2d(3, 8, 3, bias=False).eval()
    x = torch.zeros(1, 3, 5, 5)
    x[0, 0, 2, 2] = 1
    config = op_counter.SpikeSimEnergyConfig(activity_mode="event")
    report = op_counter.estimate_spikesim_energy(model, x, config=config)
    print(report.breakdown_pj)

验证与来源
+++++++++++++++++

模型来源
--------

* Simple Energy（``spikingjelly-defined``）按每步读写状态各一次估算逻辑访存。
  `Horowitz，ISSCC 2014 <https://doi.org/10.1109/ISSCC.2014.6757323>`_ 图 1.1.9 列出 FP32 乘法和加法的成本。
  `Shen 等，NeurIPS 2025 <https://doi.org/10.52202/085713-5334>`_ 的
  `STEP 表 9 <https://proceedings.neurips.cc/paper_files/paper/2025/file/e9fece10c0f4ffdcf015ab676f370fbd-Paper-Datasets_and_Benchmarks_Track.pdf#page=9>`_ 给出默认单价。
* Lemaire（``paper``）依据
  `Lemaire 等，ICONIP 2022，2023 年出版 <https://doi.org/10.1007/978-3-031-30105-6_48>`_。
  `预印本 v1 <https://arxiv.org/pdf/2210.13107v1#page=3>`_ 的全连接公式（2）比代码多一个
  ``N_in`` 因子，且没有列出复位项。SpikingJelly 按实际输入脉冲数乘
  ``N_out`` 计突触累加，复位沿用公式（1）。
* NeuroMC（``source-aligned``）依据
  `Li 等，Nature Communications 2026 <https://doi.org/10.1038/s41467-026-70586-x>`_ 及作者提交 ``712c66f`` 的
  `胞体成本 <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/classes/cost_model/cost_model.py#L942-L956>`_ 和
  `存储配置 <https://github.com/dayanhn/NeuroMC/blob/712c66f47cf76ae530a55f8bcad3858bd68788de/code/hardware_dse_simulator/codes/zigzag/inputs/examples/hardware/aicore/aicore_fe.py#L10-L26>`_。算子到硬件的运行时映射由 SpikingJelly 实现。
* SpikeSim dense（``reference-code``）采用
  `Moitra 等，IEEE TCAD 2023 <https://doi.org/10.1109/TCAD.2023.3274918>`_ 的作者代码
  `compute_energy（c2627bc） <https://github.com/Intelligent-Computing-Lab-Panda/SpikeSim/blob/c2627bc091a47bdcb630ca6207eaf44a00bd1da4/SNN_train_infer_quantization_ela/ela_spikesim.py#L38-L70>`_。
* SpikeSim event（``spikingjelly-defined``）沿用上述系数。
  `按分块活动量计价的公式 <https://github.com/fangwei123456/spikingjelly/blob/5314fc91e33876a8513cb53acfd1c8a832b66b62/spikingjelly/activation_based/op_counter/spikesim/formulas.py#L75-L123>`_ 由 SpikingJelly 定义。

`NeuroBench（Yik 等，Nature Communications 2025） <https://doi.org/10.1038/s41467-025-56739-4>`_
将突触运算与神经元更新分开。SpikingJelly 的网络 AC 还包括残差相加、平均池化等操作。

来源模型一致性检查
------------------

基准用论文公式重建 Lemaire 参考值，用固定版本的作者代码计算 SpikeSim dense 和
NeuroMC 参考值。三组对照检查公式和实现的一致性，不涉及硬件实测。

相对偏差按 ``abs(E_SJ / E_origin - 1)`` 计算。原始 P90 倍率是
``max(E_SJ / E_origin, E_origin / E_SJ)`` 的第 90 百分位数。
倍率为 1 表示在该分位点两侧数值一致。

.. list-table:: 归档对照结果（1,290 个案例）
   :header-rows: 1

   * - 模型
     - 案例数
     - CSV 中数值不同的案例数
     - 最大相对偏差
     - 原始 P90 倍率
   * - Lemaire
     - 288
     - 24
     - 0.297%
     - 1.000000x
   * - SpikeSim dense
     - 216
     - 0
     - 0%
     - 1.000000x
   * - NeuroMC
     - 786
     - 524
     - 0.149%
     - 1.000408x

* Lemaire 的参考值和运行时估计都按实际输入脉冲数计算全连接层的突触累加。
  只有运行时估计计入全连接层的复位成本，因此有输出脉冲的 24 个案例存在差异。
* 表中 NeuroMC 数据来自提交 ``96af9648``。旧版前向估计略低，输入梯度估计略高。
  v3 修正寄存器和胞体访存后，用作者模拟器 ``712c66f`` 复测这 786 个案例，
  每个案例的相对误差都小于 ``1e-12``。

Kendall tau-b 比较成对案例的顺序，Spearman rho 比较名次。这两项、tau-b 的
95% 自助法区间端点和 log-Pearson r 在三组结果中保留两位小数后均为 1.00。
:download:`案例级 CSV <../../_static/tutorials/op_counter/energy_model_validation.csv>`
列出完整数值、版本和去尺度 P90 倍率。去尺度时，先减去对数比值的中位数再计算分位数。

这些案例未独立验证 NeuroMC 的 BatchNorm 和优化器成本、Simple Energy 或 SpikeSim event。

随机初始化网络的单步回归
---------------------------

旧基准每个配置使用一个随机样本和一个时间步。复测时，去掉每个网络的首层后，
596 次卷积中有 535 次输入全零。首层占 Simple 总估计的 73.4% 至 96.7%。
下图描述这组配置的排序，训练后网络的样本差异另见下一节。

脚本在 32、40、48、56 四种输入边长下运行 VGG-11/13/16/19 和 SEW-ResNet-18/34/50，
共 28 组配置。VGG 不使用 BatchNorm，SEW-ResNet 使用恒等归一化。脚本提取各层
Conv2d 的实际输入，让五种模型分别估算相同的 Conv2d + IF 阶段。结果只覆盖这些阶段。
Spikformer 的注意力和多层感知机主要使用 Conv1d，超出了 SpikeSim 的范围。

.. figure:: ../../_static/tutorials/op_counter/energy_model_cross_validation.png
   :alt: 五种能耗模型在 VGG 和 SEW ResNet 上的相关性矩阵
   :align: center

   Simple Energy 与 Lemaire 的排序最接近（Kendall tau-b ``0.94``）。NeuroMC 与
   SpikeSim dense 为 ``0.74``，与 SpikeSim event 为 ``0.63``。这些差异来自访存、
   硬件映射和稀疏活动假设，不表示某个模型更准确。

图中还列出了 Spearman rho 和 log-Pearson ``r``。排序接近的模型可能给出
相差很大的绝对能耗。各配置的结果见
:download:`交叉比较 CSV <../../_static/tutorials/op_counter/energy_model_cross_validation.csv>`。

在仓库根目录运行以下命令可复现基准。

.. code-block:: bash

    uv run python benchmark/energy_model_validation.py \
        --spikesim-root /path/to/SpikeSim \
        --neuromc-root /path/to/NeuroMC

脚本需要上文指定的 SpikeSim 和 NeuroMC 提交，CI 不运行这项基准。

训练后的多步 MNIST 网络
--------------------------

用 `torchvision 的 MNIST 数据 <https://raw.githubusercontent.com/pytorch/vision/v0.27.0/torchvision/datasets/mnist.py>`_ 训练三层卷积 IF 网络。
训练集 60,000 张图，随机种子 2026，4 步，3 轮。用完整测试集的 10,000 张图验证，
2、4、8 步的准确率分别为 97.29%、97.44%、97.36%。

能耗实验固定 :download:`训练权重 <../../_static/tutorials/op_counter/mnist_if.npz>`，
按测试集顺序每类取前 10 张图。每次将一张图的像素除以 255，重复输入同一帧，
序列内保留膜电位，换图前重置。五种估计器分别回放相同的三段 Conv2d + IF，
不计最后的分类器。4 步时三层平均发放率为 17.33%、19.17%、30.53%。

.. csv-table:: 4 步时每条序列的平均能耗（µJ）
   :header: 模型, 三层, 去首层, 绝对差, 首层占比, τ, 去首层 τ

   Simple, 21.419, 13.645, 0, 36.3%, 1.0000, 1.0000
   Lemaire, 4.348, 3.824, 17.071, 12.1%, 0.9496, 0.9500
   NeuroMC, 2.539, 1.365, 18.880, 46.2%, —, —
   SpikeSim dense, 0.974, 0.325, 20.445, 66.7%, —, —
   SpikeSim event, 0.885, 0.235, 20.534, 73.4%, 0.7681, 0.7681

去首层只扣除首层能耗，后两层仍接收原来的脉冲。首层占比为 100 条序列的首层能量之和
除以三层能量之和。
绝对差是各样本三层能量与 Simple 的差值取绝对值后再求平均。τ 是与 Simple 的
Kendall tau-b，按固定步数对 100 张图排序。横线（CSV 中为 ``NA``）表示所有样本并列，无法计算 τ。
模型间差额不能用作硬件测量误差。

:download:`能耗汇总 CSV <../../_static/tutorials/op_counter/energy_mnist_summary.csv>`
包含 2、4、8 步的结果，每种估计器在每个步数下占一行，共 15 行。
后两层的 600 条输入序列均有脉冲。复测使用提交 ``cdc4f654``、NeuroMC v3、
PyTorch 2.12.0、CPU FP32，批大小为 1。

.. code-block:: bash

    uv run python benchmark/energy_model_mnist.py --data-root ./data

脚本会下载缺少的数据，在 ``benchmark/output/energy_mnist/`` 下生成
``energy_mnist_summary.csv`` 和 ``energy_mnist.csv``。前者是汇总表，
后者保留 900 行逐图、逐层明细，包括输入非零数、输出脉冲数和能耗（pJ）。
加 ``--train`` 可重训权重。跨版本比较时请沿用归档权重。
