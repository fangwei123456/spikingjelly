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
    from spikingjelly.activation_based import neuron, op_counter

    model = nn.Sequential(
        nn.Linear(8, 16, bias=False),
        neuron.IFNode(),
        nn.Linear(16, 4, bias=False),
    )
    x = (torch.rand(2, 8) > 0.5).float()

    flop_counter = op_counter.FlopCounter()
    mem_counter = op_counter.MemoryAccessCounter()
    state = op_counter.NeuronStateCounter()

    with op_counter.DispatchCounterMode(
        [flop_counter, mem_counter, state],
        strict=False,
    ):
        _ = model(x)

    print("FLOPs:", flop_counter.get_total())
    print("Memory access (bytes):", mem_counter.get_total())
    print("Global FLOP record:", flop_counter.get_counts()["Global"])
    print(state.get_total("Sequential.1")["state_reads"])
    print(state.get_projection_counts()["Global"]["potential_buffer_bytes"])

神经元计数器将字节数与操作次数分开统计。重复调用时，``state_reads``
累加读取的字节数，``potential_buffer_bytes`` 只取该作用域内的缓冲区峰值。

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
只有输入和权重同时为 1 的位置才计入 SynOps。

例如，一个输出神经元的权重为 ``[0., 1.]``。输入 ``[0.5, 0.2]`` 时记 1 次 SynOp，
输入 ``[1., 0.]`` 时记 0 次。后一种情况仍然需要读取第一个权重。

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

该结果是工作负载在 roofline 图上的测量点，还需配合硬件峰值 FLOPs 和带宽。
计数采用理想化口径：每个 MAC 计 2 FLOPs，逻辑输入读取一次，逻辑输出写入一次；
不建模 tiling、cache、fusion、bank conflict 或真实 DRAM 流量。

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

``op_counter`` 目前提供四个高层入口、五种能耗口径：

* ``estimate_simple_energy``：运行时 MAC/AC/访存的简单能耗；
* ``estimate_lemaire_energy``：Lemaire 风格解析式前向推理能耗；
* ``estimate_neuromc_runtime_energy``：运行时 NeuroMC 风格能耗；
* ``estimate_spikesim_energy``：运行时 SpikeSim dense 或 event Conv2d 能耗。

Simple Energy 和 SpikeSim event 由 SpikingJelly 定义。Lemaire 按论文实现，
NeuroMC 和 SpikeSim dense 按作者模型实现。Lemaire、NeuroMC 和 SpikeSim dense
已经过来源一致性评测；Simple Energy 和 SpikeSim event 没有独立的外部参考实现。

.. list-table::
    :header-rows: 1

    * - 估计器
      - 主要用途
      - 覆盖范围
      - 主要边界
    * - ``estimate_simple_energy``
      - 归一化的运行时能耗比较
      - MAC、AC、权重/bias 读取和持久神经元状态读写
      - 不包含信号流、FIFO、路由、寻址和硬件映射
    * - ``estimate_lemaire_energy``
      - 与 Lemaire 公式对齐的前向 SNN 推理估计
      - ops、寻址、运行时尺寸的访存、神经元状态访存
      - 仅前向推理；是解析式估计，不是硬件仿真
    * - ``estimate_neuromc_runtime_energy``
      - 前向、反向和优化器阶段的运行时能耗
      - NeuroMC 风格映射下的计算和访存
      - 仅覆盖受支持的执行片段和阶段语义
    * - ``estimate_spikesim_energy``
      - SpikeSim 风格卷积加速器估计
      - 带有 SpikeSim 系数的 Conv2d 阶段能耗
      - 只适用于受支持的 Conv2d 推理阶段，不是通用完整模型能耗估计器

五种口径使用不同的成本和硬件假设，绝对值不能交叉比较。

每份报告的 ``model_info`` 给出稳定模型 ID、来源、工艺节点、精度、适用范围和
保真度。实际成本配置保存在 ``config`` 中，NeuroMC 使用 ``memory_config``。
``paper``/``reference-code`` 表示论文或作者脚本复刻，``source-aligned`` 表示采用
作者常量和表格但保留本项目的运行时映射，``spikingjelly-defined`` 表示公式由
SpikingJelly 明确定义。汇报结果时，应注明估计器、执行阶段、成本配置、输入类型
和稀疏度。

简单运行时能耗模型
--------------------

``estimate_simple_energy`` 执行一次前向传播，按
``MAC * E_MAC + AC * E_AC + bytes * E_memory`` 估算能耗。

* 二元输入只读取脉冲触发的连接权重，其他输入按全部连接计算。
  每个持久神经元状态张量每步读取和写回各一次。
* 输入电流和输出脉冲按片上信号流处理。估计不包含 FIFO、寻址、路由、缓存复用和硬件映射。
* ``SynOps`` 是 AC 的子集，不重复计入能耗。
* 默认采用 Horowitz 2014 的 FP32 算术成本和 STEP Table 9 的 ``24.96 pJ/byte``。
  FP16 和 INT8 预设只更换算术单价，字节数取决于运行时的张量类型。

Simple 的覆盖范围与严格模式
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

使用相同操作数时，模块调用和直接调用 ``F.linear`` 或 ``F.conv2d`` 的逻辑读取量相同。
以带偏置、两个输入、三个输出的 FP32 线性层为例，``[[1., 0.]]`` 触发三条连接，
读取 12 字节权重和 12 字节偏置。再执行一次，两项读取量都翻倍。

比较总量前，请先查看 ``report.warnings``。默认报告保留已知成本，并按作用域、
算子和次数列出缺项。例如，LIF 层的状态大小已知，但乘法、除法或比较的成本可能未知。
``multi_head_attention_forward`` 内的矩阵乘法则可能只知道计算量，无法确定权重。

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
* 二元输入使用 SNN 事件公式。非二元输入即使稀疏，也按 FNN 稠密公式计算。
  分组卷积和深度卷积按每组输出通道数计算脉冲扇出。
* 默认 ``strict=True``，遇到无法确定权重的矩阵乘法、转置卷积或超出论文
  IF/LIF 范围的 ``BaseNode`` 类型时直接报错。设为 ``False`` 时告警并跳过未支持的成本。

NeuroMC 运行时能耗
--------------------

``estimate_neuromc_runtime_energy`` 记录实际执行的模块和 ATen 算子片段，再按
固定的 NeuroMC 权重驻留 FE/BE/WE 映射和 v1 成本表估算能耗。统计结果
随实际分支、调用次数和张量形状变化；未执行的模块不计入报告。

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
用于计算逐时间步的统计量。每次神经元调用对应一条 ``source="trace"`` 的
``soma.forward`` 记录，包括已识别的不透明神经元算子。胞体梯度由完整反向钩子
确定边界，来源为 ``source="module"``。

作者代码以静态工作负载和映射为输入，由 ZigZag 计算 MAC、部分和与
各级访存。SpikingJelly 不在运行时调用 ZigZag，而是把实际捕获的片段代入
同一个固定 16×16 权重驻留映射。两者使用相同的循环维度、数据搬运
规则和成本常量。运行时实现按片段形状计算，不按网络名或层号查表。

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

* 默认的 ``activity_mode="dense"`` 使用 SpikeSim 作者代码中的 PE-cycle 公式。
  输入中的零值不会减少周期数。
* ``activity_mode="event"`` 选择 ``spikingjelly_spikesim_event_v1``。二元输入
  使用 SpikeSim 常量和 SpikingJelly 的 A/R/Z 公式，其他输入使用稠密公式。
* 模型不支持分组卷积和转置卷积。默认 ``strict=True``，遇到不支持的阶段或空报告时
  报错。默认 ``require_if_lif_neurons=True``，只接受 IF/LIF 风格的神经元。

验证与来源
+++++++++++++++++

模型来源
--------

* Simple Energy 算术单价：`Horowitz 2014 <https://doi.org/10.1109/ISSCC.2014.6757323>`_；
  访存单价：`STEP Table 9 <https://openreview.net/pdf?id=SzwU2XrXIS>`_。
* Lemaire：`An Analytical Estimation of Spiking Neural Networks Energy Efficiency
  <https://arxiv.org/abs/2210.13107>`_。
* SpikeSim dense：作者代码 commit
  `c2627bc <https://github.com/Intelligent-Computing-Lab-Yale/SpikeSim/commit/c2627bc091a47bdcb630ca6207eaf44a00bd1da4>`_。
* NeuroMC：作者代码 commit
  `712c66f <https://github.com/dayanhn/NeuroMC/commit/712c66f47cf76ae530a55f8bcad3858bd68788de>`_。

来源模型一致性检查
------------------

你可以用参考结果检查估计器是否实现了来源公式。比较双方都是分析模型，结果不代表
硬件能耗。SpikeSim 和 NeuroMC 使用上述固定版本的作者代码。Lemaire 采用论文
方程（1）至（20），全连接层按每个输入脉冲产生一次 ``N_out`` 扇出计数，与论文
对 ``theta_in`` 的定义一致。

各指标的含义如下：

* Kendall tau-b 比较案例两两之间的高低顺序。``1`` 表示顺序完全一致，``0``
  表示没有稳定的排序关系，``-1`` 表示顺序完全相反。
* Spearman rho 计算两组名次的相关性。它也位于 ``[-1, 1]``，并且比 tau-b 更
  关注单个案例的名次移动幅度。
* 原始 P90 对称倍率是 ``exp(abs(log(E_SJ / E_origin)))`` 的经验 90 分位数。
  ``1.0x`` 最理想；``1.5x`` 表示该分位点落在参考值的 ``1 / 1.5`` 到
  ``1.5`` 倍之间。
* 去尺度 P90 对称倍率在移除 log 比值的中位数后做同样计算。将它与原始 P90
  对照，可以区分近似固定的尺度偏差和随工作负载改变的形状误差。

参考结果（commit 96af9648，固定版本来源模型）：

.. list-table:: 验证结果
   :header-rows: 1
   :widths: 18 11 21 11 11 12 14 14

   * - 估计器模式
     - 可比案例数
     - Kendall tau-b（95% bootstrap 区间）
     - Spearman rho
     - Log-Pearson r
     - 原始 P90 倍率
     - 去尺度 P90
     - 中位尺度 E_SJ/E_origin
   * - Lemaire
     - 288
     - 1.00 [1.00, 1.00]
     - 1.00
     - 1.00
     - 1.00x
     - 1.00x
     - 1.00x
   * - SpikeSim dense
     - 216
     - 1.00 [1.00, 1.00]
     - 1.00
     - 1.00
     - 1.00x
     - 1.00x
     - 1.00x
   * - NeuroMC
     - 786
     - 1.00 [1.00, 1.00]
     - 1.00
     - 1.00
     - 1.00x
     - 1.00x
     - 1.00x

局限性：

* NeuroMC 实现和参考值来自同一作者模型；这里检查来源一致性，不是独立验证。
* 参考值均为分析模型结果，不是硬件测量。
* 覆盖仍不完整：Lemaire 参考值由论文方程重建且无公开作者代码；NeuroMC 的 BN
  和优化器公式、Simple Energy 和 SpikeSim event 未使用独立的端到端外部
  估计器。

真实网络交叉比较
----------------

交叉比较使用 VGG-11/13/16/19 和 SEW-ResNet-18/34/50，在 32、40、48、56 四种
输入尺寸下运行，共 28 个网络案例。VGG 使用无 BN 版本，SEW ResNet 使用恒等归一化。脚本先运行完整网络，再提取实际执行的 Conv2d 输入，将同一组 Conv2d 到 IF 的阶段， 分别交给五种能耗口径。结果只覆盖共同支持的卷积-神经元部分，不是整网
能耗。

Spikformer 未纳入矩阵：其注意力和多层感知机主要使用 Conv1d，而 SpikeSim 只支持
Conv2d；只统计图像块嵌入不能代表整网。

.. figure:: ../../_static/tutorials/op_counter/energy_model_cross_validation.png
   :alt: 五种能耗模型在 VGG 和 SEW ResNet 上的相关性矩阵
   :align: center

   Simple Energy 与 Lemaire 的排序最接近（Kendall tau-b ``0.94``）。NeuroMC 与
   SpikeSim dense 为 ``0.74``，与 SpikeSim event 为 ``0.63``。这些差异来自访存、
   硬件映射和稀疏活动假设，不表示某个模型更准确。

交叉比较中，tau-b 不低于 ``0.90`` 表示排序高度一致，``0.70`` 到 ``0.90``
表示较强相关。这是经验范围；高相关性也不表示绝对能耗接近。

图中同时给出 Spearman rho 和 log-Pearson ``r``。各网络的五种能耗结果记录在
:download:`交叉比较 CSV <../../_static/tutorials/op_counter/energy_model_cross_validation.csv>`。

手动运行基准脚本：

.. code-block:: bash

    uv run python benchmark/energy_model_validation.py \
        --spikesim-root /path/to/SpikeSim \
        --neuromc-root /path/to/NeuroMC

案例输入、双边评分、指标和版本信息记录在
:download:`案例级 CSV <../../_static/tutorials/op_counter/energy_model_validation.csv>` 中。
该脚本依赖固定版本的外部仓库，因此不在 CI 中运行。
