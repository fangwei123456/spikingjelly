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

内置计数器以 PyTorch 实际执行的 ATen 算子为准。模块和它调用的函数只计一次。
共享权重的两次调用分别计数。每个事件同时记在 ``Global`` 和所属的各级作用域中，
取总量时直接读取 ``Global``，避免重复相加。

根据需要观察的对象选择上下文管理器。

* ``DispatchCounterMode`` 拦截 ATen 算子。
* ``FunctionCounterMode`` 对 ``torch.*`` 函数执行自定义规则。
* ``ModuleCounterMode`` 将计数器绑定到模型，并支持自定义模块规则。

这些模式观察上下文内的调用。模型仍正常执行，因此神经元状态和训练缓冲区可能
变化。多个计数器可以统计同一次执行，并区分二值脉冲和稠密激活，反映输入稀疏度
及执行阶段。

基础计数工作流
++++++++++++++++++++++++

使用 ``DispatchCounterMode``
------------------------------

1. 实例化一个或多个计数器；
2. 在 ``DispatchCounterMode`` 内执行一次真实前向或前向加反向；
3. 用 ``get_counts()`` 读取按作用域划分的计数，或用 ``get_total()`` 读取全局总数。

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

    with op_counter.DispatchCounterMode(
        [flop_counter, mem_counter],
        strict=False,
    ):
        _ = model(x)

    print("FLOPs:", flop_counter.get_total())
    print("Memory access (bytes):", mem_counter.get_total())
    print("Global FLOP record:", flop_counter.get_counts()["Global"])

包级日志会以 ``DEBUG`` 级别输出逐算子记录。该日志在大型模型上开销较高，
只应在排查计数问题时启用：

.. code-block:: python

    from spikingjelly.logger import logger

    logger.enable("spikingjelly")

上述算子分发示例使用 ``strict=False``，未支持的辅助算子会被跳过。确认计数器覆盖目标
路径后，可改用 ``strict=True`` 让未支持的算子立即报错。

使用 ``ModuleCounterMode``
----------------------------

内置的 ``NeuromorphicMemoryAccessCounter`` 观察绑定模型前向执行的 ATen 算子，
包括函数式投影。钩子提供活跃模块、时间步和状态大小。对于无法判定权重角色的
裸矩阵乘法，计数器记录未支持事件，设置 ``strict=True`` 时直接报错。

自定义模块计数器的规则键为 ``("forward" | "backward", module_type)``。
``ModuleCounterMode`` 管理钩子、作用域和异常清理，但不会自动重置计数器。作用域
以 ``Global`` 开始，随后是根模块类型和完整的子模块路径。

.. code-block:: python

    memory_counter = op_counter.NeuromorphicMemoryAccessCounter()
    from spikingjelly.activation_based import functional

    functional.reset_net(model)
    with op_counter.ModuleCounterMode(
        [memory_counter], model=model, strict=True
    ) as mode:
        _ = model(x)

    print(memory_counter.get_counts()["Global"])
    print(mode.get_unsupported(memory_counter))

三种模式都可在上下文结束后调用 ``mode.get_unsupported(counter)``，查看非严格
模式跳过的目标。

可用的计数器
----------------

* :class:`FlopCounter <spikingjelly.activation_based.op_counter.flop.FlopCounter>`：
  统计浮点操作数，适合做 ANN 风格的计算强度分析。
* :class:`MemoryAccessCounter <spikingjelly.activation_based.op_counter.memory_access.MemoryAccessCounter>`：
  按字节统计运行时访存流量。
* :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`：
  统计脉冲驱动的突触加法操作。稠密浮点输入不会贡献 SynOps。
* :class:`MACCounter <spikingjelly.activation_based.op_counter.mac.MACCounter>`：
  统计乘加操作。
* :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`：
  统计未被建模为 MAC 的加法类算术工作。

MAC 表示一次乘法及累加，AC 表示加法，SynOps 统计脉冲驱动的突触加法。
这些计数器统计不同含义的工作量。例如，脉冲驱动的线性层可能产生 SynOps 和
ACs，但不产生 MACs。``SynOpCounter`` 只把二值脉冲输入计为 SynOps；稠密浮点输入
得到 0。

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

``estimate_simple_energy`` 执行一次前向传播，并按下式换算运行时计数：
``MAC * E_MAC + AC * E_AC + bytes * E_memory``。

主要假设如下：

* 参数访存包括每次投影使用的权重和偏置。二元输入只读取脉冲触发的连接权重，
  稠密输入按全部连接计算。每个持久神经元状态张量每时间步读取和写回各一次。
* 输入电流和输出脉冲按片上信号流处理。估计不包含 FIFO、寻址、路由、缓存复用和硬件映射。
* ``SynOps`` 是 AC 的子集，不重复计入能耗。
* 默认采用 Horowitz 2014 的 FP32 算术成本和 STEP Table 9 的 ``24.96 pJ/byte``。
  FP16 和 INT8 预设只更换算术单价，字节数取决于运行时的张量类型。

Simple 的覆盖范围与严格模式
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

使用相同操作数时，模块调用和直接调用 ``F.linear`` 或 ``F.conv2d`` 的逻辑读取量相同。
例如，带偏置的 FP32 线性层有两个输入和三个输出。输入为 ``[[1., 0.]]`` 时，
权重和偏置各读取 12 字节。即使共享参数，执行两次也会使两项读取量都翻倍。
Simple 按实际执行的 ATen 算子计数，模块钩子提供作用域和神经元状态大小。
单独按模块统计时，仍可在 ``ModuleCounterMode`` 中使用 ``NeuromorphicMemoryAccessCounter``。

比较总能耗前，请先查看 ``report.warnings``。默认报告会给出已估计的成本，
并按作用域、算子和次数列出缺项。例如，LIF 的状态读写可以正常计入，
但乘法、除法和比较的成本尚未建模。设置 ``strict=True`` 后，读取这类报告会抛出
``RuntimeError``，此时前向传播已经更新了模型状态。空执行或中断执行也会报错。
Identity 和已支持的布局操作可以返回零能耗，不触发告警。

不透明神经元算子可能只暴露状态大小，内部算术仍不可见，Simple 会报告计算缺项。
手动使用 ``SimpleEnergyProfiler`` 时，上下文内的损失计算等前向操作也会计入，
自动求导引擎执行的反向操作不计入。

直接执行矩阵乘法或在 ``multi_head_attention_forward`` 等复合函数内执行投影时，
分析器可能无法识别权重或偏置。Simple 会报告缺项，省略无法确定的参数访存。
覆盖范围取决于 PyTorch 实际暴露的操作，使用 ``inference_mode()`` 时也可能变化。
编译、算子融合、自动混合精度和任意权重变换可能隐藏部分操作。
直接调用原生函数式神经元转换会绕过状态钩子。

Lemaire 解析式推理能耗
------------------------

``estimate_lemaire_energy`` 执行一次前向传播，再把突触操作、MAC/AC、寻址、
神经元状态和逐层 SRAM 访问代入 Lemaire 解析式。线性层与卷积层无论通过模块
还是函数调用，都按实际操作数计算本地参数容量。单独执行的偏置加法归入同一层。
裸矩阵乘法缺少明确的突触角色，默认会触发异常。估计时需注意以下限制。

* 仅前向推理；
* 是解析式估计，不是周期精确的硬件仿真；
* 运算和访存固定使用论文的 32 位口径，不随宿主张量数据类型改变；
* 参数、FIFO 和膜电位访问先按各层本地 SRAM 容量计价，再汇总能耗；
* 二元输入使用 SNN 事件公式，稀疏但非二元的输入仍使用 FNN 稠密公式；
* 分组卷积和深度卷积按每组输出通道计算脉冲扇出；
* 神经元只支持论文范围内的 IF/LIF，其他 ``BaseNode`` 默认直接拒绝；
* SNN FIFO 默认容纳 1000 个消息；可通过 ``snn_fifo_capacity_elements`` 覆盖；
* 默认 ``strict=True``，不支持的转置卷积直接报错；显式设为 ``False`` 时才警告并跳过。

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

``estimate_spikesim_energy`` 统计实际执行的 Conv2d 推理阶段。默认 ``dense`` 模式
使用作者代码的 PE-cycle 公式；``event`` 模式使用 SpikingJelly 定义的稀疏公式。
这里的 ``dense`` 表示按完整 PE cycle 计费，不是全连接层；输入中的零值不会降低
已执行卷积的能耗。

主要限制如下：

* 模型应处于 ``eval`` 模式；默认 ``strict=True``，未支持的 Conv2d 阶段或空报告
  直接报错；
* 关闭梯度后，``nn.Conv2d`` 和 ``F.conv2d`` 都可计数。模型不支持分组卷积和转置卷积。
  重复调用累加到同一阶段。同一作用域内的不同卷积核形状使用独立阶段名。
* 默认 ``activity_mode="dense"`` 时，运行时脉冲稀疏度不会降低能耗；
* ``activity_mode="event"`` 对应 ``spikingjelly_spikesim_event_v1``，
  使用 SpikeSim 常量和本项目定义的 A/R/Z 稀疏公式；
* 默认 ``require_if_lif_neurons=True``，只接受 IF/LIF 风格神经元。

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
