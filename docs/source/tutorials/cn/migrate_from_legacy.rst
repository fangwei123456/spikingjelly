升级到 SpikingJelly 2
=======================================

本教程作者： `fangwei123456 <https://github.com/fangwei123456>`_

English version: :doc:`../en/migrate_from_legacy`

升级前请查阅所用版本对应的章节。次版本可能需要迁移；保留 2.0 接口时可固定
``spikingjelly>=2.0,<2.1``。

迁移 2.1.0 版在线学习模型
-------------------------------------------

* 用 ``nn.Sequential`` 替换 ``layer.OTTTSequential``，将
  ``projection, neuron.OTTTLIFNode(...)`` 合并为 ``layer.OTTTProjLIF(projection, ...)``。
  独立神经元用 ``neuron.SLTTLIFNode(decay_input=False, v_reset=None)`` 保留旧默认动力学。
  删除 ``GradwithTrace``、``ReplaceforGrad``、``SpikeTraceOp`` 以及列表解包。
* 输入迹现在属于投影。首层可积累实值输入，普通读出不再接收迹。BN 和随机层每步只
  执行一次，训练结果可能变化。训练态 BN 可放在配对层之后。保留原有
  Conv → BN → LIF 顺序时请在该处使用 SLTT。
* 用 :ref:`FPTTRegularizer <fptt-loop>` 替换 ``fptt_online_training_init_w_ra``
  和 ``fptt_online_training``，在训练循环中显式执行主更新和辅助重放。
* 用 :ref:`逐步训练循环 <online-learning-loop>` 替换 ``ottt_online_training``。
  每步调用 ``backward()`` 和 ``functional.detach_net(model)``。原 ``online=True``
  每步更新，``online=False`` 在序列末更新。独立序列间重置网络。
* 旧版 VGG 调用省略 ``spiking_neuron=neuron.OTTTLIFNode``。访问权重改用
  ``model.features[0].projection.weight``。参见 :ref:`online-learning-vgg-weights`。

2.0.0 到 2.1.0：神经元接口
-------------------------------------------

``BaseNode`` 的单步和多步计算相互独立。即使设置 ``store_v_seq=True``，
重写单步方法也不会改变多步计算。若要让普通调用和显式调用共用一套序列计算，
请实现 ``_multi_step(inputs, states, store_v_seq, **kwargs)``。
把原来只写在 ``multi_step_functional_forward`` 中的序列计算移到这里，
或分别重写两个多步入口。按登记顺序返回全部末态，保留输入状态和模块状态不变。
普通调用由基类写回结果。直接继承 ``BaseNode`` 而未实现序列计算时，多步调用会报错。

若希望普通序列调用逐步执行 ``single_step_forward``，请使用 Simple 系列。
重写该方法或修改充电、放电、重置方程时，请在 ``single_step_functional_forward``
中实现相同的动力学。显式序列调用会逐步执行这个方法。详见 :doc:`neuron`。

functional API 新增 ``liaf_multi_step``、``raf_multi_step``、``klif_multi_step``、
``cuba_lif_multi_step``、``clif_multi_step``、``ternary_if_multi_step`` 和
``ternary_lif_multi_step``；请分别核对状态和轨迹返回值。

从 2.0.0 升级还需注意：

* ST-BIF 函数从四项返回值改为 ``(out, q, acc_q)``，模块显式状态改为 ``(q, acc_q)``。
  用返回输出代替 ``cur_output`` 访问；返回输出已乘以 ``q_threshold``。
  重建 native 扩展并重新生成编译或导出图。
* 删除 ``invalidate_reset_cache`` 的导入和调用。``reset_net`` 遍历当前模型；
  调用方持有的 reset 快照须在结构变化后重新收集。
* 嵌套模块需要完整的子树状态。先用 ``functional.reset_net(module)`` 重置，
  再用 ``tuple(base.extract_memories(module))`` 替换旧的本地状态元组。
  用 ``functional.detach_net(module)`` 截断整棵子树的梯度。
  状态顺序见 :doc:`../../APIs/spikingjelly.activation_based.base`。
* DropConnect 的权重掩码和可选的偏置掩码初始值为 ``None``，其后是激活层的状态。
  例如，有偏置且 ``activation=neuron.IFNode()`` 时，初态为 ``(None, None, 0.0)``。
  定制跨步复用的布尔掩码请重写 ``_sample_masks``。``state_dict`` 的参数键不变。
* ``DropConnectLinear.reset()`` 只清空掩码，保留激活层状态。TD 多头注意力和
  SpikeZIP 注意力的 ``reset()`` 也保留子层状态。处理独立序列前请改用
  ``functional.reset_net(op)``。
* 改变输入形状前重置神经元，或提供匹配的显式状态。已物化状态形状不匹配时会报错，
  不再静默重置。
* 非脉冲 decoder 的 ``last_mem`` 和 ``last-me`` 改为 ``last-mem``；
  不支持的值现在会在构造时抛出异常。

更早的接口请参照下表，并按链接的 API 核对参数、返回值和 checkpoint 键。

2.0：自动执行与接口迁移
-------------------------------------------

.. list-table:: 旧用法与当前用法
    :header-rows: 1
    :widths: 40 60

    * - 旧用法
      - 当前用法
    * - 神经元 ``backend=``、修改 ``.backend``
      - 删除配置，模块和输入移动到同一设备
    * - ``functional.set_backend``、``supported_backends``
      - 删除调用；排查时使用 ``functional.neuron_implementation``
    * - backend 专用 functional 函数
      - 使用公开的 ``if_step``、``lif_step`` 或 ``*_multi_step``；核对参数和返回值
    * - ``cuda_kernel/``、``triton_kernel/`` 私有导入
      - 使用公开 neuron、functional 或 precision API，不导入 ``spikingjelly._ops``
    * - Experimental IF/LIF/PLIF 类
      - 使用 ``IFNode``、``LIFNode``、``ParametricLIFNode``
    * - Auto CUDA 及旧代码生成／推理图工具
      - 自定义动力学使用 ``FlexSN``，不再维护用户生成的旧 kernel
    * - ``FlexSNKernel``、``FlexSN.kernel``
      - 调用 ``FlexSN.functional_forward`` 时显式传入状态，省略 ``static_inputs`` 则使用已登记的张量
    * - ``SpikeLinear``、``SpikeConv*``、``spike_linear``、``spike_conv*``
      - 普通 Linear/Conv 加 memopt；专门算法使用保留的融合或 packed/sparse 投影
    * - CuPy 依赖和 ``cupy11``／``cupy12`` extras
      - 删除安装项；按需安装 Triton或本地构建原生 CUDA 扩展
    * - ``STBIFNeuron``
      - ``STBIFNode``
    * - Spikformer 的位置参数 ``tau``、``detach_reset``
      - 改为关键字参数
    * - ``cuda_threads``、``cuda_compiler_options``、``cuda_compiler_backend``、
        ``save_spike_as_bool_in_neuron_kernel``、``save_bool_spike_level``
        及对应的 ``SJ_*`` 变量
      - 删除
    * - ``MSTDPLearner(..., batch_size=...)``
      - 删除 ``batch_size``；改变 batch 前先调用 ``reset()``
    * - 旧 STDP 示例路径
      - 使用
        ``spikingjelly.activation_based.examples.plasticity.{stdp_trace,mstdp,mstdpet,stdp_mnist}``
    * - Tempotron 的 ``T``/``ret_type``、稠密脉冲 forward、``mse_loss`` 及
        checkpoint 键 ``model.summation_layer.weight``
      - 改用 ``duration``。``forward(spike_times, input_indices, batch_offsets)``
        返回 ``(v_max, t_peak, t_spike)``；损失自行实现。checkpoint 键为 ``weight``
    * - ``GaussianTuning.encode``
      - 改用 ``forward``；checkpoint buffers 为 ``mu`` 和 ``sigma2``
    * - schema v1 的推理产物
      - 重新导出；加载器只接受 schema v2

旧代码（不可在当前版本运行）：

.. code-block:: text

    neuron.LIFNode(step_mode="m", backend="cupy")
    functional.set_backend(net, "triton")

当前完整示例：

.. code-block:: python

    import torch
    from spikingjelly.activation_based import neuron, functional

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    node = neuron.LIFNode(step_mode="m").to(device)
    x = torch.rand(4, 2, 8, device=device, requires_grad=True)
    node(x).sum().backward()
    functional.reset_net(node)

IF/LIF/PLIF 序列 functional 接口显式接收初态，返回脉冲、最终状态和可选轨迹。例如：

.. code-block:: python

    spikes, v_final, v_seq = functional.lif_multi_step(
        x, torch.zeros_like(x[0]), tau=2.0, store_v_seq=True
    )

单步 ``lif_step`` 返回 ``(spike, v_next)``；多步 ``lif_multi_step`` 返回三个值。
迁移时按 :doc:`./neuron` 与公开 API 核对参数和返回值，避免只改函数名后缀。

日常使用无需选择实现。安装与诊断见 :doc:`./triton_backend`，精度配置见 :doc:`./precision`，自定义动力学见 :doc:`./flexsn`，省显存与投影见 :doc:`./memopt`。

迁移需要手动完成。旧版保存的完整模块 pickle 或 checkpoint 可能无法直接加载；优先使用可信来源的 ``state_dict``，并在当前模型定义下检查键和形状。

子包重命名
-------------------------------------------
旧 ``clock_driven`` 对应当前的 ``activation_based``，旧 ``event_driven`` 对应当前的 ``timing_based``。这次重命名随 0.0.0.0.14 发布，迁移示例见 `0.0.0.0.14 版本文档 <https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/>`_。
