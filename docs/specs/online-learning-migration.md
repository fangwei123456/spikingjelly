---
id: online-learning-migration
type: submodule-design
status: draft
title: 在线学习的兼容性、迁移与验收
parent: online-learning
references: [online-learning-step, model, memopt, op-counter]
---

# 兼容性、迁移与验收

[返回评审主稿](online-learning.md) · [单步计算与状态](online-learning-step.md)

按[版本约定](goal-and-requirements.md)在次版本中切换。
迁移目标是在相同权重、状态与模型结构下保持评估输出。训练时随机采样和 BN 的更新次数
会变化。即使当前输出相同，优化器第一次更新后，训练轨迹也可能分叉。

## 旧版基线

以下在 `e845420644a9`、CPU、PyTorch 2.12.0 上复核。新规则一栏来自公式。
对照实验从干净状态开始，两步之间不清零膜电位或迹。

### 迹的层号

依次放置三个带偏置的一维 `Linear`，中间各有一个 `OTTTLIFNode`，
用 `OTTTSequential` 连接。权重全为 1，偏置全为 0，除 `tau` 外采用默认参数。
输入依次为 `[[1.0]]` 和 `[[0.0]]`，只对第二步标量输出反传。
普通偏置梯度等于本步电流梯度，故权重梯度除以偏置梯度可读出实际参与计算的输入。

| 第一层 τ | 第二层 τ | 旧版第二层实测 | 第二层按新规则应取 |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 0.5 | 0.5 |
| 2 | 4 | 0.5 | 0.75 |
| 4 | 2 | 0.75 | 0.5 |
| 4 | 4 | 0.75 | 0.75 |

两层的脉冲序列均为 `[1, 0]`。固定第二层的 `tau`，改变第一层的 `tau`，
只要实际输入不变，第二层的迹就应不变。首层和读出层的对照见[主稿](online-learning.md)。

### BatchNorm 与池化

- **重复更新。** 在 `OTTTLIFNode → BatchNorm1d(2)` 中，两步分别输入
  `[[1,0],[0,1],[1,0],[0,0]]` 和 `[[0,1],[0,1],[1,0],[0,0]]`。
  对照层每步只接收一次脉冲。两种 `affine` 下，旧版与对照的脉冲路径输出一致，
  `num_batches_tracked` 分别为 4 和 2，`running_mean` 分别为
  `[0.14945, 0.145975]` 和 `[0.07, 0.0725]`。迁移后检查真实投影驱动的 LIF
  后接普通 BN，同时比较均值、方差、计数和梯度。
- **池化次序。** 脉冲依次为 `[1, 0]` 和 `[0, 1]`，衰减 0.5，池化窗口覆盖两项。
  MaxPool 的第二步输出均为 1。旧版先累积再取最大值得到 1，新版在下一个配对层
  累积池化结果，得到 1.5。换成 AvgPool 时两者均为 0.75。
  固定线性变换和固定 Dropout 掩码也可交换次序，逐步变化的掩码没有这个性质。

旧版的 39 项相关测试均通过，仍未检出上述问题。主线 `a5e56c43` 可复现梯度错位和 BN
重复更新。迁移前加入两步手算梯度与 SGD 更新的对照，覆盖时间常数相等的中间层。
以下命令在可编辑安装的环境中运行相关测试。

```bash
uv run --no-sync pytest -q \
  test/activation_based/test_online_learning.py \
  test/activation_based/test_neuron_sequence_dispatch.py \
  test/activation_based/test_model_families.py \
  test/activation_based/test_spikformer_model.py \
  test/activation_based/test_op_counter_aten_coverage.py \
  -k "test_online_learning or online_lif or ottt"
```

## 模型迁移

| 旧入口或用法 | 迁移方式 |
| --- | --- |
| `layer.OTTTSequential` | `nn.Sequential` 或原生 `nn.Module.forward`。删除沿途的列表判断和 `[0]` 解包 |
| `projection → neuron.OTTTLIFNode` | 合为 `layer.OTTTProjLIF(projection, ...)`，传入该目标神经元的参数 |
| 独立的 `OTTTLIFNode` | 改用 `SLTTLIFNode`，显式传入旧默认值 `decay_input=False, v_reset=None` |
| `GradwithTrace`、`ReplaceforGrad`、`SpikeTraceOp` | 移除。选中的权重层在本地处理反向，池化、归一化和随机层只调用一次 |
| `node.trace`、手工传入的可求导迹 | 新 `trace` 对应权重层输入，含义与形状都可能改变。不再提供外部迹输入及其梯度 |
| `store_v_seq=True` | 配对层沿用 `BaseNode` 的单步电压监控。也可用 [`AttributeMonitor`][monitor] 记录 `v` |
| 自定义神经元子类 | 只改发放行为的可沿用普通单步路径。依赖旧二元输出或自定义迹递推的必须单独迁移 |

新层不接受的旧设置须明确报错。对含分支、BN 或多输入求和的模型，由作者按
[主稿](online-learning.md)显式选定可配对的位置，禁止根据参数个数猜测。
训练时直接通过有效权重计算投影会绕过内部模块的 `forward`。配对层的输出是脉冲，
原有的电流监控和改变投影的钩子不能直接挂到配对层来保持原行为。
需要记录电压时，在配对层前向结束后读取 `v.detach().clone()`。监视器由调用方
关闭和清空，`reset_net` 不清它的记录。重计算时按逻辑步记录，避免重复采样。

## 训练循环

删除 `ottt_online_training`。SLTT、OTTT 和 DPET 由各层实现，可在同一网络混用。
调用方直接控制损失、时间权重和更新时机。固定图像无需扩展成时间序列，
不使用逐步输出时也无需堆叠它们。

- 旧的 `online=False` 对应序列开始前调用 `optimizer.zero_grad()`，末尾调用一次
  `optimizer.step()`。旧的 `online=True` 将这两个调用移入每一步。
- 两种方式都应逐步反传，随后[对整网断图][detach]，尤其是混用普通 LIF 时。
  独立序列间调用 `functional.reset_net(model)`。
- 对原来的 `[B, T, ...]` 输入和目标，在第 1 维取步。需要旧返回值时，累加
  `loss.detach()`，用 `torch.stack(outputs, dim=1)` 堆叠断图后的逐步输出。
  旧函数按步求和，求时间平均时由调用方将每步损失除以 `T`。

### FPTT 迁移

移除 `fptt_online_training_init_w_ra` 和 `fptt_online_training`。用
[`FPTTRegularizer`][training] 管理动态正则项，[训练循环](online-learning.md#fptt-动态正则化)
由调用方编写。在独立序列边界迁移。按优化器参数顺序保存、加载正则器状态，
包括平均值和上一辅助梯度。不要将主梯度、已裁剪或缩放的梯度用于 `update()`。
若需回退，恢复旧代码与原保存的平均参数。

验收时对照旧实现的参数、平均值、序列掩码和状态，检查不同序列长度、冻结、
未使用参数、队列、异常与检查点恢复。不同训练步数的结果分开报告。

## VGG 与检查点

保留 [`OTTTSpikingVGG` 及九个工厂][vgg] 的名称。省略 `spiking_neuron` 时使用
OTTT 配对，原来显式传 `neuron.OTTTLIFNode` 的调用改为省略。仅 `layer.OTTTProjLIF` 和 `layer.DPETProjLIF` 接收投影作为第一个参数。
显式提供普通神经元工厂时，
仍按原有顺序创建普通投影与该神经元。保留 WS、Scale、池化、Dropout 和两种分类头设置。

默认 OTTT 路径把每个卷积和紧随其后的 LIF 合为一层，包括第一个卷积。
完整分类头再合并两对隐藏层。最后的线性读出保持普通梯度。以下是预期的键名变化。

| 配置 | 旧键 | 迁移到 |
| --- | --- | --- |
| 所有默认配置 | `features.0.weight` | `features.0.projection.weight` |
| `ottt_spiking_vgg11_ws` 默认值 | `features.4.gain` | `features.3.projection.gain` |
| 轻量分类头 | `classifier.2.weight` | `classifier.2.weight` |
| 完整分类头 | `classifier.2.weight` | `classifier.2.projection.weight` |
| 完整分类头 | `classifier.6.bias` | `classifier.5.projection.bias` |
| 完整分类头 | `classifier.10.weight` | `classifier.8.weight` |

在 `features` 和 `classifier` 内分别计数。新索引等于旧索引减去其前面已经合并的
配对数。对被配对的投影，在参数名前插入 `projection.`，覆盖 `weight`、`bias`
及可选的 `gain`。不同深度和 Dropout 设置用实际旧模型拓扑确定，不能写死索引。

已用 `meta` 设备枚举九个旧工厂各两种配置（`drop_rate=0` 和 `0.25`）。
18 组模型共 634 个参数键，按此规则逐模型映射后均无键冲突。严格加载和输出对照还要覆盖非零脉冲。

1. 保留原始权重、模型配置和优化器状态，另存转换后的权重。只转换确认匹配的
   模型，检测键冲突、遗漏和形状不符。用 `strict=True` 加载并比较评估输出。
2. 优化器恢复前核对参数组、参数顺序和每个状态的归属。无法证明对应关系时，
   仅加载权重并明确重新初始化优化器。不要复用旧显式记忆元组或半条序列的迹。
3. 在序列边界切换。若需回退，恢复上一版本代码与原检查点。转换仅用于迁移，
   模型运行时不双读键名，不保留旧容器或别名。

## 实施顺序与验收

1. 以主线 `a5e56c43` 固定输入、初始参数、随机种子和优化器。已知错误只用于展示
   问题。验证相同时间常数下中间投影的手算更新，记录旧模型参数键和非零评估输出。
2. 原子替换 OTTT。同步修改神经元、权重层、训练函数、VGG、导出、测试和文档。
   单独移除旧输出会让模型在没有迹的情况下继续训练。
3. 在相同投影反向上引入 DPET。单独验证每样本衰减和批共享偏置迹，使用同一优化器
   在小数据集上验证三种方法，并在相同设备上比较耗时和内存。

| 检查 | 独立参照与通过条件 |
| --- | --- |
| 数值与时序 | [手算对照](online-learning-step.md#手算对照)、不同 `tau`、共享输入但目标电位不同的分支。逐步比对状态与梯度 |
| 投影反向 | 对当前输入求普通输入梯度，另用手算迹和同一个电流误差求参考权重梯度。覆盖 Linear 多位置、分组卷积、偏置、WS gain 与冻结权重 |
| 训练与状态 | 手动时间循环对照两种更新频率。前一步输入无梯度。检查跳过反传、固定权重下延迟反传、reset、评估、形状错误、显式与托管状态等价 |
| 状态副作用 | BN 两种 affine 与一次前向对照。固定种子比较 Dropout。用 `memopt.checkpoint_module` 重算后只提交一次状态 |
| 模型与工具 | 九个工厂、两类分类头、显式普通神经元、旧权重严格加载。复核首层梯度、WS 类型和严格 ATen 计数 |
| 文档与发布 | 旧导出与示例引用清除，迁移示例在目标版本可运行，保留历史 changelog。测试和文档通过后再合入对应阶段 |

在 [在线学习测试][tests] 中先用 CPU FP64 验证解析结果，再用 FP32 比较输出、电压、
迹、损失、逐步梯度和最终参数。断图检查只对当前步损失反传。显式调用后对比传入状态和
托管记忆，确认两者未被改写。CUDA 上复核 FP32 和可用的 FP16、BF16 autocast，
记录误差及阈值附近的脉冲分歧。没有实机结果时明确列出未验证的精度和设备。

[严格 ATen 计数][counters]通过仍可能遗漏依赖 `BaseNode` 或投影前向钩子的统计。
按[计数规范](op-counter.md)核对原有支持范围，比较评估时配对层与普通投影加 LIF 的计数。不能识别的操作要报告，不能静默少计。

## CIFAR-100 训练验证

[训练示例](../../spikingjelly/activation_based/examples/online_learning.py) 对三种规则
使用相同初始化、数据顺序和增强。VGG11 的八个卷积块均采用卷积、软重置 LIF、
BN 的顺序，读出为普通线性层。每批 128 张图像，六步复用相同输入及 Dropout 掩码。
各步反传 `0.95 CE + 0.05 MSE(logits, 1)`，在序列末更新一次。
特征层使用阈值 0.008 的自适应梯度裁剪，读出层不裁剪。SGD 动量 0.9，
初始学习率 0.1，以余弦调度训练 300 轮。

同一示例的 `--rule fptt` 使用普通软重置 LIF 和相同的逐步任务损失，每步先裁剪主梯度
再更新一次。每批六次主更新和五次辅助重放，训练态 BN 共更新十一次。记录的任务损失
不含正则项与辅助损失。该路径用于验证 FPTT，更新次数与前三种规则不同。

先核对三组初始参数和首批输入，再逐轮记录每步平均损失和测试集 top-1。
用六步分类分数之和预测类别。固定最终轮作为对照，单个种子仅验证训练链路。

## 时间与内存怎么比较

建议先固定以下三组负载。若显存不足，两边同步减小批量并记下实际值。

| 负载 | 单步输入 | 主要观测 |
| --- | --- | --- |
| 两个 512 维隐藏层和 10 类读出的全连接网络 | `[64, 512]` | 中间层的等价梯度、每步固定开销和整网更新 |
| 64 通道输入输出、3×3 卷积、步幅 1、填充 1 | `[16, 64, 32, 32]` | 卷积前向、输入梯度、核梯度与迹的占用 |
| `ottt_spiking_vggws(num_classes=10)` | `[16, 3, 32, 32]` | WS、池化、读出与完整训练循环 |

1. **隔离实现成本。** 对比旧版与新 OTTT 中间层，固定同一输入序列、时间常数、
   上游误差和投影参数。先确认两边梯度等价，再测 Linear 和 Conv2d 的前向加反向。
2. **评估完整迁移。** 再测小型全连接网络和 `ottt_spiking_vggws`，包括优化器、
   断图和重置。明确标注首尾层梯度规则已改变。DPET 另与相同拓扑和 BN 位置的
   SLTT、OTTT 比较，不能把换 BN 位置的影响算成学习规则的收益。
3. 固定设备、软件版本、dtype、批量、优化器与更新频率。建议 `T` 取 4、16、64，
   使用相同合成输入，预热 5 个序列后交替测量各 20 个序列。每个序列起点重置网络，
   GPU 在计时边界同步，每次测量前重置峰值统计。
   报告每步训练时间中位数与四分位距、每序列峰值分配字节及设备信息。
4. 分别测量直接丢弃逐步输出和堆叠全部输出的循环。迹的存储与
   `T` 无关。输出堆叠、监控历史及保留多个反向图都会随 `T` 增长。
   没有同条件实测前不承诺加速或显存降幅。

[training]: ../../spikingjelly/activation_based/learning/online_learning.py
[detach]: https://github.com/fangwei123456/spikingjelly/pull/754
[monitor]: ../../spikingjelly/activation_based/monitor.py
[vgg]: ../../spikingjelly/activation_based/model/spiking_vggws_ottt.py
[tests]: ../../test/activation_based/test_online_learning.py
[counters]: ../../test/activation_based/test_op_counter_aten_coverage.py
