---
id: online-learning
type: submodule-design
status: draft
title: 在线学习中的投影与神经元
parent: activation-based
references: [neuron, model, memopt, online-learning-step, online-learning-migration]
---

# 在线学习中的投影与神经元

[单步计算与状态](online-learning-step.md) · [迁移与验收](online-learning-migration.md) · [Issue #830](https://github.com/fangwei123456/spikingjelly/issues/830)

## 边界

资格迹近似**当前神经元状态对其输入权重的敏感度**。投影积累它实际收到的输入，
衰减由它直接驱动的神经元决定。每个配对层持有一份状态，层与层之间只传递普通张量。

```text
x ──▶ [ W¹ → LIF¹ ] ──▶ pool ──▶ [ W² → LIF² ] ──▶ Wout ──▶ loss
        e¹ ← x                     e² ← pool(s¹)
        φ¹ ← LIF¹                  φ² ← LIF²
```

例如第二层的迹为 $e_t^2=\operatorname{pool}(s_t^1)+\phi_t^2e_{t-1}^2$。
当前电流和传回池化层的梯度都走当前输入。首层也能积累实值输入。
无状态读出没有局部时间路径，保留普通梯度。

旧版由神经元积累自己的输出脉冲，再把迹交给下游。相邻 LIF 的衰减相同时，
这会掩盖中间层的错位。两步输入 1、0，三层标量权重均为 1，偏置为 0，
两层 LIF 的时间常数分别为 2、4。只反传第二步，用权重梯度除以偏置梯度
可读出各层权重梯度所用的输入。旧版得到 `(0, 0.5, 0.75)`，
按目标层衰减的 OTTT 得到 `(0.5, 0.75, 0)`。
旧容器还会在一次训练前向中执行两次 BatchNorm，见
[复现条件](online-learning-migration.md#旧版基线)。

## 按层选择规则

```python
from torch import nn
from spikingjelly.activation_based import layer, neuron

net = nn.Sequential(
    layer.OTTTProjLIF(nn.Linear(8, 4), tau=2.0),
    layer.DPETProjLIF(nn.Linear(4, 4), tau=4.0),
    nn.Linear(4, 2),
    neuron.SLTTLIFNode(decay_input=False, v_reset=None),
    nn.Linear(2, 1),
)
```

| 选择 | 单步计算 | 适用位置 |
| --- | --- | --- |
| SLTT | 普通投影、`neuron.SLTTLIFNode`，不分配迹 | 任意可做空间反传的组合，包括 Conv → BN → LIF |
| OTTT | `layer.OTTTProjLIF(projection, ...)`，固定衰减 | 直接驱动 LIF 的 Linear 和卷积 |
| DPET | `layer.DPETProjLIF(projection, ...)`，每样本、每层一个动态衰减 | 直接驱动软重置 LIF 的 Linear 和卷积 |

训练态 BN 的雅可比依赖当前批次的卷积输出，破坏了权重雅可比对输入的线性。
保留 Conv → BN → LIF 时可在该处用 SLTT。若模型本身允许，可显式选用
Conv → LIF → BN，或权重标准化投影。框架不移动 BN，不按注册顺序推断配对。
支持在各残差分支内配对后相加。多个电流先求和再驱动同一个神经元时，
不能将它们分别配对后相加来保持前向等价。

## 设计决策

- **构造时配对。** 一个投影实例和一个 LIF 对应一次状态转移。保留原参数对象，
  可在建模时选择哪些层分配迹。容器扫描不能区分共享参数的两次使用，也无法从
  注册顺序推断残差拓扑。外部传入衰减会把时序和断图责任分散到所有调用方。
- **只改变局部权重梯度。** 两种迹共享同一投影反向，支持偏置、分组卷积和
  权重标准化。OTTT 使用普通偏置梯度。DPET 采用论文附录的本地批共享偏置迹。
  单独抑制 BN 更新仍会重复采样随机层、执行投影和修改其他用户状态。
- **训练调度独立。** 模型决定每一处的资格迹，调用方决定在哪一步计算损失、
  反传和更新。论文基础设置逐步反传，参数在整个序列内固定，序列末更新一次。
  缺失的未来误差信号不会由局部迹恢复。LTD、膜电位正则、反传采样属于训练方案，
  不进入基础层。局部可塑性的调用接口保持原样。
- **一次迁移。** 旧输出协议、对应容器、模型组装、训练示例和导出一起切换，
  避免旧代码在缺少迹的情况下无声训练。迁移和回退都在序列边界进行。

### 与 MemoryModule 的接口

遵守[子树状态契约](activation-based.md#state-model)。三种算法仍由单层登记状态。
输入迹与投影输入同形，电压与投影输出同形。先投影，再把电流和完整状态元组
交给 `BaseNode` 初始化电压。单传 `(v,)` 会漏掉迹及附加状态。单独嵌套一个 LIF
会改变既有状态顺序，还要为 DPET 额外传出放电前电压，因此保留无状态动力学函数。

### FPTT 动态正则化

旧训练函数接管优化器和整段序列，用户很难在主更新前加入梯度裁剪，或在分布式
训练中控制反传。单个损失函数也拿不到更新后的权重。按
[Kag 与 Saligrama 的算法 2](https://proceedings.mlr.press/v139/kag21a/kag21a.pdf#page=5)
将两次反传之间的状态交给 `learning.FPTTRegularizer(optimizer, alpha)`。
它是与优化器参数顺序绑定的普通对象。网络重置不应清除跨序列的平均参数。

1. 初始化时按优化器顺序独立复制权重作为 $\bar W$。每段序列开始调用
   `start_sequence()` 将上一辅助梯度 $g$ 置零，保留平均参数。
2. 非末步在主前向前用 `snapshot(model)` 保存步前状态。主损失加
   `penalty()` 即 $\alpha\lVert W-\bar W-g/(2\alpha)\rVert^2/2$，
   全部元素求和。调用方反传、按需裁剪、更新参数、对整网断图。
3. 非末步清梯度后，在快照上下文内用新权重、同一输入和目标，仅对任务损失
   再反传。调用方负责清除旧梯度、同步和解除缩放。退出后调用 `update()`
   读取辅助梯度，更新 $\bar W\leftarrow(\bar W+W)/2-g/(2\alpha)$。
   冻结参数保留平均值，未用参数的梯度按零处理。末步只执行主更新。

重放使用步前状态的断图副本，复用主前向首次采样的序列掩码。辅助前向、损失
和反传都在临时绑定内执行，正常或异常退出均恢复主状态、队列对象与电压历史。
此保证不覆盖参数更新、BN 缓冲区、随机数和用户钩子。选用显式反传使普通 DDP
能够同步两次梯度。使用 `autograd.grad` 会绕过此路径。

## 归属与依赖

| 模块 | 责任 |
| --- | --- |
| [layer.online_learning](../../spikingjelly/activation_based/layer/online_learning.py) | 持有投影、输入迹、LIF 电压及衰减状态，执行投影反向 |
| [neuron.online_learning](../../spikingjelly/activation_based/neuron/online_learning.py) | 独立的单步 SLTT 神经元，无权重迹 |
| [functional.neuron](../../spikingjelly/activation_based/functional/neuron.py)、[surrogate](../../spikingjelly/activation_based/surrogate.py) | 无状态的充电、放电、重置和替代梯度 |
| [learning.online_learning](../../spikingjelly/activation_based/learning/online_learning.py) | FPTT 的动态正则、平均参数和重放快照 |
| [examples.online_learning](../../spikingjelly/activation_based/examples/online_learning.py) | CIFAR-100 的训练循环、反传、裁剪、参数更新和断点续训 |
| [model.spiking_vggws_ottt](../../spikingjelly/activation_based/model/spiking_vggws_ottt.py) | 配对位置、池化、缩放、Dropout 和读出 |

采用 *Dynamics-Projected Eligibility Traces for Online Training of Spiking Neural
Networks* 的软重置 LIF 推导与批量偏置近似。多状态神经元需要重新推导
局部状态对输入的响应，不能直接套用 LIF 的标量公式。
