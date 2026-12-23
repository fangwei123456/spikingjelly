---
id: online-learning
type: submodule-design
status: draft
title: 在线学习重构设计
parent: activation-based
references: [neuron, model, memopt, online-learning-step, online-learning-migration]
---

# 在线学习重构设计

[单步计算与状态](online-learning-step.md) · [迁移与验收](online-learning-migration.md)

[Issue #830][issue] 要求替换旧的二元输出协议，验证梯度和参数更新，比较耗时与内存，
并说明模型与训练代码如何迁移。基线为 `e845420644a9`。新类名和调用示例均为提案。

## 已确认的设计原则

**资格迹（eligibility trace）由目标神经元前的权重层维护。** 迹累积突触前的实际输入，
衰减取自该权重层直接驱动的突触后神经元。网络中只传递普通张量。

```text
x ──▶ [ W¹ → LIF¹ ] ──▶ pool ──▶ [ W² → LIF² ] ──▶ Wout ──▶ loss
        e¹ ← x                     e² ← pool(s¹)
        φ¹ ← LIF¹                  φ² ← LIF²
```

上标表示层号，下标表示时间。图中第二层的递推为

```math
e_t^2 = \operatorname{pool}(s_t^1) + \phi_t^2 e_{t-1}^2 .
```

迹和池化后的输入同形，衰减由第二层 LIF 决定。只有第二层的权重梯度使用这份迹。
前向电流和传回池化层的梯度仍走当前步。首层可以直接累积实值输入。
末端 `Wout` 只做无状态读出时，用普通线性层即可。

## 为什么旧实现不容易暴露问题

[旧神经元][node]用自己的时间常数累积输出脉冲。
[旧容器][container]把这份迹送给下一层。直接相连且衰减相同的两个 LIF 会让中间层
恰好拿到相同数值。首层拿不到迹，无状态读出却收到了迹。
在 DPET（Dynamics-Projected Eligibility Traces）中，即使 `tau` 相同，
不同的膜电位也可能让两层的衰减不同。

下面的两步实验令三个线性层的权重都为 1、偏置都为 0，去掉图中的池化。
设 `τ¹ = 2`、`τ² = 4`，连续输入 1 和 0。下表比较第二步计算各层权重梯度时所用的输入。

| 权重 | 旧版实测 | 按本层规则推导 | 原因 |
| --- | ---: | ---: | --- |
| `W¹` | 0 | 0.5 | 第一层累积原始输入，衰减为 1 − 1/2 |
| `W²` | 0.5 | 0.75 | 第二层接收第一层的脉冲，衰减为 1 − 1/4 |
| `Wout` | 0.75 | 0 | 读出只接收第二步的脉冲 |

此外，旧容器按模块有无参数决定如何分别执行 spike 和 trace。
`torch.no_grad()` 仍允许修改 buffer。[PR #828][bn] 记录的 BatchNorm 问题已在本地复现。
训练两步，`affine=True` 和 `False` 的计数器都推进了四次。
[复现条件与对照组](online-learning-migration.md#旧版基线)列出了如何区分梯度错位和状态重复更新。

## 请优先评审的四个选择

| 决策 | 建议 | 主要代价 |
| --- | --- | --- |
| D1 组网 | 在构造时把权重层和目标 LIF 配对，OTTT 与 DPET 各提供一个入口 | 每个配对只表达一个投影直接驱动一个 LIF |
| D2 梯度 | OTTT 保留普通偏置梯度。DPET 用每样本衰减和批内共享的标量偏置迹 | 偏置多一层近似，结果依赖本地批次组成 |
| D3 支持范围 | 先支持 Linear、Conv2d 和权重标准化（WS）变体 | DPET 首版限定软重置、输入不衰减和 Sigmoid |
| D4 迁移 | 在一个次版本中同时迁移模型与训练代码，显式转换 VGG 权重 | 部分层索引、参数键和监控方式会变 |

另请核对[监控迁移](online-learning-migration.md#模型迁移)。建议新层用现有监视器
替代 `store_v_seq`，训练时挂在原投影上的前向钩子也需重新评估。

## 调用方看到什么

只在需要迹的位置换层。网络仍可用 `nn.Sequential` 或普通 `nn.Module`。
以下示意同时包含两种规则，最后一层是普通读出。

```python
from torch import nn
from spikingjelly.activation_based import layer

net = nn.Sequential(
    layer.OTTTLIF(nn.Linear(8, 4), tau=2.0),
    layer.DPETLIF(nn.Linear(4, 2), tau=4.0),
    nn.Linear(2, 1),
)
```

两个入口都接收已有投影实例作为第一个参数，保留参数对象，返回单步脉冲。
`net[0].projection.weight` 访问第一层权重，`net[0].v` 读取重置后电压。
每个入口只配置一次 `tau`。训练函数、相邻模块和损失函数都不传递迹。

| 场景 | 建议写法 |
| --- | --- |
| SLTT | 保留普通投影和 `neuron.SLTTLIFNode`，不分配迹 |
| 选中卷积 | `layer.DPETLIF(conv) → BatchNorm2d → pool`，或使用 WS 卷积 |
| 保持现有训练态 BN 位置 | `Conv → BN → SLTTLIFNode`，该段继续用 SLTT |
| 残差分支 | 可在各分支内部配对，再让普通张量相加。若两路电流先相加再进入一个 LIF，首版不自动拆分 |
| 无权重的串联神经元 | 只推进各自的膜电位，没有对应权重的那一层无需迹 |

`Conv → BN → LIF` 的训练态 BN 雅可比依赖当前卷积输出，无法直接把历史输入
合并成一份迹。移动 BN 会改变模型前向，必须由建模者显式选择。
模型构造器不会推断相邻关系或自动重排网络。

## 职责与依赖

| 模块 | 职责 |
| --- | --- |
| [layer.online_learning][container] | 持有投影、管理该投影的迹和配对 LIF 的时序状态，用同一条投影反向规则 |
| [functional.neuron][functional]、[surrogate][surrogate] | 提供无状态的充电、发放、重置和替代梯度计算 |
| [neuron.online_learning][node] | 保留可独立使用的 SLTT 神经元，独立神经元不产生权重迹 |
| [learning.online_learning][training] | 沿时间维调用模型、计算损失、反传、断图和调度优化器 |
| [model.spiking_vggws_ottt][vgg] | 明确哪些权重和神经元配对，保留池化、缩放、Dropout 和读出的位置 |

沿用[激活驱动模块的依赖方向](activation-based.md)。拟由 `layer` 直接复用 `surrogate`
的导数实现，落地时补记这条依赖。`layer` 不导入 `learning` 或 `_ops`，
训练函数不扫描网络选择梯度规则。

## 其他方案及本次范围

- **只禁止 BN 第二次写入**能修复计数器，仍会重复执行投影、随机层和用户自定义状态更新。
- **由容器扫描相邻模块**可以少改顺序模型，但参数数量无法说明某层的梯度规则，
  残差与共享参数也无法靠注册顺序判定。
- **让用户显式传入每条边的衰减**可以表达多输入神经元，调用方却必须保证读取时机和
  每条边的更新次数。首版将这个顺序约束留在配对层内。

建议先完成 #830 的 OTTT 替换和验证，再复用同一投影反向接入 DPET。
本次不改 FPTT、局部可塑性或优化器，也不引入 LTD、膜电位正则、反传采样和融合内核。
这些机制可独立评估，不影响本次迹的归属。

[issue]: https://github.com/fangwei123456/spikingjelly/issues/830
[bn]: https://github.com/fangwei123456/spikingjelly/pull/828#issuecomment-7063156809
[node]: ../../spikingjelly/activation_based/neuron/online_learning.py
[container]: ../../spikingjelly/activation_based/layer/online_learning.py
[functional]: ../../spikingjelly/activation_based/functional/neuron.py
[surrogate]: ../../spikingjelly/activation_based/surrogate.py
[training]: ../../spikingjelly/activation_based/learning/online_learning.py
[vgg]: ../../spikingjelly/activation_based/model/spiking_vggws_ottt.py
