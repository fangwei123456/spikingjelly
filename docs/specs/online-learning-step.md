---
id: online-learning-step
type: submodule-design
status: draft
title: 在线学习的单步计算与状态
parent: online-learning
references: [neuron, memopt, op-counter]
---

# 单步计算与状态

[返回评审主稿](online-learning.md) · [迁移与验收](online-learning-migration.md)

本页给出单步层的公开契约和独立数值对照。

## 入口与支持范围

`layer.OTTTLIF` 和 `layer.DPETLIF` 都接受一个现有投影 `projection`，
其他参数为关键字参数。`forward(x)` 在训练和评估时都只返回一个脉冲张量。

| 参数 | OTTT | DPET |
| --- | --- | --- |
| `tau` | 默认 `2.0`，大于 1，单位为时间步 | 同左 |
| `v_threshold` | 默认 `1.0`，正值 | 同左 |
| `decay_input` | 默认 `False`，保留旧 LIF 的两种充电方式 | 固定为 `False` |
| `v_reset` | 默认 `None` 代表软重置，浮点数代表硬重置电位 | 固定为软重置 |
| `surrogate_function` | 默认 `Sigmoid()`，支持原单步脉冲替代函数 | 仅脉冲模式 Sigmoid，默认 `alpha=4.0` |
| `detach_reset` | 默认 `True`，仅影响本步重置分支的梯度 | 重置导数进入衰减公式，不提供此开关 |

两者支持 `store_v_seq`，默认关闭。固定动力学项不作为可调参数。
只支持单步 `s`，含输入批维 `N`。Linear 的中间维可以是位置维，
每次调用只推进一个时间步。时间序列由外层循环切片。

| 投影 | 输入与权重迹形状 | 电流、电压、脉冲形状 |
| --- | --- | --- |
| Linear、WSLinear | `[N, ..., D_in]` | `[N, ..., D_out]` |
| Conv1d/2d/3d、WSConv2d | `[N, C_in, *spatial]` | `[N, C_out, *out_spatial]` |

普通投影可来自 `torch.nn` 或 `activation_based.layer`，WS 变体来自后者。
卷积沿用原有步幅、整数或整数元组填充、膨胀率和分组，只接收 `padding_mode="zeros"`。
两类投影均可无偏置。复合模块和未知的自定义前向不能保证权重雅可比对输入线性，
构造时以 `TypeError` 拒绝。已知类型的不支持配置报 `ValueError`，指出参数及取值。
`StepModule` 投影必须处于单步模式。

## 一步内的顺序

固定第 $\ell$ 层，下文省去层号。$x_t$ 是经过前方池化、归一化或 Dropout 后，
实际送入本层权重的张量。$I_t$ 是本层输出电流，$h_t$ 是放电前的电位，
$v_t$ 是重置后的电位。记 $\lambda=1-1/\tau$，阈值为 $\theta$。

### 1. 用上一步留下的系数计算本步迹

```math
e_t = x_t + \phi_t e_{t-1}, \qquad e_0=0 .
```

更新迹时断开梯度。第 1 步直接得到 $e_1=x_1$。即使首步数值相同，也要保证后续
修改输入时不会改写已保存的迹。

| 规则 | 第 $t$ 步的系数 | 偏置处理 |
| --- | --- | --- |
| SLTT | 0，直接用当前输入，不分配迹 | 普通梯度 |
| OTTT | 本层 LIF 的固定 $\lambda$，按 `tau` 计算 | 普通梯度 |
| DPET | 上一步放电前电位给出的每样本系数 $\phi_t$ | 有偏置时使用标量 $F_t$ |

DPET 的权重迹按样本更新。偏置在本地批次内共享一个标量迹，采用论文中的近似。

```math
F_t=1+\left(\frac{1}{N}\sum_{i=1}^N \phi_{t,i}\right) F_{t-1},
\qquad F_0=0 .
```

因此 $F_1=1$。偏置迹与权重迹在投影前使用同一份上一步留下的 `phi_next`，
两者先计算为当前步的局部张量，一同交给投影反向。此时不写入模块记忆。
这里对系数取批均值，不能把同一个均值用于权重迹。
若切分批次，标量近似可能改变。首版不引入额外的跨设备归约。

### 2. 只在当前输入上执行一次投影

记 $W_{\mathrm{eff}}$ 为前向实际使用的权重。普通层直接用 `weight`，
WS 层在自定义反向算子外调用一次 [`get_weight()`][ws]。
投影用 $x_t$ 计算 $I_t$，迹只在反向时起作用。

OTTT 复用 [`functional.lif_step`][lif]。硬重置时仍用固定衰减作近似。
`detach_reset` 只在损失直接读取当前重置后电压时影响梯度，
仅用脉冲计算的损失不经过本步重置。
若 `decay_input=True`，充电方程对电流的缩放已包含在电流梯度中，
迹和权重梯度无需再除一次 `tau`。

DPET 和普通 LIF 共享 `functional.neuron` 中的默认内核分发。DPET 直接使用内核
已算出的放电前电压，Torch 参考路径也从同一次单步转移取得该值。
它只用于计算下一步的衰减，不额外保存电压历史。不能从舍入后的重置电压反推，
也不能在低精度张量上另外充电。CUDA 默认半精度内核先以 FP32 计算和判阈，
再将返回的末电压转换为初态类型，低精度下的提前舍入会改变脉冲。
初始电位为零，软重置时有

```math
h_t=\lambda v_{t-1}+I_t,\qquad
s_t=\mathbf{1}[h_t\geq\theta],\qquad
v_t=h_t-\theta s_t .
```

### 3. 用本步的充电结果准备下一步

DPET 在训练时从 $h_t$ 计算系数。$g'$ 复用本步发放所用的[替代梯度][sg]和
同一个 `alpha`。软重置把发放前电位减去阈值乘脉冲，对 $h_t$ 求导便得到括号内的项。

```math
\phi_{t+1,i}=\lambda\left[
  1-\theta\frac{1}{M}\sum_{j=1}^{M}g'(h_{t,i,j}-\theta)
\right].
```

$M$ 为单个样本的输出元素数，包含位置与通道。结果是 `[N]`，乘权重迹时沿输入的非批维
广播。只保留归约后的系数，系数不参与求导，也不额外截断取值。
若把 $\phi_{t+1}$ 用于 $e_t$，当前步的发放会错误地影响当前步的迹。

### 4. 只替换计算权重梯度所用的输入

令 $\delta_t=\partial L_t/\partial I_t$，其中已包含损失的归约、替代梯度和充电缩放。
将 Linear 的批维和位置维合并为行，则

```math
\nabla_{x_t} L_t=\delta_t W_{\mathrm{eff}},\qquad
\widehat{\nabla}_{W_{\mathrm{eff}}} L_t=\delta_t^\top e_t,\qquad
\widehat{\nabla}_{b} L_t=c_t\sum_r\delta_{t,r}.
```

$r$ 遍历所有行。DPET 的 $c_t=F_t$，其他规则为 1。损失已经取均值时不再除以批量。
对卷积，输入梯度使用当前有效卷积核，核梯度用 $e_t$ 代替原输入做相同几何参数的
互相关。偏置按批和空间维求和，保留输出通道。

把自定义 `torch.autograd.Function` 限定在投影。它接收当前输入、有效权重、
可选偏置、断图的迹和必要的卷积参数，返回电流。反向使用前向时的有效权重、
本步迹以及 DPET 有偏置时的 $F_t$。
反向不读取模块后来更新的状态，不给迹或系数返回梯度，也不直接修改 `.grad`。
由 autograd 沿 WS 计算图把有效权重梯度传回原始 `weight` 和可学习的 `gain`。
即使投影被冻结，输入仍可能需要梯度。

## 手算对照

取两个样本，一个输出单元，$W=[1,0]$，偏置为 0，$\tau=2$，$\theta=1$，
Sigmoid 的 $\alpha=4$。首步输入为二阶单位矩阵，第二步输入全零，参数不更新。

| 量 | 样本 1 | 样本 2 |
| --- | ---: | ---: |
| 第一步充电后 $h_1$ | 1 | 0 |
| 第一步发放 $s_1$ | 1 | 0 |
| 第一步重置后 $v_1$ | 0 | 0 |
| $g'(h_1-\theta)$ | 1 | 0.070651 |
| 第二步 DPET 系数 $\phi_2$ | 0 | 0.464675 |
| 第二步权重迹 $e_2$ | `[0, 0]` | `[0, 0.464675]` |

通过公开接口验证时，三组都用软重置、`decay_input=False` 和相同替代函数。
让第二步输入可求导，只对第二步的两项输出脉冲构造损失

```math
L_2 = \frac{2s_{2,1}-s_{2,2}}{g'(-1)},\qquad
g'(-1)=\frac{4\exp(4)}{(1+\exp(4))^2}.
```

两项放电前电位都为零，损失数值也为零。替代梯度使电流梯度为 `[[2], [-1]]`。
因此只需检查第二步输入、权重和偏置的梯度，无需从配对层额外返回电流。

| 规则 | 输入梯度 | 权重梯度 | 偏置梯度 |
| --- | --- | --- | ---: |
| SLTT | `[[2, 0], [-1, 0]]` | `[0, 0]` | 1 |
| OTTT | 同上 | `[1, -0.5]` | 1 |
| DPET | 同上 | `[0, -0.464675]` | 1.232337 |

这里用连续实值计算替代导数，前向仍按阈值比较。
若错误地读取 $v_1$，两个样本的系数会变得相同。
若把偏置的批均值用于权重迹，第一列梯度也会错误地变成非零。

## 状态的唯一写入点

配对层通过 `neuron.BaseNode` 复用 [`base.MemoryModule`][base] 的状态提交和单步电压监控。`projection`
子模块只保存原有参数。目标 LIF 在同一单步转移中计算，电压只存一份。
即使投影本身实现了 `StepModule`，时间仍由配对层单独推进，这是单步叶规则的例外。
外围网络、分支和残差块保持普通 `nn.Module`。

`SLTTLIFNode`、`OTTTLIF` 和 `DPETLIF` 都是时间状态叶子。构造时检查全部已注册后代，
包括穿过普通容器的路径。投影和替代函数不能含有 `MemoryModule`，否则局部显式调用
可能隐式推进子状态。同一投影的参数可以共享，每个调用位置用独立的状态叶子。
需要独立状态的计算由外层网络组合，例如将 Dropout 与配对层并列。
构造后应保持子模块拓扑不变，单步执行不重复遍历子树。
配对层包含有参数的投影，不能作为裸 `LIFNode` 交给导出器，否则可能丢弃权重。

| 注册状态，按顺序 | 何时存在 | 重置值 | 写入内容 |
| --- | --- | --- | --- |
| `v` | 两个入口 | 软重置为 0，硬重置为 `v_reset` | 当前重置后电位 |
| `trace` | 两个入口 | `None` | 本步输入迹 $e_t$ |
| `phi_next` | DPET | `None` | 下一步的每样本系数 |
| `bias_trace` | 有偏置的 DPET | `None` | 本步标量 $F_t$ |

- **初始化与形状。** 迹按输入形状初始化，电压等投影输出后再按电流形状初始化。
  训练和评估都校验已初始化的状态，形状不符报 `ValueError`，即使张量可以广播。
  DPET 的输入迹、衰减和可选偏置迹须同时为 `None` 或同时为张量。
  输入迹跟随输入的设备和浮点类型，电压跟随电流。半精度系数归约使用 FP32，
  FP64 参考保留 FP64。自动混合精度需按[验收页](online-learning-migration.md)单独验证。
- **训练。** 读取上一步电压时截断时间梯度，当前步的空间梯度照常计算。
  迹和系数始终断图。即使处于 `no_grad` 或跳过某步反传，训练前向仍推进状态。
  不用 `.data` 或原地更新覆盖旧迹。权重共享时每个调用位置要有自己的状态。
  替代函数按 SpikingJelly 和论文的阈值约定在相等时发放。符号为严格大于的研究脚本
  在阈值处会有差异。
- **评估。** 只执行普通投影、发放和电压更新，不创建、不更新训练迹。
  延续 SLTT 的硬阈值 Torch 参考路径。CUDA 半精度下的舍入位置与训练内核可能不同，
  因此按训练和评估分别对齐三种规则。
  `eval()` 本身不清理历史。进入新序列、切换独立训练与评估流、改变批次形状或
  重排样本前，由调用方 `functional.reset_net`。`detach_net` 只断图，保留数值。
- **显式状态。** 局部 `functional_forward` 和 `single_step_functional_forward`
  均要求状态数量与当前层的实际登记数一致。
  缺项或多项在执行前报 `ValueError`，用户追加登记的状态按原顺序透传。
  整网 `base.to_functional_forward` 的形式为
  `((x,), states) → ((spike,), next_states)`。输入状态和托管记忆不变。
  托管调用只在转移成功后提交全部新状态。显式状态由调用方持有，`reset_net`
  不会清除外部变量。设置 `step_mode="m"` 或直接调用 `multi_step_forward`、
  `multi_step_functional_forward` 都应报 `ValueError`。
- **监控。** 开启 `store_v_seq` 时，托管调用追加重置后电压，叶子的局部显式调用
  不记录历史。保留轨迹需额外存储，且逐步拼接的总复制量随序列长度二次增长。
  `v_seq` 与前向钩子不属于登记状态。当前整网显式调用和 checkpoint 的快捷路径
  可能跳过钩子，走普通前向的路径又可能追加历史。重放时从返回状态读取电压，
  会改变输出的运算应写进网络的 `forward`。
- **重计算。** [`memopt.checkpoint_module`][checkpoint] 可以重新执行计算，
  每个逻辑时间步只能提交一次记忆和 BN buffer。延迟反向要求权重未被优化器改写，
  每个未释放的图都要保留自己的迹。任意用户 checkpoint 包装不自动获得此保证。

[ws]: ../../spikingjelly/activation_based/layer/stateless_wrapper.py
[lif]: ../../spikingjelly/activation_based/functional/neuron.py
[sg]: ../../spikingjelly/activation_based/surrogate.py
[base]: ../../spikingjelly/activation_based/base.py
[checkpoint]: ../../spikingjelly/activation_based/memopt/checkpointing.py
