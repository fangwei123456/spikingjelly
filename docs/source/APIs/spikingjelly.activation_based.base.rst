spikingjelly.activation_based.base module
==================================================

局部状态和整网状态 | Local and network state
------------------------------------------------

一个 ``MemoryModule`` 可以包含其他 ``MemoryModule``。例如，下面的循环容器
保存上一步的输出 ``y``，里面的 IF 神经元保存膜电位 ``v``。

* 调用 ``net(x)`` 时，容器和神经元各自更新自己的状态。
* 调用 ``net.functional_forward((x,), states)`` 时，两个状态都由调用方传入。
  函数返回输出和新状态，容器与神经元中保存的值不变。

A ``MemoryModule`` can contain other memory modules. In the example below,
the recurrent container stores the previous output ``y`` and the IF neuron
stores its voltage ``v``.

* With ``net(x)``, the container and neuron each update their own state.
* With ``net.functional_forward((x,), states)``, the caller supplies both
  states. The call returns outputs and new states without changing the values
  stored in the container or neuron.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import base, layer, neuron

   net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), torch.add)
   step = net.functional_forward
   initial = tuple(base.extract_memories(net))
   assert initial == (None, 0.0)  # y, sub_module.v
   x = torch.tensor([[0.625]])
   (first,), state = step((x,), initial)
   (replayed,), _ = step((x,), initial)
   (second,), _ = step((x,), state)
   assert first.item() == replayed.item() == 0
   assert second.item() == 1
   assert tuple(base.extract_memories(net)) == initial

两次从 ``initial`` 开始计算，输出都是 0。第一步返回的 ``state`` 中，膜电位为
0.625。第二步沿用这个状态，再加上 0.625 就超过了阈值 1，因此神经元发放脉冲。
整个过程中，``net.sub_module.v`` 一直是初始值 0。

Both calls from ``initial`` return zero. The voltage in ``state`` is
0.625. Adding another 0.625 crosses the threshold of 1, so the neuron
fires. The voltage stored in ``net.sub_module.v`` stays at zero throughout.

``net.memories()`` 只列出容器自己的 ``y``。要取得显式调用的全部状态，
使用 ``tuple(base.extract_memories(net))``。先列出当前模块按注册顺序保存的
状态，再按子模块的注册顺序深度优先遍历。每个队列占一项。
用 ``base.named_memories(net)`` 可以查看每一项的名称。

同样，``net.reset()`` 和 ``net.detach()`` 只作用于 ``y``。要同时重置或分离
膜电位，请用 ``functional.reset_net(net)`` 或 ``functional.detach_net(net)``。

``net.memories()`` yields only the container's own ``y``. To get all states for
the explicit call, use ``tuple(base.extract_memories(net))``. Each module's own
states come first in registration order, followed by its children in depth-first
registration order. Each queue occupies one entry. Inspect the names with
``base.named_memories(net)``.

Likewise, ``net.reset()`` and ``net.detach()`` affect only ``y``. Use
``functional.reset_net(net)`` or ``functional.detach_net(net)`` to include the
neuron's voltage.

构建复合模块 | Building a composite module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

每个模块用 ``register_memory`` 注册自己的状态。实现 ``functional_forward``
时，把每个子模块需要的状态传给它，再按原顺序返回更新后的状态。准备本模块的
初态时，保留子模块的状态。自定义计算不得原地修改传入的队列或张量。

可以共享参数，但同一个有状态实例只能注册在一条路径下。构建网络后，保持状态
的路径、名称和顺序固定。若结构变化影响了状态顺序或数量，请重新构造相关容器。
若旧快照缺少子层状态，请重置整网后重新提取。

Each module registers its own states with ``register_memory``. In an explicit
transition, pass each child its states and return the updated values in the
original order. Leave child states intact when preparing local states.
Custom transitions must leave supplied queues and tensors unchanged.

Parameters can be shared. Register each stateful instance under a single path.
Keep state paths, names and order fixed after construction. Rebuild affected
containers if a structural change alters the state layout. If an old snapshot
omits child states, reset the network and extract fresh states.

保留前向钩子 | Running forward hooks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

如果需要执行普通 ``forward`` 和前向钩子，请在模块外部使用
:func:`~spikingjelly.activation_based.base.to_functional_forward`。
它在调用结束或抛出异常时恢复已注册的状态和 ``v_seq`` 等内置神经元轨迹。
随机数、训练缓冲区和钩子的其他副作用不会回滚。改变模块结构后需重新转换。

To run ordinary ``forward`` methods and hooks, wrap the network with
:func:`~spikingjelly.activation_based.base.to_functional_forward`.
It restores registered states and built-in traces such as ``v_seq`` on
return or exception. Random draws, training buffer updates and other hook effects
persist. Convert the network again after structural changes.

步进模式 | Step modes
-----------------------

在下面的例子中，``net`` 使用 ``StepModule`` 默认的 ``step_mode`` 属性。
直接写 ``net.step_mode = "m"`` 只会切换 ``net`` 本身的模式，
不会读取 ``set_step_mode_visits_children``，也不会访问子模块。

调用 ``functional.set_step_mode(net, "m")`` 时，函数先设置当前模块的模式
（如果有 ``step_mode`` 属性），再决定是否访问子模块。
默认情况下，``set_step_mode_visits_children`` 为 ``True``，函数会继续访问子模块。
若某一层将它设为 ``False``，函数会跳过这一层的子模块，继续访问其他分支。

In the example below, ``net`` inherits the default ``step_mode`` setter from
``StepModule``. Assigning ``net.step_mode = "m"`` changes only ``net``.
The setter never reads ``set_step_mode_visits_children`` or visits children.

Calling ``functional.set_step_mode(net, "m")`` sets each module's ``step_mode``
if present, then checks whether to visit its children.
By default, ``set_step_mode_visits_children`` is ``True`` and the function
visits the children. If a layer sets it to ``False``, the function skips
that layer's children and continues with other branches.

.. code-block:: python

   import torch
   from torch import nn
   from spikingjelly.activation_based import base, functional, layer, neuron

   class Block(nn.Sequential, base.StepModule):
       pass

   cell = neuron.IFNode()
   loop = layer.ElementWiseRecurrentContainer(cell, torch.add)
   net = Block(neuron.IFNode(), loop)

   assert net.set_step_mode_visits_children is True
   net.step_mode = "m"
   assert (net.step_mode, net[0].step_mode, loop.step_mode) == ("m", "s", "s")

   functional.set_step_mode(net, "m")
   assert (net.step_mode, net[0].step_mode, loop.step_mode) == ("m", "m", "m")
   assert loop.set_step_mode_visits_children is False
   assert cell.step_mode == "s"

``loop`` 一次接收整段序列，再逐步调用 ``cell``。因此，``loop`` 使用多步模式，
``cell`` 仍使用单步模式。调用 ``functional.reset_net(net)`` 时，
``loop`` 的反馈和 ``cell`` 的膜电位都会重置。

``loop`` takes the whole sequence and calls ``cell`` once per step.
That is why ``loop`` runs in multi-step mode while ``cell`` stays in
single-step mode. Calling ``functional.reset_net(net)`` still resets
both the feedback in ``loop`` and the voltage in ``cell``.

子类可以重写 ``step_mode`` 的赋值逻辑。例如，直接设置
``lava_exchange.BlockContainer`` 的模式时，它也会给实现了 ``StepModule``
的突触和神经元设置相同的模式。

Subclasses can override the ``step_mode`` setter. For example, assigning
the mode of a ``lava_exchange.BlockContainer`` also sets the mode of its
synapse and neuron if they implement ``StepModule``.

张量队列 | Tensor queues
---------------------------

使用 :class:`~spikingjelly.activation_based.base.TensorQueue` 保存按时间排序的张量。
若首次前向时才写入历史，请注册空队列并检查队列是否为空。用 ``None`` 注册的
状态可以延迟初始化为张量，但不能变成队列。
分离状态后，原张量仍可参与反向传播。提取的队列列表与模块共享张量，增删列表元素
不会改变模块状态。

Use :class:`~spikingjelly.activation_based.base.TensorQueue` for a history of tensors
in time order. To start recording on the first forward pass, register an empty
queue and check whether it is empty. A memory registered with ``None`` can
later hold a tensor but cannot become a queue.
Detaching the module leaves the original tensors available for
backpropagation. Extracted lists share the tensors, but list edits leave the
module's queue unchanged.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import base

   class History(base.MemoryModule):
       def __init__(self):
           super().__init__()
           self.register_memory("history", base.TensorQueue())

       def single_step_functional_forward(self, inputs, states, **kwargs):
           (history,) = states
           return inputs, ([*history, inputs[0]],)

   module = History()
   x = torch.ones(2, requires_grad=True)
   module(x)
   saved = base.extract_memories(module)
   module.detach()
   assert x.requires_grad and not module.history[0].requires_grad
   saved[0].clear()
   assert len(module.history) == 1
   module.reset()
   assert not module.history
   base.load_memories(module, [[x]])
   assert module.history[0] is x

接口参考 | API reference
---------------------------

.. automodule:: spikingjelly.activation_based.base
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr
