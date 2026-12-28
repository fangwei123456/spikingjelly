spikingjelly.activation_based.base module
==================================================

局部状态和整网状态 | Local and network state
------------------------------------------------

``MemoryModule`` 可以嵌套。``register_memory``、``reset`` 和 ``detach`` 只处理本层。
对整棵子树使用 ``functional.reset_net`` 和 ``functional.detach_net``。
``module.functional_forward(inputs, states)`` 使用整棵子树的扁平状态元组，不改变
已登记的状态。顺序是本层登记顺序，随后按子模块登记顺序深度优先遍历。
每个队列占一项。自定义转移应返回新队列，避免原地修改输入。
不要把同一个有状态实例登记在两条路径上，参数可以共享。

A ``MemoryModule`` can contain other memory modules. ``register_memory``,
``reset`` and ``detach`` act locally. Use ``functional.reset_net`` and
``functional.detach_net`` for the whole tree. The native transition
``module.functional_forward(inputs, states)`` takes a flat tuple for the entire
subtree and leaves registered memories unchanged. Local slots come first in
registration order, followed by the children in depth-first registration order.
A queue occupies one slot. Return a new history instead of mutating a supplied
queue in place. Give each state owner one path. Parameters can be shared.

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

两次传入 ``initial`` 都得到 0。传入第一步返回的 ``state`` 时，
传入的膜电位是 0.625，再加上本步的 0.625 就超过了阈值 1，因此神经元发放脉冲。
整个过程中，``net.sub_module.v`` 一直是初始值 0。

Both calls from ``initial`` return zero. The voltage in ``state`` is
0.625. Adding another 0.625 crosses the threshold of 1, so the neuron
fires. The voltage stored in ``net.sub_module.v`` stays at zero throughout.

构建网络后，请保持状态的路径、名称和顺序固定。若旧快照缺少子层状态，请重置整网后
重新提取。结构变化影响状态布局时，重新构造相关容器。自定义复合模块需要显式
实现子层间的状态传递，初始化本层状态时原样保留子层状态。

Keep state paths, names and order fixed after assembly. If an old snapshot
omits child states, reset the network and extract fresh states. Rebuild
affected containers after changing the layout. In a custom composite,
pass each child its own states and leave them intact when preparing local
states.

如果需要执行普通 ``forward`` 和前向钩子，请在模块外部使用
:func:`~spikingjelly.activation_based.base.to_functional_forward`。
它在调用结束或抛出异常时恢复已登记的状态和内置神经元轨迹。
随机数、训练缓冲区和钩子的其他副作用不会回滚。改变模块结构后需重新转换。

To run ordinary ``forward`` methods and hooks, wrap the network with
:func:`~spikingjelly.activation_based.base.to_functional_forward`.
It restores registered states and built-in neuron traces on return or
exception. Random draws, training buffer updates and other hook effects
persist. Convert the network again after structural changes.

步进模式 | Step modes
-----------------------

只切换一个模块时，直接写 ``net.step_mode = "m"``。即使
``net.propagate_step_mode`` 为 ``True``，这行代码也不会改变子模块的模式。

要把同一模式应用到整个网络，请调用 ``functional.set_step_mode(net, "m")``。
这个函数每到一个模块，先设置该模块的 ``step_mode``（如果有），
再看它的 ``propagate_step_mode``。默认情况下，函数会继续访问子模块。
若该属性为 ``False``，函数保留子模块原有的模式，继续访问其他分支。

To switch just one module, write ``net.step_mode = "m"``. Its children
keep their modes even when ``net.propagate_step_mode`` is ``True``.

To configure a network, call ``functional.set_step_mode(net, "m")``.
The function visits each module and sets its ``step_mode`` if present.
It then checks the module's ``propagate_step_mode`` flag. By default it
continues to the children. With ``False``, it skips the children and
continues with other branches.

.. code-block:: python

   import torch
   from torch import nn
   from spikingjelly.activation_based import base, functional, layer, neuron

   class Block(nn.Sequential, base.StepModule):
       pass

   cell = neuron.IFNode()
   loop = layer.ElementWiseRecurrentContainer(cell, torch.add)
   net = Block(neuron.IFNode(), loop)

   assert net.propagate_step_mode is True
   net.step_mode = "m"
   assert (net.step_mode, net[0].step_mode, loop.step_mode) == ("m", "s", "s")

   functional.set_step_mode(net, "m")
   assert (net.step_mode, net[0].step_mode, loop.step_mode) == ("m", "m", "m")
   assert loop.propagate_step_mode is False
   assert cell.step_mode == "s"

``loop`` 一次接收整段序列，再逐步调用 ``cell``。因此，``loop`` 使用多步模式，
``cell`` 仍使用单步模式。调用 ``functional.reset_net(net)`` 时，
``loop`` 的反馈和 ``cell`` 的膜电位都会重置。

``loop`` takes the whole sequence and calls ``cell`` once per step.
That is why ``loop`` runs in multi-step mode while ``cell`` stays in
single-step mode. Calling ``functional.reset_net(net)`` still resets
both the feedback in ``loop`` and the voltage in ``cell``.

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
