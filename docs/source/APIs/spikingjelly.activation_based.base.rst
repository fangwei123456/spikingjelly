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
   (second,), _ = step((x,), state)
   assert first.item() == 0 and second.item() == 1
   assert tuple(base.extract_memories(net)) == initial

装配完成后保持状态路径、名称和顺序固定。若已有快照只有父层状态，无法恢复
子层历史，请重置整网后重新提取。若修改结构改变了布局，需重新构造受影响的
容器并重新准备显式调用。每个复合模块手写转移，物化时保留后代状态。
普通网络需要保留前向钩子时，在外部调用 ``base.to_functional_forward(net)``。
该入口临时换入状态，在正常和异常退出时恢复原状态与内置轨迹。它不隔离随机数、
训练缓冲区和任意钩子副作用。

Keep state paths, names and order fixed after assembly. A parent-only snapshot
cannot recover missing child history. Reset the network and extract fresh states.
After structural edits that change the layout, rebuild affected containers and
prepare replay functions again. Write the transition for each composite explicitly
and preserve descendant slots during materialization. To replay ordinary network
calls including hooks, use ``base.to_functional_forward(net)`` externally. It
temporarily binds the states and restores the original memories and built-in traces
on success or failure. Randomness, training buffers and arbitrary hook side effects
have separate lifetimes.

步进模式 | Step modes
-----------------------

直接赋值 ``module.step_mode`` 只设置本模块。``functional.set_step_mode``
递归设置子层，除非当前模块声明 ``propagate_step_mode = False``。
例如，循环容器处理多步输入时，每次只给内部神经元传入一个时间步。
这一边界不影响状态提取与重置。

Direct assignment to ``module.step_mode`` affects only that module.
``functional.set_step_mode`` propagates the mode to children unless the
current module declares ``propagate_step_mode = False``. A recurrent container,
for example, sends one step at a time to its neuron. State extraction and reset
still reach every owner.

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
