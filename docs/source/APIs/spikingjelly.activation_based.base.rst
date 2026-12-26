spikingjelly.activation_based.base module
==================================================

局部状态和整网状态 | Local and network state
------------------------------------------------

``MemoryModule`` 管理自身登记的时间状态。若实现了原生状态转移，可用
``module.functional_forward`` 显式计算这些状态。组合模块使用 ``nn.Module``，
将独立的状态分别登记在叶子上。整网显式调用使用
``base.to_functional_forward(net)`` 和 ``tuple(base.extract_memories(net))``。
转换时会警告嵌套的状态模块，拒绝在多条路径上登记同一个有状态实例。

A ``MemoryModule`` manages its own registered temporal state. Use
``module.functional_forward`` for a leaf with a native transition.
Compose leaves with ``nn.Module`` and keep each independent state on its owner.
For a network, pair ``base.to_functional_forward(net)`` with
``tuple(base.extract_memories(net))``. Conversion warns about nested memory
modules and rejects multiple paths to one stateful instance.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import base, layer, neuron

   net = layer.RecurrentContainer(neuron.IFNode())
   step = base.to_functional_forward(net)
   initial = tuple(base.extract_memories(net))
   x = torch.tensor([[0.625]])
   (first,), state = step((x,), initial)
   (second,), _ = step((x,), state)
   assert first.item() == 0 and second.item() == 1
   assert tuple(base.extract_memories(net)) == initial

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

   module = base.MemoryModule()
   module.register_memory("history", base.TensorQueue())
   x = torch.ones(2, requires_grad=True)
   if not module.history:
       module.history.append(x)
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
