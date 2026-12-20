spikingjelly.activation_based.base module
==================================================

使用 :class:`~spikingjelly.activation_based.base.TensorQueue` 保存按时间排序的张量。
分离状态后，原张量仍可参与反向传播。提取的队列列表与模块共享张量，增删列表元素
不会改变模块状态。

Use :class:`~spikingjelly.activation_based.base.TensorQueue` for a history of tensors
in time order. Detaching the module leaves the original tensors available for
backpropagation. Extracted lists share the tensors, but list edits leave the
module's queue unchanged.

.. code-block:: python

   import torch
   from spikingjelly.activation_based import base

   module = base.MemoryModule()
   module.register_memory("history", base.TensorQueue())
   x = torch.ones(2, requires_grad=True)
   module.history.append(x)
   saved = base.extract_memories(module)
   module.detach()
   assert x.requires_grad and not module.history[0].requires_grad
   saved[0].clear()
   assert len(module.history) == 1
   module.reset()
   assert not module.history

.. automodule:: spikingjelly.activation_based.base
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr
