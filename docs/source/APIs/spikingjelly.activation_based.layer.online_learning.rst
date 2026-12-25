Online Learning Modules
+++++++++++++++++++++++

一个配对层保留传入投影的参数。选择需要历史输入的投影，其余层用普通
PyTorch 模块或 :class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`。
无状态读出只用当前脉冲。训练循环见
:func:`~spikingjelly.activation_based.learning.online_learning.ottt_online_training`。

A pair keeps the parameters of the supplied projection. Use traces only where
needed. Other layers can use ordinary PyTorch operations and
:class:`~spikingjelly.activation_based.neuron.online_learning.SLTTLIFNode`.
A stateless readout uses only current spikes. For a training loop, see
:func:`~spikingjelly.activation_based.learning.online_learning.ottt_online_training`.

.. automodule:: spikingjelly.activation_based.layer.online_learning
   :members:
   :undoc-members:
   :show-inheritance:
   :exclude-members: extra_repr


.. _online-learning-vgg-weights:

迁移旧版 VGG 权重 | Migrating VGG weights
------------------------------------------

下例适用于旧版默认 OTTT VGG。使用相同的工厂、分类头、Dropout 和类别数创建新模型。
每个配对层取代相邻的两个模块。示例按实际拓扑匹配名称，不依赖检查点的键顺序。
保留原始权重，只在新序列开始时切换。若不能确认优化器参数组和顺序一致，重新创建优化器。

For a legacy default OTTT VGG, build the new model with the same factory, head,
dropout and class count. Each pair replaces two adjacent modules. The example
matches names from the model topology, independently of checkpoint key order.
Keep the original weights and switch at a sequence boundary. Recreate the optimizer
unless you have verified the parameter groups and their order.

.. code-block:: python

    def convert_vgg_weights(old_state, model):
        from spikingjelly.activation_based import layer

        names = {}
        for name in ("features", "classifier"):
            old_index = 0
            for index, module in enumerate(getattr(model, name)):
                paired = isinstance(module, layer.OTTTLIF)
                source = module.projection if paired else module
                for key in source.state_dict():
                    old = f"{name}.{old_index}.{key}"
                    prefix = "projection." if paired else ""
                    names[old] = f"{name}.{index}.{prefix}{key}"
                old_index += 2 if paired else 1
        if old_state.keys() != names.keys() or len(set(names.values())) != len(names):
            raise ValueError("Check the VGG configuration and checkpoint keys")
        return {new: old_state[old] for old, new in names.items()}

对可信来源的旧权重字典 ``old_state``，执行
``model.load_state_dict(convert_vgg_weights(old_state, model), strict=True)``。
在相同输入上核对评估输出，再将新权重另存。请勿复用旧的显式记忆元组。

For a trusted legacy weight dictionary ``old_state``, call
``model.load_state_dict(convert_vgg_weights(old_state, model), strict=True)``.
Compare evaluation outputs on identical inputs before saving the new weights
separately. Start with fresh explicit states.
