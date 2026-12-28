Container
=======================================

Author: `fangwei123456 <https://github.com/fangwei123456>`_

中文版： :doc:`../cn/container`

Translator: `Qiu Haonan <https://github.com/Maybe2022>`_, `fangwei123456 <https://github.com/fangwei123456>`_

To connect single-step modules to a sequence network, choose a container or function:

* :func:`multi_step_forward <spikingjelly.activation_based.functional.multi_step_forward>` in functional style and :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` in module style
* :func:`seq_to_ann_forward <spikingjelly.activation_based.functional.seq_to_ann_forward>` in functional style and :class:`SeqToANNContainer <spikingjelly.activation_based.layer.SeqToANNContainer>` in module style
* :class:`StepModeContainer <spikingjelly.activation_based.layer.StepModeContainer>` for wrapping a single-step module for single/multi-step propagation

:func:`multi_step_forward <spikingjelly.activation_based.functional.multi_step_forward>` can use a single-step module to implement multi-step propagation, \
and :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` can wrap a single-step module to a multi-step module. For example:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import neuron, functional, layer

    net_s = neuron.IFNode(step_mode='s')
    T = 4
    N = 1
    C = 3
    H = 8
    W = 8
    x_seq = torch.rand([T, N, C, H, W])
    y_seq = functional.multi_step_forward(x_seq, net_s)
    # y_seq.shape = [T, N, C, H, W]

    net_s.reset()
    net_m = layer.MultiStepContainer(net_s)
    z_seq = net_m(x_seq)
    # z_seq.shape = [T, N, C, H, W]

    # z_seq is identical to y_seq

For a stateless ANN layer such as :class:`torch.nn.Conv2d`, which requires input data with ``shape = [N, *]``, to be used in multi-step mode, we can wrap it by the multi-step containers:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer

    with torch.no_grad():
        T = 4
        N = 1
        C = 3
        H = 8
        W = 8
        x_seq = torch.rand([T, N, C, H, W])

        conv = nn.Conv2d(C, 8, kernel_size=3, padding=1, bias=False)
        bn = nn.BatchNorm2d(8)
        bn.eval()

        y_seq = functional.multi_step_forward(x_seq, (conv, bn))
        # y_seq.shape = [T, N, 8, H, W]

        net = layer.MultiStepContainer(conv, bn)
        z_seq = net(x_seq)
        # z_seq.shape = [T, N, 8, H, W]

        # z_seq is identical to y_seq

Layers such as Conv and Linear compute each sample independently and have no temporal dependency.
We can use :func:`seq_to_ann_forward <spikingjelly.activation_based.functional.seq_to_ann_forward>` or :class:`SeqToANNContainer <spikingjelly.activation_based.layer.SeqToANNContainer>` to wrap, \
which will reshape the input with ``shape = [T, N, *]`` to  ``shape = [TN, *]``, send data to ann layers, and reshape output to ``shape = [T, N, *]``. This combines the time steps into one call. Training-mode BatchNorm changes its results because its statistics cover T×N; the example uses eval mode:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer

    with torch.no_grad():
        T = 4
        N = 1
        C = 3
        H = 8
        W = 8
        x_seq = torch.rand([T, N, C, H, W])

        conv = nn.Conv2d(C, 8, kernel_size=3, padding=1, bias=False)
        bn = nn.BatchNorm2d(8)
        bn.eval()

        y_seq = functional.multi_step_forward(x_seq, (conv, bn))
        # y_seq.shape = [T, N, 8, H, W]

        net = layer.MultiStepContainer(conv, bn)
        z_seq = net(x_seq)
        # z_seq.shape = [T, N, 8, H, W]

        # z_seq is identical to y_seq

        p_seq = functional.seq_to_ann_forward(x_seq, (conv, bn))
        # p_seq.shape = [T, N, 8, H, W]

        net = layer.SeqToANNContainer(conv, bn)
        q_seq = net(x_seq)
        # q_seq.shape = [T, N, 8, H, W]

        torch.testing.assert_close(q_seq, p_seq)
        torch.testing.assert_close(q_seq, y_seq)
        torch.testing.assert_close(q_seq, z_seq)

The input of :func:`seq_to_ann_forward <spikingjelly.activation_based.functional.seq_to_ann_forward>` can also be a tuple of tensors. \
Every tensor in the tuple must have ``shape = [T, N, *]`` with the same ``T`` and ``N``; the time and batch dimensions of each tensor are \
flattened separately, and the flattened tensors are sent to the first stateless layer as positional arguments. If several stateless layers are given, \
only the first one receives all the flattened tensors, and each subsequent layer receives the previous layer's output as a single argument. For example, \
:class:`MaxPool2d <spikingjelly.activation_based.layer.MaxPool2d>` in multi-step mode with ``return_indices=True`` outputs both the pooled \
values and the pooling indices, which can be consumed directly by :class:`MaxUnpool2d <spikingjelly.activation_based.layer.MaxUnpool2d>` in multi-step mode:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional, layer

    with torch.no_grad():
        T = 4
        N = 1
        C = 3
        H = 8
        W = 8
        x_seq = torch.rand([T, N, C, H, W])

        pool = layer.MaxPool2d(2, return_indices=True, step_mode="m")
        unpool = layer.MaxUnpool2d(2, step_mode="m")

        y_seq, indices = pool(x_seq)
        # y_seq.shape = indices.shape = [T, N, C, H // 2, W // 2]

        z_seq = unpool(y_seq, indices)
        # z_seq.shape = [T, N, C, H, W]

        p_seq = functional.seq_to_ann_forward((y_seq, indices), torch.nn.MaxUnpool2d(2))
        # p_seq is identical to z_seq

:class:`MaxUnpool1d <spikingjelly.activation_based.layer.MaxUnpool1d>`, \
:class:`MaxUnpool2d <spikingjelly.activation_based.layer.MaxUnpool2d>` and \
:class:`MaxUnpool3d <spikingjelly.activation_based.layer.MaxUnpool3d>` support both single-step and multi-step modes. \
In multi-step mode, ``output_size``, if given, is passed to the underlying PyTorch module after ``[T, N]`` are flattened. \
It may be a spatial-only size (e.g., ``(H, W)``) or a full output size accepted by the underlying module for the flattened input.

First check whether :mod:`spikingjelly.activation_based.layer` has the layer you
need. Using these layers directly has two benefits:

* Both single-step and multi-step modes are supported. When using :class:`SeqToANNContainer <spikingjelly.activation_based.layer.SeqToANNContainer>` or :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` to wrap modules, only the multi-step mode is supported.
* Wrapping a module in a container adds a prefix to its ``state_dict`` keys, which can complicate loading weights.

For example:

.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import functional, layer, neuron


    ann = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU()
    )

    print(f'ann.state_dict.keys()={ann.state_dict().keys()}')

    net_container = nn.Sequential(
        layer.SeqToANNContainer(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
        ),
        neuron.IFNode(step_mode='m')
    )
    print(f'net_container.state_dict.keys()={net_container.state_dict().keys()}')

    net_origin = nn.Sequential(
        layer.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        neuron.IFNode(step_mode='m')
    )
    print(f'net_origin.state_dict.keys()={net_origin.state_dict().keys()}')

    try:
        print('net_container is trying to load state dict from ann...')
        net_container.load_state_dict(ann.state_dict())
        print('Load success!')
    except BaseException as e:
        print('net_container can not load! The error message is\n', e)

    try:
        print('net_origin is trying to load state dict from ann...')
        net_origin.load_state_dict(ann.state_dict())
        print('Load success!')
    except BaseException as e:
        print('net_origin can not load! The error message is', e)



The outputs are

.. code-block:: shell

    ann.state_dict.keys()=odict_keys(['0.weight', '1.weight', '1.bias', '1.running_mean', '1.running_var', '1.num_batches_tracked'])
    net_container.state_dict.keys()=odict_keys(['0.0.weight', '0.1.weight', '0.1.bias', '0.1.running_mean', '0.1.running_var', '0.1.num_batches_tracked'])
    net_origin.state_dict.keys()=odict_keys(['0.weight', '1.weight', '1.bias', '1.running_mean', '1.running_var', '1.num_batches_tracked'])
    net_container is trying to load state dict from ann...
    net_container can not load! The error message is
    Error(s) in loading state_dict for Sequential:
        Missing key(s) in state_dict: "0.0.weight", "0.1.weight", "0.1.bias", "0.1.running_mean", "0.1.running_var".
        Unexpected key(s) in state_dict: "0.weight", "1.weight", "1.bias", "1.running_mean", "1.running_var", "1.num_batches_tracked".
    net_origin is trying to load state dict from ann...
    Load success!


:class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` and :class:`SeqToANNContainer <spikingjelly.activation_based.layer.SeqToANNContainer>` support only multi-step mode and cannot switch to single-step mode.

:class:`StepModeContainer <spikingjelly.activation_based.layer.StepModeContainer>` works like the merged version of :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` and :class:`SeqToANNContainer <spikingjelly.activation_based.layer.SeqToANNContainer>`, which can be used to wrap stateless or stateful single-step modules.
Specify whether the wrapped modules are stateless or stateful when creating this container. This container also supports switching step modes.

Here is an example of wrapping a stateless layer:


.. code-block:: python

    import torch
    import torch.nn as nn
    from spikingjelly.activation_based import neuron, layer


    with torch.no_grad():
        T = 4
        N = 2
        C = 4
        H = 8
        W = 8
        x_seq = torch.rand([T, N, C, H, W])
        net = layer.StepModeContainer(
            False,
            's',
            nn.Conv2d(C, C, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(C),
        )
        net.step_mode = 'm'
        y_seq = net(x_seq)
        # y_seq.shape = [T, N, C, H, W]

        net.step_mode = 's'
        y = net(x_seq[0])
        # y.shape = [N, C, H, W]

Here is an example of wrapping a stateful layer:


.. code-block:: python

    import torch
    from spikingjelly.activation_based import neuron, layer, functional


    with torch.no_grad():
        T = 4
        N = 2
        C = 4
        H = 8
        W = 8
        x_seq = torch.rand([T, N, C, H, W])
        net = layer.StepModeContainer(
            True,
            's',
            neuron.IFNode()
        )
        net.step_mode = 'm'
        y_seq = net(x_seq)
        # y_seq.shape = [T, N, C, H, W]
        functional.reset_net(net)

        net.step_mode = 's'
        y = net(x_seq[0])
        # y.shape = [N, C, H, W]
        functional.reset_net(net)

The previous example assigned ``net.step_mode`` directly. What happens to
the neuron inside the container when you call ``functional.set_step_mode``
on the whole network?

``StepModeContainer`` sets ``propagate_step_mode = False``. The function
switches the container, skips the neuron inside it and continues to the
other layers. The container can then take a whole sequence and feed its
neuron one step at a time.

.. code-block:: python

    from torch import nn
    from spikingjelly.activation_based import functional, layer, neuron

    cell = neuron.IFNode()
    container = layer.StepModeContainer(True, "s", cell)
    net = nn.Sequential(container, neuron.IFNode())

    functional.set_step_mode(net, "m")
    assert container.step_mode == "m"
    assert cell.step_mode == "s"
    assert net[1].step_mode == "m"

If a module already supports single-step and multi-step modes, use its own forward methods instead of wrapping it in :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` or :class:`StepModeContainer <spikingjelly.activation_based.layer.StepModeContainer>`. Its multi-step implementation may be faster than the container's loop.


Use :class:`MultiStepContainer <spikingjelly.activation_based.layer.MultiStepContainer>` or :class:`StepModeContainer <spikingjelly.activation_based.layer.StepModeContainer>` to wrap modules that do not define multi-step forward, such as a network layer that exists in ``torch.nn`` but does not exist in ``spikingjelly.activation_based.layer``.
