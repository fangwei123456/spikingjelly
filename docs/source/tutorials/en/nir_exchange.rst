Export to and Import from NIR
###################################

Author: `Yifan Huang (AllenYolk) <https://github.com/AllenYolk>`_

中文版： :doc:`../cn/nir_exchange`

`Neuromorphic intermediate representation (NIR) <https://neuroir.org/docs/index.html>`_ is a set of computational primitives that describes SNN modules and their connections in the form of graphs (nodes and edges), and is designed to be shared across different neuromorphic frameworks and technology stacks. At present, NIR `is supported by multiple simulators and hardware platforms <https://neuroir.org/docs/support/>`_. SpikingJelly's ``nir_exchange`` package enables bidirectional conversion between supported SpikingJelly models and NIR graphs.

.. figure:: ../../_static/tutorials/nir_exchange/nir-schema.png
    :width: 100%

    Image source: `What is the Neuromorphic Intermediate Representation (NIR)? <https://neuroir.org/docs/what/>`_

The ``nir_exchange`` package provides two conversion interfaces:

* :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` : export a SpikingJelly model to an NIR graph;
* :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` : convert an NIR graph to a SpikingJelly model.

.. note::

    Install the NIR exchange optional dependencies with:

    .. code:: shell

        uv pip install "spikingjelly[nir]"

From SpikingJelly to NIR
============================

:func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` supports the following modules:

* ``torch.nn.Linear``, :class:`layer.Linear <spikingjelly.activation_based.layer.Linear>`
* ``torch.nn.Conv1d``, :class:`layer.Conv1d <spikingjelly.activation_based.layer.Conv1d>`
* ``torch.nn.Conv2d``, :class:`layer.Conv2d <spikingjelly.activation_based.layer.Conv2d>`
* ``torch.nn.AvgPool2d``, :class:`layer.AvgPool2d <spikingjelly.activation_based.layer.AvgPool2d>`
* ``torch.nn.AdaptiveAvgPool2d``, :class:`layer.AdaptiveAvgPool2d <spikingjelly.activation_based.layer.AdaptiveAvgPool2d>`
* ``ann2snn.modules.VoltageScaler``, ``ann2snn.modules.ChannelVoltageScaler``
* :class:`layer.Delay <spikingjelly.activation_based.layer.Delay>`
* ``torch.nn.Flatten``, :class:`layer.Flatten <spikingjelly.activation_based.layer.Flatten>`
* :class:`IFNode <spikingjelly.activation_based.neuron.IFNode>`
* :class:`LIFNode <spikingjelly.activation_based.neuron.LIFNode>` and :class:`ParametricLIFNode <spikingjelly.activation_based.neuron.ParametricLIFNode>`
* :class:`CUBALIFNode <spikingjelly.activation_based.neuron.CUBALIFNode>`
* ``layer.ElementWiseRecurrentContainer`` and ``layer.LinearRecurrentContainer``
  for experimental single-step inference

First, build an SNN that takes images shaped ``[B, 3, 32, 32]``, where ``B`` is the batch size:

.. code:: python

    import torch.nn as nn
    from spikingjelly.activation_based import layer, neuron

    net = nn.Sequential(
        layer.Conv2d(3, 16, 3, 1, 1, step_mode="s"),
        neuron.IFNode(),
        nn.AvgPool2d((2, 2)),
        layer.Flatten(step_mode="s"),
        nn.Linear(4096, 10),
        neuron.ParametricLIFNode(10., decay_input=False, v_reset=0.0),
    )

You can mix native PyTorch and SpikingJelly layers. Here, ``nn.AvgPool2d`` and ``nn.Linear`` work alongside ``layer.Conv2d`` and ``layer.Flatten``, with IF and parametric LIF neurons.

By calling :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>`, the above model can be converted into an NIR graph and saved as an HDF5 file:

.. code:: python

    import torch
    from spikingjelly.activation_based import nir_exchange

    graph = nir_exchange.export_to_nir(
        net,
        example_input=torch.rand(8, 3, 32, 32),
        save_path="./example.nir",
        dt=1e-4
    )
    print(graph)

The meanings of the parameters of :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>` are as follows:

* ``net``: the SpikingJelly model;
* ``example_input``: an example input to the model, used to determine the input and output shapes of submodules;
* ``save_path``: the path to the HDF5 file used to save the NIR graph (if ``None``, the graph is not saved);
* ``dt`` is a finite positive step duration in seconds, defaulting to ``1e-4``. Use the same value when importing.
* ``fuse_bn=True`` folds BatchNorm directly after a matching Conv1d or Conv2d in evaluation mode. The default is ``False``.

Unsupported-layer diagnostics name called unmapped FX leaves and built-in SpikingJelly atomic step layers, including batch normalization and max pooling. Known built-in layers that cannot be traced fail immediately; other layer diagnostics are reported after a successful trace. Model, custom-module, and container tracing errors propagate unchanged. Unused modules and evaluation-mode ``layer.Dropout`` sublayers do not prevent export. These diagnostics do not validate arbitrary FX operations.

Export resolves symbolic links and stages the HDF5 file in the target directory,
which must be writable. After successful serialization, it atomically replaces the
target. On POSIX, directory permissions can allow replacement even when the file
is read-only. Other hard links and open handles keep pointing to the old file.
Reopen the destination path to read the new graph.

The example writes ``example.nir`` in the current directory and prints a graph like this:

.. code:: text

    NIRGraph(
        nodes={
            'input_1': Input(input_type={'input': array([ 3, 32, 32])}, metadata={}),

            '_0': Conv2d(input_shape=(32, 32), weight=array(...), stride=(1, 1), padding=(1, 1), dilation=(1, 1), groups=1, bias=array(...), metadata={}),

            '_1': IF(r=array(...), v_threshold=array(...), v_reset=array(...), input_type={'input': array([16, 32, 32])}, output_type={'output': array([16, 32, 32])}, metadata={}),

            '_2': AvgPool2d(kernel_size=array([2, 2]), stride=array([2, 2]), padding=array([0, 0]), metadata={}),

            '_3': Flatten(input_type={'input': array([16, 16, 16])}, start_dim=0, end_dim=-1, output_type={'output': array([4096])}, metadata={}),

            '_4': Affine(weight=array(...), bias=array(...), input_type={'input': array([4096])}, output_type={'output': array([10])}, metadata={}),

            '_5': LIF(tau=array(...), r=array(...), v_leak=array(...), v_threshold=array(...), v_reset=array(...), input_type={'input': array([10])}, output_type={'output': array([10])}, metadata={}),

            'output': Output(output_type={'output': array([10])}, metadata={})
        },

        edges=[
            ('input_1', '_0'), ('_0', '_1'), ('_1', '_2'), ('_2', '_3'),
            ('_3', '_4'), ('_4', '_5'), ('_5', 'output')
        ],

        input_type={'input_1': array([ 3, 32, 32])},
        output_type={'output': array([10])},
        metadata={}
    )

An NIR graph contains nodes (``nodes``) and edges (``edges``). Nodes correspond to SNN modules, and edges describe data flow between them. The output above omits parameter array values.

.. note::

    Export converts ``ParametricLIFNode`` to ``nir.LIF`` using the membrane time constant ``tau`` at export time. After importing, the time constant is no longer a learnable parameter.
    In the parameter's original dtype, ``sigmoid(w)`` must lie strictly between 0 and 1 for the time constant to be finite and longer than one step.

.. note::

    NIR nodes record input and output shapes for one sample at one time step. For example, ``'_3': Flatten(...)`` flattens ``[16, 16, 16]`` to ``[4096]``, and ``'_5': LIF(...)`` has input and output shapes of ``[10]``. These shapes exclude the time dimension ``T`` and batch dimension ``B``.

    When providing ``example_input``, include the batch and time dimensions required by your model, and match its device and data type. The export function runs the example input through PyTorch's `ShapeProp <https://github.com/pytorch/pytorch/blob/main/torch/fx/passes/shape_prop.py>`_ to infer layer shapes.


.. warning::

    Tracing and shape inference temporarily replace registered memories, including
    delay queues. Wait for training and inference on that instance to finish and keep
    it idle during export, or export a separate instance. Restoring registered memories
    and neuron ``v_seq`` references can discard concurrent updates. Protect or restore
    other mutable attributes yourself, such as Python counters incremented in ``forward``.

    NIR cannot distinguish SpikingJelly's soft reset from hard reset, so neurons with ``v_reset=None`` are rejected.
    Grouped convolutions are unsupported. When NIR infers a different Conv2d output shape from PyTorch,
    export stops before writing the file. For rectangular kernels, use a version with
    `the upstream shape fix <https://github.com/neuromorphs/NIR/pull/201>`_ on both ends and re-export the model.

    Use a separate instance for each stateful layer. Flatten only feature axes.
    Each graph must have a single input and a single output with one incoming edge.
    Export rejects additional arguments used in computation and constant tensors used as graph inputs.
    An addition needs two distinct, unscaled
    tensor sources and a downstream layer to sum the incoming edges. Export skips
    ``nn.Identity`` and evaluation-mode ``nn.Dropout``, ``nn.Dropout1d``, ``nn.Dropout2d`` and ``nn.Dropout3d``.

Scaling, pooling and delays
---------------------------

Export expands scalar ``VoltageScaler`` and per-channel ``ChannelVoltageScaler``
coefficients to the example feature shape as ``nir.Scale``. The channel axis cannot
be the batch axis. Import multiplies features elementwise, including negative and
zero factors. The original model, in-memory graph and imported model own independent weights.

Use ``layer.AvgPool2d(2, divisor_override=1)`` to exchange a sum over each window as
``nir.SumPool2d``. Ordinary average pooling uses ``nir.AvgPool2d``. Both require
``ceil_mode=False``. Padded averages must include padding in the divisor.
``AdaptiveAvgPool2d`` exports fixed windows when each spatial output size is positive,
does not exceed its input size, and dividing input by output leaves a remainder of
zero or one. For example, pooling ``9 × 10`` to ``2 × 3`` uses a ``5 × 4`` window and
``4 × 3`` stride. Re-export for a new spatial size.

SpikingJelly keeps ``dt`` and neuron time constants in seconds. Following the
`NIR Delay definition <https://neuroir.org/docs/primitives/>`_, the delay field is
in milliseconds. At ``dt=0.00025``, two steps correspond to ``0.5`` ms.
Import requires a uniform, non-negative, finite delay of a whole number of steps.
The graph stores the duration. The queue starts empty and missing inputs produce zeros.
Each D-step delay holds references to up to D single-step inputs across calls. Before running
an external model, check the delay depth, batch size, feature shape and dtype against
your memory budget. Tensor views can also keep a whole input chunk's storage alive.
NIRTorch already reads the previous step's output on feedback edges. Import rejects
delay nodes on a feedback loop to avoid introducing an extra step.

Modifying a queued tensor or a view of its storage in place changes future outputs.
The example passes a copy so the buffer can be cleared immediately and the original
pulse still arrives two steps later.

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, nir_exchange

    buffer = torch.ones(1, 2)
    node = nir_exchange.export_to_nir(layer.Delay(2), buffer, dt=0.00025)
    model = nir_exchange.import_from_nir(node, dt=0.00025)
    y0, state = model(buffer.clone())
    buffer.zero_()
    y1, state = model(buffer, state)
    y2, state = model(buffer, state)
    assert torch.equal(y0, buffer) and torch.equal(y1, buffer)
    assert torch.equal(y2, torch.ones_like(buffer))
    assert torch.equal(model(buffer, None)[0], buffer)

A single mapped layer returns its NIR node directly. A saved file always contains a
graph with input and output nodes. Pass the returned state between calls, including
when splitting a multi-step sequence into chunks.

Recurrent feedback (experimental)
---------------------------------

Export an evaluation-mode network in single-step mode. Each recurrent block takes
the current input on one edge. Its body can be a hard-reset ``IFNode`` or ``LIFNode``,
optionally preceded by linear layers in ``nn.Sequential``. Use a built-in binary
threshold function and the default initial states (``y=None`` and ``v=v_reset``).
Blocks can appear inside a larger network. Keep ``Delay`` outside the loop.

For direct feedback, pass ``torch.add`` or ``operator.add`` to
``ElementWiseRecurrentContainer``. To route spikes between neurons, use a stateless
module that FX traces as ``current + Linear(previous)``. Here the first neuron fires
on step zero and excites the second neuron on step one, even though the external
input is then zero.

.. code-block:: python

    import torch
    from torch import nn
    from spikingjelly.activation_based import layer, neuron, nir_exchange

    class Feedback(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(2, 2, bias=False).requires_grad_(False)
            self.project.weight.copy_(torch.tensor([[0., 0.], [1., 0.]]))

        def forward(self, previous, current):
            return current + self.project(previous)

    net = layer.ElementWiseRecurrentContainer(neuron.IFNode(), Feedback()).eval()
    x = torch.tensor([[1., 0.]])
    nir_exchange.export_to_nir(net, x, "feedback.nir")
    model = nir_exchange.import_from_nir("feedback.nir").eval()
    with torch.no_grad():
        y0, state = model(x)
        y1, state = model(torch.zeros_like(x), state)
        assert y0.tolist() == [[1., 0.]]
        assert y1.tolist() == [[0., 1.]]
        assert not model(torch.zeros_like(x), None)[0].any()

The graph starts with zero feedback and excludes live voltages, queues and spikes.
Pass the returned state to continue across chunks. Calls update this dictionary
in place. In inference under ``torch.no_grad()``, use ``copy.deepcopy(state)``
before continuing to keep a snapshot. Pass ``None`` for a new sequence or batch.

The source projects the previous spike with the current weights. The imported
graph stores the projected spike for the next step. These agree when weights
stay fixed and zero maps to zero. Use a square, bias-free ``nn.Linear`` or
``layer.Linear`` with finite weights and ``requires_grad=False``. Keep the weights
fixed during replay. Arbitrary callbacks and modules with state are rejected.

``LinearRecurrentContainer`` can use different input and output widths. Both
forms of linear feedback take ``[batch, features]``. To preserve the original
floating-point reduction, two ``nir.Linear`` nodes pad the current input and the
previous output into disjoint slots before a single ``rc`` operation, including
its optional bias. For input width :math:`m` and output width :math:`n`, the
extra matrices contain :math:`(m+n)^2` entries. Export rejects more than 1 MiB
of padding weights per block before allocation. With FP32 this requires
:math:`m+n \leq 512`. The limit applies only to this concatenation.

Keep the current input to this container and the ``rc`` weights and bias finite
at every step. A zero in a padding matrix multiplied by infinity produces NaN
and can change which neurons fire. Export checks the parameters and the current
input observed during shape inference. Finite external inputs can still overflow
in an upstream layer. Replay does not check future inputs.

From NIR to SpikingJelly
==========================

The function :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` converts an existing NIR graph into a SpikingJelly model. Load the file you just exported:

.. code:: python

    import torch
    from spikingjelly.activation_based import nir_exchange

    gm = nir_exchange.import_from_nir(graph="./example.nir", dt=1e-4)
    x = torch.rand(9, 3, 32, 32) # [B, C, H, W]
    y, state = gm(x) # state=None starts from the initial state
    print("y.shape =", y.shape)

    # Continue from the returned state.
    y, state = gm(x, state)

The output shape is ``[9, 10]``, with 10 output neurons per image. The arguments of :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` mean:

* ``graph`` accepts an NIR graph, a single supported node with a known input shape, or the path to an HDF5 NIR graph.
* ``dt``: The simulation time step of the NIR graph. This parameter should be consistent with the ``dt`` argument of :func:`export_to_nir <spikingjelly.activation_based.nir_exchange.to_nir.export_to_nir>`.

The returned ``torch.fx.GraphModule`` uses explicit state. Calling it with ``state=None`` always starts from the initial neuron and graph state. A step-by-step loop must pass the returned state into the next call; otherwise every step restarts from the initial state. :func:`functional.reset_net <spikingjelly.activation_based.functional.reset_net>` does not reset a previously returned state; pass ``state=None`` to restart. Recurrent NIR graphs must use single-step mode and advance one time step per call.

Currently, :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` supports only the following NIR node types.

* ``nir.Linear``, ``nir.Affine``
* ``nir.Conv1d``
* ``nir.Conv2d``
* ``nir.AvgPool2d``, ``nir.SumPool2d``
* ``nir.Scale``
* ``nir.Delay``
* ``nir.Flatten``
* ``nir.IF``
* ``nir.LIF``
* ``nir.CubaLIF``

.. note::

    :func:`import_from_nir <spikingjelly.activation_based.nir_exchange.from_nir.import_from_nir>` also provides the ``dtype``, ``device``, and ``step_mode`` arguments, which control the data type, device, and step mode of the returned SpikingJelly model. The defaults are ``torch.float32``, ``"cpu"``, and ``"s"``, respectively. Import in multi-step mode as follows to obtain output shaped ``[7, 9, 10]``:

    .. code:: python

        import torch
        from spikingjelly.activation_based import nir_exchange

        gm = nir_exchange.import_from_nir(
            "./example.nir", dt=1e-4, step_mode="m"
        )
        x = torch.rand(7, 9, 3, 32, 32) # [T, B, C, H, W]
        y, state = gm(x)
        print("y.shape =", y.shape)
