Neuron
=======================================

Author: `fangwei123456 <https://github.com/fangwei123456>`_

中文版： :doc:`../cn/neuron`

You will create IF neurons with :mod:`spikingjelly.activation_based.neuron`,
observe how they accumulate voltage and emit spikes, then define your own charge equation.

Spiking Neuron Modules
-------------------------------------------

:class:`spikingjelly.activation_based.neuron.IFNode` is an integrate-and-fire (IF) neuron.
It accumulates input and outputs 1 when its voltage reaches the threshold, or 0 otherwise.

Import the modules:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import neuron
    from spikingjelly import visualizing
    from matplotlib import pyplot as plt

Define an IF neurons layer:

.. code-block:: python

    if_layer = neuron.IFNode()

Start with the parameters for the threshold, reset and gradient. See the API documentation for the full list:

    - ``v_threshold``: threshold of this neurons layer

    - ``v_reset``: reset voltage of this neurons layer. If not ``None``, the neuron's voltage will be set to ``v_reset``
            after firing a spike. If ``None``, the neuron's voltage will subtract ``v_threshold`` after firing a spike

    - ``surrogate_function``: the function that approximates the spike gradient during backpropagation.
      If you omit it or pass ``None``, each ``IFNode`` creates its own ``surrogate.Sigmoid()``.
      To share a surrogate across layers, pass the same object to each layer explicitly.


The number of IFNode neurons is determined by the shape of the first input after initialization or ``reset()``.

IFNode stores its membrane potential in ``v``. We can print the newly created layer's membrane potential:

.. code-block:: python

    print(if_layer.v)
    # 0.0

Before the first input, ``if_layer.v`` is the scalar ``0.0``. After the input, it becomes a tensor with the same shape as the single-step input:


.. code-block:: python

    x = torch.rand(size=[2, 3])
    if_layer(x)
    print(f'x.shape={x.shape}, if_layer.v.shape={if_layer.v.shape}')
    # x.shape=torch.Size([2, 3]), if_layer.v.shape=torch.Size([2, 3])
    if_layer.reset()

    x = torch.rand(size=[4, 5, 6])
    if_layer(x)
    print(f'x.shape={x.shape}, if_layer.v.shape={if_layer.v.shape}')
    # x.shape=torch.Size([4, 5, 6]), if_layer.v.shape=torch.Size([4, 5, 6])
    if_layer.reset()

Call ``reset()`` before a new independent sample; see below for continuous sequences.

The membrane potential :math:`V[t]` depends on the current input :math:`X[t]`
and the previous membrane potential :math:`V[t-1]`.

We use the sub-threshold neuronal dynamics :math:`\frac{\mathrm{d}V(t)}{\mathrm{d}t} = f(V(t), X(t))` to describe the charging of continuous-time spiking neurons. For the IF neuron, the charging function is:


.. math::
    \frac{\mathrm{d}V(t)}{\mathrm{d}t} = X(t)

:mod:`spikingjelly.activation_based.neuron` uses the discrete-time difference equation to approximate the continuous-time ordinary differential equation. The discrete-time difference equation of the IF neuron is:

.. math::
    V[t] - V[t-1] = X[t]

:math:`V[t]` can be got by

.. math::
    V[t] = f(V[t-1], X[t]) = V[t-1] + X[t]

The equation is written directly in
:class:`spikingjelly.activation_based.neuron.SimpleIFNode` for dynamics
experiments:

.. code-block:: python

    def neuronal_charge(self, x: torch.Tensor):
        self.v = self.v + x

Different spiking neurons have different charging equations but usually share
the firing and reset equations. The
:class:`spikingjelly.activation_based.neuron.SimpleBaseNode` interface expresses
these stages directly through the
``neuronal_charge → neuronal_fire → neuronal_reset`` path. Neurons such as ``IFNode`` perform the equivalent computation in explicit state
transitions or specialized kernels. The core firing expression in ``SimpleBaseNode.neuronal_fire`` is:

.. code-block:: python

    def neuronal_fire(self):
        return self.surrogate_function(self.v - self.v_threshold)

The default ``surrogate_function`` is the Heaviside step function in forward, which returns 1 when input is greater or equal to 0, otherwise returns 0. We regard the ``tensor`` whose element is only 0 or 1 as the spike.

Firing spike will consume the accumulated potential, and make the potential decrease instantly, which is the neuronal reset. In SNN, there are two kinds of reset:

#. Hard reset: the membrane potential will be set to the reset voltage after firing: :math:`V[t] = V_{reset}`

#. Soft reset: the membrane potential will decrease the threshold potential after firing: :math:`V[t] = V[t] - V_{threshold}`

Soft reset needs no reset voltage. ``IFNode`` defaults to ``v_reset=0.0`` and
uses hard reset. Set ``v_reset=None`` to use soft reset.
``SimpleBaseNode.neuronal_reset`` uses the following equivalent logic:

.. code-block:: python

    def neuronal_reset(self, spike):
        spike_d = spike.detach() if self.detach_reset else spike
        if self.v_reset is None:
            self.v = self.v - self.v_threshold * spike_d
        else:
            self.v = spike_d * self.v_reset + (1.0 - spike_d) * self.v


Three equations for describing spiking neurons
------------------------------------------------------

Use three discrete equations for charge, fire and reset to describe binary IF neurons:


.. math::
    H[t] & = f(V[t-1], X[t]) \\
    S[t] & = \Theta(H[t] - V_{threshold})

where :math:`\Theta(x)` is the ``surrogate_function`` in the parameters of ``__init__``. :math:`\Theta(x)` is the heaviside step function:

.. math::
    \Theta(x) =
    \begin{cases}
    1, & x \geq 0 \\
    0, & x < 0
    \end{cases}

The hard reset equation is:

.. math::
    V[t] = H[t] \cdot (1 - S[t]) + V_{reset} \cdot S[t]

The soft reset equation is:

.. math::
    V[t] = H[t] - V_{threshold} \cdot S[t]

where :math:`X[t]` is the external input. To avoid confusion, we use :math:`H[t]` to represent the membrane potential after neuronal charging but before neuronal firing. :math:`V[t]` is the membrane potential after neuronal firing. \
:math:`f(V[t-1], X[t])` is the neuronal charging function, and is different for different neurons.

The neuronal dynamics can be described by the following figure (the figure is cited from `Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks <https://arxiv.org/abs/2007.05785>`_):

.. image:: ../../_static/tutorials/neuron/neuron.png
    :alt: Charge, fire and reset over two time steps. The post-reset voltage carries over to the next step.
    :width: 100%


Simulation
-------------------------------------------

Give the IF layer a constant input and plot its post-reset voltage and spikes:

.. code-block:: python

    if_layer.reset()
    x = torch.as_tensor([0.02])
    T = 150
    s_list = []
    v_list = []
    for t in range(T):
        s_list.append(if_layer(x))
        v_list.append(if_layer.v)

    dpi = 300
    figsize = (12, 8)
    visualizing.plot_one_neuron_v_s(torch.cat(v_list).numpy(), torch.cat(s_list).numpy(), v_threshold=if_layer.v_threshold,
                                    v_reset=if_layer.v_reset,
                                    figsize=figsize, dpi=dpi)
    plt.show()

The input has ``shape=[1]``. So, there is only 1 neuron. Its membrane potential and output spikes are:

.. image:: ../../_static/tutorials/neuron/0.*
    :width: 100%

Reset the neurons layer, and give the input with ``shape=[32]``. Then we can check the membrane potential and output spikes of these 32 neurons:

.. code-block:: python

    if_layer.reset()
    T = 50
    x = torch.rand([32]) / 8.
    s_list = []
    v_list = []
    for t in range(T):
        s_list.append(if_layer(x).unsqueeze(0))
        v_list.append(if_layer.v.unsqueeze(0))

    s_list = torch.cat(s_list)
    v_list = torch.cat(v_list)

    figsize = (12, 8)
    dpi = 200
    visualizing.plot_2d_heatmap(array=v_list.numpy(), title='membrane potentials', xlabel='simulating step',
                                ylabel='neuron index', int_x_ticks=True, x_max=T, figsize=figsize, dpi=dpi)


    visualizing.plot_1d_spikes(spikes=s_list.numpy(), title='output spikes', xlabel='simulating step',
                            ylabel='neuron index', figsize=figsize, dpi=dpi)

    plt.show()


The results are:

.. image:: ../../_static/tutorials/neuron/1.*
    :width: 100%

.. image:: ../../_static/tutorials/neuron/2.*
    :width: 100%

Training IF, LIF and PLIF
----------------------------

``step_mode`` controls single- or multi-step execution, and the input selects
the device. Move the module and inputs to the same device. The parametric
leaky integrate-and-fire (PLIF) neuron, ``ParametricLIFNode``, has trainable parameters. This example uses random inputs
to run forward/backward and check PLIF parameter updates:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional, neuron, surrogate

    torch.manual_seed(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for node_type in (neuron.IFNode, neuron.LIFNode, neuron.ParametricLIFNode):
        node = node_type(
            step_mode="m", surrogate_function=surrogate.ATan()
        ).to(device)
        x = torch.rand(4, 2, 8, device=device, requires_grad=True)  # [T, N, C]
        parameters = list(node.parameters())
        optimizer = torch.optim.SGD(parameters, lr=0.01) if parameters else None
        before = [p.detach().clone() for p in parameters]
        spikes = node(x)
        loss = spikes.sum() + node.v.sum()
        loss.backward()
        assert spikes.shape == x.shape and torch.isfinite(x.grad).all()
        if optimizer is not None:
            assert all(p.grad is not None for p in parameters)
            optimizer.step()
            assert any(not torch.equal(old, p) for old, p in zip(before, parameters))
        functional.reset_net(node)  # Reset after backward/update.

Module calls advance state such as ``node.v``. For independent samples/batches,
call ``functional.reset_net`` after backward and parameter updates. Retain state
for a continuous sequence; use ``functional.detach_net`` to truncate backpropagation through time (BPTT) without
resetting voltage. See :ref:`Precision and kernel selection for multi-step IF, LIF and PLIF <neuron-precision-dispatch-en>` for input, initial and
returned voltage dtypes, and :doc:`./triton_backend` for execution diagnostics.

Explicit initial state, final state and traces
----------------------------------------------

With ``functional.if_multi_step``, ``lif_multi_step`` or ``plif_multi_step``,
the caller supplies initial state, keeps final state and decides whether to
detach between sequence segments. These functions do not manage module memory.
``store_v_seq=True`` returns a monitoring trace. With the default ``False``,
the third result is ``None``; the second always contains final state.

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional, surrogate

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x = torch.rand(4, 2, 8, device=device, requires_grad=True)
    v0 = torch.zeros(2, 8, device=device, requires_grad=True)
    spikes, v_final, v_seq = functional.lif_multi_step(
        x, v0, tau=2.0, surrogate_function=surrogate.ATan(), store_v_seq=True
    )
    assert v_final.shape == v0.shape and v_seq.shape == x.shape
    assert torch.equal(v_final, v_seq[-1])
    (spikes.sum() + v_final.sum()).backward()
    assert v0.grad is not None and torch.isfinite(v0.grad).all()
    assert torch.equal(v0.detach(), torch.zeros_like(v0))
    # Pass v_final to the next segment; detach it to truncate BPTT.

Custom Spiking Neurons
-------------------------------------------

SpikingJelly has two interfaces for custom neurons. ``Simple`` describes the
interface of ``SimpleBaseNode``; subclasses define the equations. It uses pure
PyTorch to run charge, fire and reset in order, making it suitable for learning
neuron behavior or trying new dynamics.

.. list-table:: Neuron extension interfaces
    :header-rows: 1
    :widths: 20 30 25 25

    * - Base class
      - Forward model
      - ``to_functional_forward``
      - Intended use
    * - :class:`SimpleBaseNode <spikingjelly.activation_based.neuron.SimpleBaseNode>`
      - ``neuronal_charge`` → ``neuronal_fire`` → ``neuronal_reset``
      - General state-substitution path
      - Teaching, dynamics experiments, and rapid prototypes
    * - :class:`BaseNode <spikingjelly.activation_based.neuron.BaseNode>`
      - Native functional state transition
      - Direct functional-forward call
      - Production neuron implementations

Inherit from ``SimpleBaseNode`` when only the neuron equation needs to change. Its
single-step forward always applies charge, fire, and reset in order, and its
multi-step forward invokes the complete single-step forward at every time step.
You only need to implement ``neuronal_charge``. ``SimpleIFNode`` and
``SimpleLIFNode`` use the same interface.

``SimpleBaseNode`` does not define a native functional transition. Calling
``functional_forward`` directly raises an error. Calling
:func:`to_functional_forward <spikingjelly.activation_based.base.to_functional_forward>`
on a module derived from ``SimpleBaseNode`` uses the general fallback, which
temporarily substitutes explicit registered memories, runs the regular forward,
and restores those memories. This preserves your custom equations but adds state-substitution overhead.
For frequent explicit state transitions, use neurons such as ``LIFNode`` that
implement the interface directly.

``MemoryModule`` implementations using explicit state transitions call
``materialize_states(inputs, states, step_mode)`` before functional forward. Its
default implementation returns states unchanged; override it only when scalar
or empty states must become tensors based on the current inputs. ``inputs``
contains the complete inputs of the current forward pass. An implementation may
use ``step_mode`` to select the first time step as its reference in multi-step
mode; it must not assume that every input has a time dimension. The method
returns a new state tuple and must not mutate module memory.

Suppose we want to build a Square-Integrated-and-Fire neuron, whose neuronal charge equation is:

.. math::
    V[t] = f(V[t-1], X[t]) = V[t-1] + X[t]^{2}

Define the charge equation in a subclass:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import neuron

    class SquareIFNode(neuron.SimpleBaseNode):
        def neuronal_charge(self, x: torch.Tensor):
            self.v = self.v + x.square()

Run ``SquareIFNode`` in single-step and multi-step modes:

.. code-block:: python

    sif_layer = SquareIFNode()

    T = 4
    N = 1
    x_seq = torch.rand([T, N])
    print(f'x_seq={x_seq}')

    for t in range(T):
        yt = sif_layer(x_seq[t])
        print(f'sif_layer.v[{t}]={sif_layer.v}')

    sif_layer.reset()
    sif_layer.step_mode = 'm'
    y_seq = sif_layer(x_seq)
    print(f'y_seq={y_seq}')
    sif_layer.reset()


Example output (random values will vary):

.. code-block:: shell

    x_seq=tensor([[0.7452],
            [0.8062],
            [0.6730],
            [0.0942]])
    sif_layer.v[0]=tensor([0.5554])
    sif_layer.v[1]=tensor([0.])
    sif_layer.v[2]=tensor([0.4529])
    sif_layer.v[3]=tensor([0.4618])
    y_seq=tensor([[0.],
            [1.],
            [0.],
            [0.]])

Production ``BaseNode`` neurons implement the two step modes independently.
Overriding ``single_step_functional_forward`` affects single-step calls only.
Subclasses of a concrete neuron inherit its sequence dynamics. To customize both
managed and explicit sequence calls, implement ``multi_step_forward`` and
``multi_step_functional_forward`` with the same sequence function. For ordinary
voltage recording, the base class lets you implement both through
``_multi_step(inputs, states, store_v_seq, **kwargs)``. Return an output tuple,
a tuple of all final states, and an optional voltage trace. Keep input states and
module memory unmodified. The recording flag controls only the trace.
A direct subclass without a sequence implementation raises on multi-step calls.
Choose the Simple family when a single-step override should also change multi-step
execution, or FlexSN for a compilable custom core.

.. note::

    Override charge, fire and reset equations in ``SimpleBaseNode`` subclasses.
    Implement explicit state transitions in ``BaseNode`` subclasses.
    See :doc:`./migrate_from_legacy` to migrate existing code.
