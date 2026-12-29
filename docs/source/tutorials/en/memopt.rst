Training Memory Optimization
=========================================

Author: `Yifan Huang (AllenYolk) <https://github.com/AllenYolk>`_

中文版： :doc:`../cn/memopt`

Use ``spikingjelly.activation_based.memopt`` to reduce the activations saved during
SNN training. You can choose checkpoint boundaries manually or let
``optimize_memory`` search for them. The method combines gradient checkpointing
and spike compression, as described in the ICLR 2026 paper
`Towards Lossless Memory-efficient Training of Spiking Neural Networks via Gradient Checkpointing and Spike Compression <https://openreview.net/forum?id=nrBJ0Uvj7c>`_
(research implementation on `GitHub <https://github.com/AllenYolk/snn-gradient-checkpointing>`_).

Method Overview
++++++++++++++++++++++++

Memory Footprint Analysis
-------------------------

As shown in Fig. 1, the peak training memory cost of SNNs is far larger than that of ANNs with similar architectures. Intermediate features (light blue bars) account for more than 96% of SNN peak training memory for the models and configurations in Fig. 1; these features are cached during the forward pass so they can be reused in the backward pass when computing gradients. Reducing these saved features lowers training memory.

.. figure:: ../../_static/tutorials/memopt/memory-bar.png
	:width: 100%

	Fig. 1. Memory breakdown at the peak memory moment when training various ANNs and SNNs on ImageNet [#huang2026gc]_.

If we view a deep SNN as a stack of "weight-norm-neuron" modules (simply called "layers" below), the intermediate features can be divided into two parts:

1. Inputs: usually binary spike tensors. There are exceptions, such as floating-point network inputs or possible non-binary integers in SEW ResNet [#fang2021sew]_.
2. Internal states: intermediate results inside weights and normalization layers, as well as neuron internal states.

Gradient Checkpointing + Spike Compression
------------------------------------------

To reduce the memory footprint of internal states, we can apply gradient checkpointing (GC) [#chen2016gc]_ to every layer. Concretely, during the forward pass of layer :math:`l`, we only cache its input :math:`\mathbf{S}^{l-1}` together with the necessary weights; all internal states are discarded immediately after they are computed. During the backward pass of layer :math:`l`, we recompute the layer's forward using :math:`\mathbf{S}^{l-1}` and the weights to reconstruct internal states before computing gradients. Recomputation reduces saved intermediates; peak memory also includes inputs, parameters, gradients, and the active recomputation. We call a layer processed this way, which only caches inputs, a GC segment. Compared with a normal layer, a GC segment requires an extra forward pass, so training becomes slower.

Even with layer-wise gradient checkpointing, every layer's input still needs to be cached. Most deep SNN layers take binary spike tensors as their inputs, yet frameworks like spikingjelly store binary tensors using floating-point dtypes (``float32``, ``float16``, ...). This guarantees computational compatibility but wastes memory. To fix this, we perform lossless spike compression before caching each layer input: the binary floating-point tensor :math:`\mathbf{S}^{l-1}` is compressed into a compact representation :math:`\tilde{\mathbf{S}}^{l-1}` before caching; during recomputation, we decompress :math:`\tilde{\mathbf{S}}^{l-1}` to losslessly recover :math:`\mathbf{S}^{l-1}`. Experiments show that bit-based compressors (one bit per 0/1 value) offer the best balance between speed and compression ratio, so the automatic preset uses bit compression for binary inputs. Manual checkpoints leave compression disabled unless you supply a compressor.

Fig. 2(b) illustrates the forward/backward workflow after applying gradient checkpointing plus spike compression. Refer to Algorithm 1 in the original paper for more details [#huang2026gc]_.

.. figure:: ../../_static/tutorials/memopt/method.png
	:width: 100%

	Fig. 2. Method flowchart. Gray rectangles with dashed black borders denote GC segments [#huang2026gc]_.

Adaptive Adjustment of Checkpoint Structures
---------------------------------------------------------------

After applying per-layer gradient checkpointing and spike compression, the memory evolution within one training iteration looks like the orange curve in Fig. 3. Although the peak is already far lower than vanilla BPTT (blue curve), the global peak is still much higher than the temporary memory usage in other layers. Splitting critical GC segments reduces their size at the cost of caching more inputs. Reverting selected GC segments to normal layers increases temporary memory but speeds up training without raising peak memory. The procedure is:

1. Spatial splitting: Locate the GC segment corresponding to peak memory and split it spatially into two smaller segments. Repeat this until peak memory can no longer be reduced. See Fig. 2(c).
2. Temporal splitting: Locate the peak memory segment and split it along the time dimension into :math:`k` smaller segments. Repeat until no further memory reduction. See Fig. 2(d).
3. Greedy restoration: Measure the forward time of every GC segment and sort them in descending order. Try reverting each segment back to a normal layer. If peak memory does not increase after a restoration, keep it; otherwise undo the change.

See Algorithm 2 in the original paper for more details [#huang2026gc]_.

.. figure:: ../../_static/tutorials/memopt/curve.png
	:width: 100%

	Fig. 3. Memory usage during one training iteration of Spiking VGG on CIFAR10-DVS [#huang2026gc]_.

.. note::

    The search tries spatial splitting before temporal splitting because temporal splitting is not compatible with temporal parallelism, and it prevents kernel fusion across time steps (a kernel that originally fused :math:`T` steps must turn into :math:`k` kernels that each handles :math:`T/k` steps), which slows things down.

Usage Guide
++++++++++++++++++++++++

Choose an Entry Point
---------------------

``memopt`` has two entry points:

* Use ``checkpoint`` or ``checkpoint_module`` when you know which part of the
  network should be recomputed.
* Use ``optimize_memory`` when you want memopt to search for a checkpoint layout.

Start with manual checkpoints when possible. They are direct and require no
search. ``optimize_memory`` packages the paper's automatic strategy as an
optional high-level preset.

Set Checkpoints Manually
------------------------

Use :func:`checkpoint <spikingjelly.activation_based.memopt.checkpoint>` with a
function or any other callable:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = torch.nn.Linear(8, 4)
    x = torch.randn(2, 8, requires_grad=True)
    y = memopt.checkpoint(block, x)
    y.sum().backward()
    print(y.shape)  # torch.Size([2, 4])

For modules with neuron state or mutable buffers such as BatchNorm statistics,
use
:func:`checkpoint_module
<spikingjelly.activation_based.memopt.checkpoint_module>`:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = memopt.checkpoint_module(torch.nn.Linear(8, 4))
    x = torch.randn(2, 8, requires_grad=True)
    block(x).sum().backward()

``checkpoint_module`` preserves parameter objects, parameter names, and
``state_dict`` keys, so the same weights work before and after wrapping. It also
passes neuron state explicitly. Buffers such as BatchNorm running statistics are
updated once per forward call; backward recomputation does not update them again.

Compress Checkpoint Inputs
--------------------------

A checkpoint still has to save its inputs. If the first positional tensor is a
spike tensor, it can be compressed at the same time:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import memopt

    block = memopt.checkpoint_module(
        torch.nn.Linear(8, 4),
        compressor=memopt.BitSpikeCompressor(),
    )
    spikes = torch.randint(0, 2, (2, 8)).float().requires_grad_()
    block(spikes).sum().backward()

The built-in compressors cover the common storage formats:

* ``BitSpikeCompressor`` packs eight binary spikes into one byte.
* ``BooleanSpikeCompressor`` stores binary spikes as ``bool``.
* ``Uint8SpikeCompressor`` stores integer spikes representable as ``uint8``.
* ``SparseSpikeCompressor`` stores nonzero positions and suits very sparse binary
  spikes.

Bit, Boolean, and Sparse compression require values that are exactly zero or one.
Memopt does not validate values when you choose a compressor manually. Using one
of these compressors on ordinary floating-point activations changes the values.

Custom compressors must inherit ``SpikeCompressor`` and implement ``compress`` and
``decompress``. For example, when every input is an integer spike in the int16
range:

.. code-block:: python

    from spikingjelly.activation_based import memopt

    class Int16SpikeCompressor(memopt.SpikeCompressor):
        def compress(self, tensor):
            return tensor.short(), tensor.dtype

        def decompress(self, payload):
            tensor, dtype = payload
            return tensor.to(dtype)

Put per-call metadata, including shape, dtype, and device, in the payload rather
than on the compressor instance. This keeps one compressor safe to use from
concurrent calls.

Split Work Along Time
---------------------

``checkpoint_module`` can process a sequence in several temporal chunks:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import functional, memopt, neuron

    node = memopt.checkpoint_module(
        neuron.IFNode(step_mode="m"),
        chunks=2,
        chunked_args=(0,),
        time_dim=0,
    )
    x = torch.rand(4, 2, 8, requires_grad=True)
    y = node(x)
    y.sum().backward()
    print(y.shape)  # torch.Size([4, 2, 8])
    functional.reset_net(node)

Temporal chunking changes execution order. Use it only when processing chunks in
sequence preserves the module's behavior. Standard multi-step neurons carry state
between chunks and fit this model. Training BatchNorm, attention across time, and
operations that depend on whole-sequence statistics usually do not.

All chunked inputs must have the same nonzero temporal length, and ``chunks``
cannot exceed that length. Tensor outputs are concatenated along ``time_dim``.
Non-tensor outputs must be identical for every chunk.

Use the Automatic Preset
------------------------

:func:`optimize_memory <spikingjelly.activation_based.memopt.optimize_memory>`
modifies the model in place and returns the same object. On a CUDA device,
try it with two residual blocks:

.. code-block:: python

    import torch
    from spikingjelly.activation_based import layer, memopt, neuron

    class ResidualBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = layer.Linear(128, 128, step_mode="m")
            self.neuron = neuron.IFNode(step_mode="m")

        def forward(self, x):
            return x + self.neuron(self.conv(x))

    def split_residual(module):
        if isinstance(module, ResidualBlock):
            return module.conv, module.neuron
        return ()

    # Probe with representative non-binary inputs; all-zero inputs would enable spike compression.
    sample = torch.rand(4, 8, 128, device="cuda")
    model = torch.nn.Sequential(ResidualBlock(), ResidualBlock()).cuda()
    memopt.optimize_memory(
        model,
        targets=ResidualBlock,
        example_forward=lambda current: current(sample),
        level=3,
        checkpoint_budget="balanced",
        split_fn=split_residual,
        can_chunk=lambda module: isinstance(module, neuron.BaseNode),
    )

``example_forward`` should match real training in shape, dtype, device, and
training mode, and it must return at least one differentiable floating-point
tensor. The search only sees this run, so use a representative sample.

``level`` controls how far the search goes. Each level includes the one before it:

``0``
    Make no changes. ``example_forward`` is not required.
``1``
    Observe the first tensor input to each target and checkpoint the modules with
    the largest inputs first.
``2``
    Use ``split_fn`` to try several smaller checkpoints in place of one large
    checkpoint. Keep a split only when peak memory falls.
``3``
    Try temporal chunking on checkpoints for which ``can_chunk`` returns ``True``.
``4``
    Measure checkpoint forward cost and remove expensive checkpoints when doing so
    does not raise the current peak memory.

``checkpoint_budget`` controls how many level-1 candidates are selected.
``"speed"``, ``"balanced"``, and ``"memory"`` select 50%, 75%, and 100%
respectively, rounding the selected count up. Candidates are ordered by input
size, with model order breaking ties.

With ``compress=True`` (the default), every rank must observe strictly binary
inputs during the probe. If you supply ``can_compress``, a ``False`` result on
any rank rules out compression for that module's input.

For example, the CIFAR10-DVS probe uses zeros, but resized frames can contain
fractions and values above one. The example saves a reference to the first VGG
block and passes ``can_compress=lambda m: m is not first_block`` to preserve
those frames. Later blocks can still compress the spikes they receive.
Use ``--model.compress_x false`` to keep checkpointing and disable compression.

Return at least two non-overlapping registered descendants from ``split_fn``.
The search revisits them after accepting a split, so return ``()`` for modules
that cannot split further. Only the first module returned by ``split_fn`` can
inherit its parent's compression, and it must also qualify on its own.
Temporal splitting keeps the same compressor. ``can_chunk`` should only accept
modules that can safely split along time.

Levels 2-4 run forward and backward repeatedly. They are intended as a one-time
search before training and require both the model and sample on CUDA. After each
trial, memopt restores random-number state, buffers, neuron state, and existing
gradients. An OOM reverts the trial. Splits must reduce peak memory; removing a
checkpoint may keep the peak unchanged.

Distributed Training
--------------------

Call ``optimize_memory`` before wrapping the model with DDP or FSDP. With pipeline
parallelism, ``process_group`` must contain every DP and TP rank for the current
pipeline stage. All ranks must call the function in the same order. Memopt
combines their observations so every rank builds the same structure.

The built-in distributed Vision training path creates this group and exposes
``memopt_level``, ``memopt_checkpoint_budget``, and
``memopt_compress_inputs``. Input compression is enabled only when the model recipe
guarantees strictly binary candidate inputs. MCore training exposes the level and
budget settings, but its Transformer path checkpoints only predefined module
boundaries. It does not force spatial or temporal splitting into the Transformer.

Evaluation, prediction, generation, and model export omit training-time
checkpoint wrappers. Because ``checkpoint_module`` preserves ``state_dict``
keys, inference does not need a weight conversion step.

Neuron Execution and ``torch.compile``
---------------------------------------

Memopt does not change neuron execution. It works with device-based neuron
selection; validate training and backward with the actual model, dtype, and
distributed topology.

``memopt.checkpoint`` uses PyTorch's non-reentrant checkpoint.
The uncompressed, Boolean-compressed, and bit-compressed paths support
``torch.compile(..., fullgraph=True)``. Sparse payload size depends on the input
and may require dynamic shapes during compilation.

Binary and fused projections
----------------------------

Use memopt to reduce memory during ordinary Linear/Conv training. For binary
inputs or fused neuron projections, choose one of these functional interfaces:

* ``if_linear``/``lif_linear`` fuse neuron and Linear on CUDA FP32, returning
  projection output and final voltage. Input, initial state, weight and bias
  support first gradients; backward rematerializes spikes.
* ``packed_spike_linear`` consumes row-packed binary input with CUDA
  FP32/FP16/BF16 weights. Only weight and bias are differentiable.
* ``sparse_linear(strategy="sparse")`` consumes unpacked 2D binary CUDA input
  with FP32/FP16/BF16 support and input/weight/bias gradients. ``strategy``
  chooses the projection algorithm.

Built extensions use native CUDA; otherwise Torch reference equations run.
Native fused forward avoids materializing intermediate spikes, while the
reference path may still allocate them. The seven built-in surrogates support
fused fullgraph training; custom surrogates support eager only. CUDA example:

.. code-block:: python

    import torch
    import torch.nn.functional as F
    from spikingjelly.activation_based import functional, surrogate

    device = torch.device("cuda:0")
    x = torch.rand(2, 2, 8, device=device, requires_grad=True)  # [T, M, K]
    v0 = torch.zeros(2, 8, device=device, requires_grad=True)
    weight_t = torch.nn.Parameter(torch.randn(8, 4, device=device))  # [K, N]
    for project in (functional.if_linear, functional.lif_linear):
        y, v_final = project(x, v0, weight_t, surrogate_function=surrogate.ATan())
        gradients = torch.autograd.grad(y.sum() + v_final.sum(), (x, v0, weight_t))
        assert y.shape == (2, 2, 4) and all(torch.isfinite(g).all() for g in gradients)
    # Keep v_final for a continuous segment; reset explicitly for independent batches.

    binary = torch.randint(0, 2, (2, 9), device=device).float().requires_grad_()
    weight = torch.nn.Parameter(torch.randn(4, 9, device=device))  # [N, K]
    packed = functional.bit_pack_spike_dense(binary.detach())
    assert packed.shape == (2, 2)  # Each row pads independently to ceil(9/8) bytes.
    packed_y = functional.packed_spike_linear(packed, weight)
    sparse_y = functional.sparse_linear(binary, weight, strategy="sparse")
    torch.testing.assert_close(packed_y, F.linear(binary.detach(), weight))
    torch.testing.assert_close(sparse_y, F.linear(binary, weight))
    torch.autograd.grad(packed_y.sum(), weight)  # No gradient to the packed input.
    torch.autograd.grad(sparse_y.sum(), (binary, weight))

Fused ``weight_t`` is ``[K, N]``; packed/sparse ``weight`` is ``[N, K]``.
Caching transposed weights in training requires respecting parameter updates and
autograd; do not retain an expired graph. Flat ``bit_spike_compress`` uses one
least-significant-bit-first stream, whereas ``bit_pack_spike_dense`` pads each row.
They are not interchangeable, especially when row width is not divisible by 8.
memopt compressors independently manage saved tensors. See
:doc:`/APIs/spikingjelly.activation_based.functional.spike` for full constraints.

Measured Performance
--------------------

Reference results (2026-08-29, SpikingJelly 2.0.0rc1, RTX 4090):

Every configuration started in a new process and ran three times. Tables report the
median and the minimum-to-maximum range in parentheses.
Memory comes from ``torch.cuda.max_memory_allocated``, not reserved memory. The
single- and two-GPU measurements use different Vast.ai on-demand instances, so
each subsection gives its own software environment.

Simple Single-GPU Case
^^^^^^^^^^^^^^^^^^^^^^

The single-GPU model has three ``Linear-IF-Linear-IF`` blocks. Its FP32 input has
shape ``[T=16, N=512, C=512]``. The host used one 24 GiB RTX 4090 with PyTorch
2.11.0 and CUDA 12.8. Each run warms up for 10 steps and measures 50:

.. code-block:: bash

    CUDA_VISIBLE_DEVICES=0 python benchmark/benchmark_memopt.py \
        --model-kind block --T 16 --N 512 --C 512 \
        --warmup 10 --iters 50

.. list-table:: Single-GPU training results
    :header-rows: 1

    * - level
      - peak memory (MiB)
      - versus level 0
      - time per step (ms)
      - one-time search (ms)
    * - 0
      - 462.3
      - --
      - 48.9 (47.9--50.3)
      - --
    * - 1
      - 249.3
      - -46.1%
      - 93.5 (66.5--95.1)
      - 66.4
    * - 2
      - 249.3
      - -46.1%
      - 66.5 (65.5--67.0)
      - 833.2
    * - 3
      - 249.3
      - -46.1%
      - 66.8 (65.4--67.5)
      - 684.9
    * - 4
      - 248.8
      - -46.2%
      - 60.1 (59.8--60.3)
      - 1687.5

Deeper spatial and temporal searches did not reduce memory further on this
workload. Level 4 reduced the median step time from level 1's 93.5 ms to 60.1 ms
at the same memory level. Search runs once inside ``optimize_memory`` and is not
included in step time.

Two-GPU Case
^^^^^^^^^^^^

The distributed host had two 24 GiB RTX 4090 GPUs without NVLink. Its software
stack was PyTorch 2.13.0+cu130, CUDA 13.0, and NCCL 2.29.7. The workload is DDP2
SEW-ResNet34 with BF16, ``T=4``, and random synthetic 224 × 224 inputs.
Calibration started at a local batch of 64 and increased it in steps of eight.
The baseline peak was 9.71 GiB at batch 72 and 10.75 GiB at batch 80, so the
formal runs use a local batch of 80 and global batch of 160.

Each run executes 60 steps, discards the first 10 for timing, and measures the
remaining 50. The baseline uses ``memopt_level=0``. The memopt run uses level 1
with its default memory budget. The default ``ADD`` residual does not guarantee
strictly binary block inputs, so this model does not apply bit compression:

.. code-block:: bash

    torchrun --standalone --nproc-per-node=2 benchmark/vision_distributed.py \
        --model sew-resnet34 --dataset synthetic --data-parallel ddp \
        --precision bf16 --time-steps 4 --image-size 224 --classes 1000 \
        --batch-size 80 --samples 9600 --workers 0 \
        --max-steps 60 --timing-warmup-steps 10 --memopt-level 1

Change the final argument to ``--memopt-level 0`` to reproduce the baseline.

.. list-table:: Two-GPU DDP training results
    :header-rows: 1

    * - configuration
      - peak memory per GPU (GiB)
      - versus baseline
      - total throughput (images/s)
    * - baseline
      - 10.75 (10.75--10.75)
      - --
      - 595.3 (594.0--595.6)
    * - memopt level 1
      - 6.20 (6.20--6.20)
      - -42.3%
      - 482.8 (481.6--486.6)

The baseline and memopt loss matched in all three runs. Level 1 reduced peak
allocated memory per GPU by 42.3% and reduced total throughput by 18.9%. These
changes belong to this workload. Rerun the benchmark with the real model,
inputs, and topology before a full training job.

Choose an interface
-----------------------------

.. list-table::
    :header-rows: 1

    * - Task
      - API
    * - Recompute a callable, optionally compressing its input
      - ``checkpoint(..., compressor=...)``
    * - Recompute a module, optionally in temporal chunks
      - ``checkpoint_module``
    * - Search for checkpoint boundaries
      - ``optimize_memory``
    * - Define spatial splits for the search
      - Pass ``split_fn`` to ``optimize_memory``


.. [#huang2026gc] Huang, Y., Fang, W., Hao, Z., Ma, Z., & Tian Y. (2026). Towards Lossless Memory-efficient Training of Spiking Neural Networks via Gradient Checkpointing and Spike Compression. The Fourteenth International Conference on Learning Representations.
.. [#fang2021sew] Fang, W., Yu, Z., Chen, Y., Huang, T., Masquelier, T., & Tian, Y. (2021). Deep residual learning in spiking neural networks. Advances in neural information processing systems, 34, 21056-21069.
.. [#chen2016gc] Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training deep nets with sublinear memory cost. arXiv preprint arXiv:1604.06174.
