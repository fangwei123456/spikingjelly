# 变更日志 | Changelog

Changes since `2.0.0.dev0`. For older releases, see
[bugs.md](https://github.com/fangwei123456/spikingjelly/blob/master/bugs.md) and the
[legacy documentation](https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/).

## Unreleased

### Changes

#### Installation

- Removed the root `requirements.txt`. Run `uv pip install -e .` from the repository root to install the dependencies declared in `pyproject.toml`.

#### spikingjelly.activation_based.base

- `MemoryModule.functional_forward` now takes the entire nested state tuple. Replace local-only tuples with `tuple(base.extract_memories(module))` after resetting the network.
- State enumeration and replay reject multiple paths to one stateful instance. Use distinct modules and share their parameters instead.
- `MultiStepModule` defaults to `"m"` and rejects `"s"`. If both modes are needed, wrap the original single-step layers in `StepModeContainer`.
- `functional.set_step_mode` skips the children of containers that schedule them internally.
- `to_functional_forward` follows PyTorch module calls, including hooks and overrides. Use a custom `forward` to unpack multiple arguments between sequential layers.
- `MemoryModule` rejects ordinary container memories. Register independent states separately or store a tensor history in `base.TensorQueue`.
- Registration fixes whether a memory is a queue. Register `base.TensorQueue()` for an empty history and reserve `None` for lazy tensor initialization.
- `extract_memories` and `load_memories` copy queue containers while retaining tensor references. Use `module.queue` for live edits.

#### spikingjelly.activation_based.layer

- Containers now check single-step mode through ordinary nested blocks. Set `functional.set_step_mode(block, "s")` before wrapping the block.
- Recurrent containers reject mismatched feedback shapes from the first step. Use `LinearRecurrentContainer` for different input and output widths.
- Recurrent containers and `DropConnectLinear` include child states in explicit calls and reject unsupported keyword arguments.
- `DropConnectLinear.reset()` now clears only the masks. Use `functional.reset_net(module)` to reset the activation too.
- **Breaking change** — Replace `OTTTSequential`, `OTTTLIFNode` and spike/trace helpers with `nn.Sequential` and `layer.OTTTProjLIF(projection)`. Each projection traces its own input, so BatchNorm and dropout run once per step.
- Added `layer.DPETProjLIF` for soft-reset LIF projections with per-sample trace decay and a batch-shared bias trace.

#### spikingjelly.activation_based.ann2snn

- TD accumulators reject scalar placeholders. Pass tensors or `None`, and keep SpikeZIP step counters as integers.
- Use `functional.reset_net(op)` between independent sequences. Local `reset()` leaves child states intact in SpikeZIP attention and `TDMultiheadAttention`.
- SpikeZIP attention resumes cumulative products and static inputs across chunks. Reinitialize converted ViT runtime states for the token counter and pass nonempty sequences.
- Native `TDMultiheadAttention.functional_forward` returns `((out, None), next_states)`.
- `TDMultiheadAttention` now inherits from `MemoryModule` directly. Replace `op.x_cum` with `op.attention.x_cum` and include MHA explicitly in `TDModule` type checks.
- The first four `TDMultiheadAttention` slots (`q_cum`, `k_cum`, `v_cum`, `y_cum`) gained the `attention.` prefix without changing flat order.
- TD MHA bypasses child forward hooks. Attach hooks and checkpointing to the whole MHA.
- Built-in multi-input `TDModule` subclasses store cumulative inputs separately and expose `x_cum` as a read-only property. Unpack the old tuple before `y_cum` when restoring initialized explicit states.
- Custom multi-input `TDModule` subclasses must now declare `input_memory_names` in positional input order, for example `("a_cum", "b_cum")`.

#### spikingjelly.activation_based.memopt

- `optimize_memory` accepts `can_compress` to exclude individual modules from input compression.
- After a spatial split, only the first module returned by `split_fn` can inherit the parent's compression.

#### spikingjelly.activation_based.learning

- Call `functional_forward` on STDP, MSTDP and MSTDPET learners to compute updates without clearing monitor records or writing weight gradients.
- SLTT, OTTT and DPET support explicit state transitions inside recurrent containers. Pass the full subtree state from `base.extract_memories`.
- **Breaking change** — `learning.FPTTRegularizer` replaces `fptt_online_training_init_w_ra` and `fptt_online_training`. Run both backward passes in your training loop and checkpoint the regularizer with the optimizer.
- **Breaking change** — Removed `ottt_online_training`. Loop over time steps, call `backward()` and `functional.detach_net(model)` each step, and update weights per step or once per sequence.

#### spikingjelly.activation_based.neuron

- Simple IF and LIF support native explicit states. Override `single_step_functional_forward` when customizing charge, fire or reset methods.
- FlexSN now uses its registered static tensors by default in `single_step_functional_forward` and `multi_step_functional_forward`.

#### spikingjelly.datasets

- SpikingJelly now installs `rars` by default so `ESImageNet` can extract multipart archives without a system unpacker.
- Added `I2EDataset` for loading and decoding Hugging Face I2E datasets.
- Hugging Face `datasets` (`>=5,<6`) is now a required dependency.
- `ESImageNet` rejects `split_by="time"` with eight or more frames, even for cached data. Use `custom_integrate_function` to preserve the eight original steps.
- For multiple frames, `cal_fixed_frames_number_segment_index` emits a `RuntimeWarning` when the time interval rounds down to zero and all events go to the last frame.

#### spikingjelly.activation_based.examples

- The online learning example trains SLTT, OTTT, DPET and FPTT on CIFAR-100 with VGG11 and supports resuming from an epoch checkpoint.
- The `rl` extra installs Gymnasium and the dependencies for CartPole, Atari, MuJoCo and Box2D examples. Use MuJoCo v5 environment IDs for SAN training and evaluation.
- Reinforcement learning examples bootstrap from the final observation on timeouts and stop bootstrapping on termination.
- The `speech` extra installs audio decoders for the Google Speech Commands example, which now computes its confusion matrix with NumPy.
- DSQN shares frames between replay entries. Use `np.asarray(obs)` to convert the environment's four-frame tuple to a `(4, 84, 84)` array.

#### spikingjelly.activation_based.encoding

- Added the I2EEncoder image-to-event encoder with directional difference kernels and
  separate positive and negative spike channels.

#### spikingjelly.activation_based.functional

- Conv1d and Conv2d STDP now use matrix products to speed up most updates, with possible differences in floating-point rounding.

#### spikingjelly.activation_based.model

- **Breaking change** — `Spikformer` now returns time-averaged logits shaped
  `[N, num_classes]` for images and sequences. Replace `model(x).mean(0)` with
  `model(x)` to preserve the batch dimension.
- Default OTTT VGGs pair hidden projections with LIF neurons and use ordinary readout gradients. Convert legacy parameter keys before loading weights.

#### spikingjelly.activation_based.nir_exchange

- Experimental NIR export supports single-step recurrent IF and LIF networks.
- `export_to_nir(..., fuse_bn=True)` folds BatchNorm directly after Conv1d or Conv2d in evaluation mode.
- NIR exchange supports uniform whole-step delays, sum pooling and elementwise scaling in both directions.
- NIR export converts adaptive average pooling with uniform windows and strides and skips Identity and evaluation-mode dropout.
- Single-layer NIR exports now save a complete graph, and importing a standalone node returns a graph module with explicit state.

#### spikingjelly.activation_based.op_counter

- `BaseCounter` and `ModuleCounter` now preserve fractional increments. Return `tensor.item()` for a scalar tensor or use `int()` to keep truncating each increment.
- Declare `metric_names` on a counter subclass to sum several metrics separately. `get_total(scope)` returns totals for one module and defaults to `"Global"`.
- The energy tutorial compares five estimators on three trained MNIST spiking stages and includes weights and a summary for 2, 4 and 8 steps.
- **Breaking change** — `NeuronStateCounter`, `NeuromorphicMemoryAccessCounter` and `SpikeSimCounter` now return named totals. Read `get_total()[metric]` or `get_counts()[scope][op][metric]` and return dictionaries from custom rules.
- `NeuroMCEnergyProfiler` no longer inherits from `ModuleCounter`. Use its profiling context to collect forward, backward and optimizer costs.
- **Breaking change** — `SimpleEnergyProfiler` replaces `mac_counter`, `ac_counter`, `synop_counter` and `memory_counter` with `counter`. Use `profiler.counter.get_total()` for raw totals and `profiler.counter.get_counts()` for per-operator counts.

### Fixes

#### spikingjelly.activation_based.quantize

- `clamp_by_linear` returns zeros instead of `nan` for constant inputs whose magnitude or precision rounded the default `eps` away, and no longer overflows on small integer types.

#### spikingjelly.activation_based.encoding

- Linear `LatencyEncoder` uses FP32 for FP16 and BF16 inputs to prevent low-precision
  rounding from shifting spikes or producing out-of-range firing times.

#### spikingjelly.activation_based.base

- `Delay`, `MaskedPSN` and `SlidingPSN` queues now follow module device and dtype conversions and stay independent across DataParallel replicas.
- `to_functional_forward` and checkpoint recomputation preserve the original queue objects when restoring module state.
- `MemoryModule.detach()` detaches tensors and `TensorQueue` histories out of place, truncating backpropagation without changing caller-owned tensors or views.

#### spikingjelly.activation_based.memopt

- `optimize_memory` probes preserve shared memory tensors and shared buffers, restore lazy states and protect gradient history even when the example forward raises.

#### spikingjelly.activation_based.learning

- FPTT replay starts from the step's incoming memories and restores registered state and voltage history even on failure.
- FPTT clears stored auxiliary gradients for frozen parameters so they cannot affect updates after unfreezing.
- FPTT copies auxiliary gradients before in-place clearing and sums the penalty across parameter elements. Retune `alpha` if you used the per-tensor mean.

#### spikingjelly.activation_based.functional

- `fuse_conv_bn_eval_modules` fuses pairs inside single-step `StepModeContainer` blocks, restores memories and removes temporary FX constants even if tracing fails.
- `t_last_seq_to_ann_forward` and `TLastSeqToANNContainer` accept random modules such as `nn.Dropout` in training mode, drawing independent values at each time-step.

#### spikingjelly.activation_based.layer

- `BatchNormThroughTime1d/2d/3d` raise `ValueError` naming `T` when more than `T` time-steps arrive without `reset()`, instead of `IndexError`.
- `VotingLayer` raises `ValueError` when the last dimension is not a multiple of `voting_size` instead of silently ignoring the remaining inputs.
- `DropConnectLinear` raises a clear `ValueError` for training inputs that are not `[B, in_features]`.
- `ConvTranspose1d`, `ConvTranspose2d` and `ConvTranspose3d` accept the `output_size` argument of their `torch.nn` counterparts in single-step and multi-step modes.

#### spikingjelly.activation_based.lynxi_exchange

- Lynxi IF and LIF neurons now start at the configured `v_reset`, LIF neurons leak toward it, and converted `BatchNorm2d` layers preserve `track_running_stats`.

#### spikingjelly.activation_based.nir_exchange

- Initial NIR feedback follows the input dtype and device.
- NIR export follows symlinks and atomically replaces the target, even for read-only files when POSIX directory permissions allow.
- NIR export preserves registered memories and voltage traces and keeps FX tensor constants off the original model.
- In-memory NIR exchange keeps model and graph weights independent.
- NIR import preserves input decay near one-step LIF time constants and accepts rounded one-step CubaLIF time constants.
- NIR export rejects invalid PLIF decay values and non-finite timing parameters before writing a file.
- NIR export rejects incorrect Conv2d output shapes, shared stateful layers, flattening across the batch and additions that would change results.
- NIR exchange rejects ambiguous inputs and outputs, and import rejects explicit delays on feedback paths to avoid an extra time step.

#### spikingjelly.activation_based.profiler

- Hook-based profilers accept a single model or module class, skip modules without a timed call left after `warmup` instead of dividing by zero, and no longer print an `AttributeError` after a failed constructor.

#### spikingjelly.activation_based.op_counter

- Simple Energy, Lemaire and logical memory count each supported projection once, including functional calls. Recompute affected comparisons.
- Simple Energy accepts unpriced operations such as standalone multiplication, division, comparisons and casts. Missing parameter reads still trigger warnings, including reads through views.
- Network MACs, ACs and SynOps exclude neuron state updates, including standalone arithmetic in neuron hooks. Recompute affected counts and Simple Energy estimates.
- Network counters track linear projections and their backward matrix products inside neurons and forward hooks.
- Backward counts stay with the branch that produced each gradient, even when branches share inputs or weights.
- Binary matrix products count pairs of ones without rounding or overflow, and binary residuals count active inputs after broadcasting. Recompute affected SynOps, ACs and Simple Energy estimates.
- `NeuronStateCounter` tracks state operations in `SimpleIFNode` and `SimpleLIFNode`. Logical memory and Simple Energy count one voltage read and write per step.
- FLOP and ideal memory counters cover registered IF and LIF forward operators, inference-mode matrix products, scaled dot-product attention, LayerNorm, softmax, 3D average pooling and views.
- The raw counters now handle native linear backward and count only the requested gradients.
- Simple Energy skips backward work and returns partial estimates by default. Strict mode raises `RuntimeError` for incomplete, empty or interrupted reports.
- Energy reports identify which papers or simulator revisions supply each model's equations or unit costs in `model_info`.
- Simple Energy, Lemaire and logical memory skip checkpoint replay during backward.
- Logical memory reports unresolved linear bias reads. Simple Energy and Lemaire skip bias reads when `beta=0`.
- Simple Energy includes training-time OTTT and DPET projections. Ignoring the projection preserves neuron state traffic.
- Lemaire warns about scaled linear projections and scaled bias additions, or rejects them in strict mode.
- Lemaire sizes activation and potential buffers for one batch and counts dense convolution kernel addresses per sample. Recompute affected estimates.
- Lemaire, Simple Energy and logical memory now count `Linear` bias reads in `TLastSeqToANNContainer`.
- Lemaire accepts `Flatten`, `Unflatten`, `Identity` and eval-mode dropout in strict mode.
- Lemaire requires OTTT and DPET pairs in eval mode and warns about omitted projection energy in training mode with `strict=False`.
- SpikeSim counts functional `conv2d` calls in eval mode with gradients disabled and `groups=1`, using separate stages for different convolution geometries.
- SpikeSim checks the IF/LIF requirement for `node(x)` and `node.functional_forward(...)` on the profiling thread, skipping unused neurons.
- `ActiveModuleTracker` ignores module calls on other threads when assigning operations to layers.
- Simple Energy no longer warns or fails on unpriced `PoissonEncoder` sampling.
- FLOP, memory and arithmetic counters recognize native inference projections and BatchNorm. Grouped convolution FLOPs reflect the requested gradients.
- Roofline counters charge for reshapes and `to` conversions only when they copy data.
- Empty reductions contribute zero additions to `ACCounter` and Simple Energy.
- `ModuleCounterMode` stops counting backward hooks when their original context exits, even for retained graphs.
- `NeuronStateCounter` counts initial state in each layer, excludes temporary zero tensors and honors `extra_state_rules` for registered CPU and CUDA neuron operators.
- NeuroMC counts module and functional linear and convolution operations and their gradients once. Reports use ATen names, effective batch sizes and `source="trace"` for soma forward events.
- NeuroMC limits MAC reductions, input-gradient partial sums and weight-gradient input reuse to each convolution group.
- NeuroMC v3 counts binary IF/LIF and their Simple variants through module calls and `functional_forward`, including voltage gradients, and rejects unsupported neurons.
- NeuroMC v3 corrects register transfers, strided convolution gradients, packed BatchNorm and Adam/AdamW costs. Recompute affected estimates before comparing them with older reports.
- NeuroMC rejects transposed convolutions and pairs each BatchNorm gradient with its own forward, including repeated calls and selective backward.
- `ActiveModuleTracker`, Simple Energy, logical memory and Lemaire now observe `node.functional_forward(...)` for neuron scopes and state traffic.
- Lemaire and SpikeSim reject `LIAFNode`, `ILIFNode` and `spiking=False` surrogates; Lemaire now supports `SimpleIFNode` and `SimpleLIFNode`.
- `estimate_neuromc_runtime_energy` exempts loss-owned backward nodes (such as `CrossEntropyLoss` and `L1Loss`) and preserves multi-step dimensions for `tdBN` and `TEBN`.
- `NeuroMC`, `MACCounter`, `ACCounter` and Simple Energy now handle CUDA `aten.cudnn_batch_norm`.
- `ConvTranspose` counts exclude clipped padding taps, `NeuronStateCounter` ignores backward ops, and scaled binary `addmm` reports zero SynOps.
- `LemaireEnergyProfiler` rejects empty or interrupted contexts in strict mode and ignores `repeat` and scalar reads.
- `SpikeSimEnergyProfiler` rejects re-entrant contexts, and `NeuroMCEnergyProfiler` keeps its bound model across contexts while ignoring `repeat`.
- `FlopCounter` and `MemoryAccessCounter` cover `relu_`, `silu_`, 3D max pooling, `silu`, `gelu`, `embedding` and `GroupNorm` forward and backward.
- `op_counter` handles `aten.matmul.default` in inference mode, recognizes `ActivationAwareIFNode` state updates, and excludes explicit `functional_forward` calls from `NeuronStateCounter`.
- `DispatchCounterMode`, `FunctionCounterMode` and `ActiveModuleTracker` reject re-entry, energy profiler hooks ignore other threads, and Lemaire keeps `write_out_bytes` for dense projections not feeding a neuron.
- Binary convolutions and NeuroMC `Linear` backward work on Apple MPS, `MemoryAccessCounter` includes BatchNorm eval running statistics, and NeuroMC rejects partial reports after errors and supports `Adam`/`AdamW` subclasses.

#### spikingjelly.activation_based.neuron

- DSR and GatedLIF reject single-step assignment.
- Neuron `MemoryModule` classes reject surrogate functions and LIAF activation callbacks that own temporal state.
- Each neuron now creates its own default surrogate. Pass the same object explicitly to share it across neurons.
- `MPBNLIFNode` with `learnable_vth=True` and soft reset (`v_reset=None`) now subtracts the learned firing threshold in training, eval and folded inference, which changes the forward pass and the gradient of `a` for existing models.
- Folded `MPBNLIFNode` with `learnable_vth=True` and soft reset broadcasts the per-channel threshold correctly for convolutional inputs.
- Fixed residual normalization for `MPBNLIFNode` with soft reset (`v_reset=None`) and a fixed threshold (`learnable_vth=False`) when using `re_parameterize_v_threshold(normalize_residual=True)`.
- ILC neurons no longer modify their input sequence in place, and ILC and noisy neurons accept `v_reset=None` (soft reset) instead of failing at initialization.
- `DSRIFNode`, `DSRLIFNode` and `GatedLIFNode` raise `ValueError` for input sequences whose length differs from `T`, instead of failing in backward, raising `IndexError` or truncating the output.
- Noisy neurons raise `ValueError` for input sequences shorter than `T` instead of `IndexError`.
- `ActivationAwareIFNode`, `STBIFNode`, `SynapseFilter`, `CubaLIFNode` and the STA Transformer’s spike encoder now raise `ValueError` on shape changes without reset; the encoder preserves state across dtype or device changes.
- On CPU, IF, LIF, PLIF, QIF, EIF and Izhikevich neurons validate `tau`, thresholds and the surrogate `alpha` like CUDA, and explicit `neuron_storage` training rejects a non-positive `alpha`.
- CUDA `FlexSN` modules can be first called under `torch.compile` instead of failing on fake tensors; with Torch 2.11 and later this includes `fullgraph=True`.
- CUDA `FlexSN` Triton kernels round halves to even like `torch.round`, and cores with infinite or NaN constants compile instead of failing with `NameError`.
- Multi-step CUDA `FlexSN` calls use Torch/HOP for input dtypes unsupported by the Triton runtime, including `torch.float64`.
- `GatedLIFNode` draws its initial gates from Torch's generator, so `torch.manual_seed` makes them reproducible; seeded values differ from earlier releases.
- `SimpleLIFNode` accepts `v_reset=None` (soft reset) like `LIFNode` instead of raising `TypeError`.
- `SlidingPSN` requires `k > 0` and now preserves input history across multi-step calls, so chunked execution matches a full sequence. Call `reset()` between independent sequences.
- `DSRIFNode`, `DSRLIFNode` and `PSN` print their settings without stray commas; the DSR nodes also show `step_mode`.

#### spikingjelly.activation_based.rnn

- Spiking RNNs now create a separate default `Erf` surrogate for each cell across layers and directions.

#### spikingjelly.activation_based.layer

- `LinearRecurrentContainer` prints its settings without a leading comma.

#### spikingjelly.activation_based.examples

- The CIFAR10-DVS memopt example preserves non-binary input frames during checkpointing and stops spatial splitting at each VGG block's children.
- A2C and spiking A2C now weight each action by its own advantage in the policy loss.
- Importing CartPole examples preserves the caller's random seeds and cuDNN settings.
- `SubprocVecEnv` rejects mismatched action counts before any worker advances, preventing hangs.
- ILC-SAN and Noisy-SAN save a best checkpoint even for short or negative-reward runs, and support CPU evaluation with `--start_model_idx`.
- ILC-SAN and Noisy-SAN save actor weights and normalization statistics together in each `.pt` checkpoint. For direct loading, read `state_dict`, `mean` and `var` from the file.
- ILC-SAN training honors `--device_id`, and Noisy-SAN resets its reward-based noise penalty for each model.
- DSQN computes the mean maximum Q value over exactly `EVAL_LEN` steps, even when the last episode ends later.
- DSQN stops at `--frame_num` even mid-episode and replaces checkpoints only after a successful write.
- `common.train_classify.Trainer` stores `args` as a dict and reloads its dataset cache, so `--resume` and `--cache-dataset` work with PyTorch's `weights_only` default.
- Resumed `Trainer` runs keep the best test accuracy and can extend `--epochs`, following the learning-rate schedule of the new horizon instead of failing after the first epoch.
- `common.train_classify.Trainer` rejects unknown `--lr-scheduler` and `--lr-warmup-method` names with a clear error instead of a later `TypeError`.
- `conv_fashion_mnist`, `classify_dvsg` and `rsnn_sequential_fmnist` default `-opt` to `sgd`.
- `train_flexsn_compile` builds its FlexSN model instead of rejecting the captured surrogate module.
- `spiking_lstm_text` saves a `state_dict`, so its test mode loads the trained model; retrain models saved by earlier versions.
- `spiking_lstm_text` normalizes each confusion-matrix row and saves figures before showing them.
- `cifar10_r11_enabling_spikebased_backpropagation` samples Poisson input at every time-step, supports `-T 1`, and `--pretrained` loads both the authors' checkpoint and its own saved best model.

#### spikingjelly.activation_based.ann2snn

- `RateCodingRecipe` and `LocalThresholdBalancingRecipe` with `fuse_flag=True` skip Conv-BatchNorm fusion for convolution modules called more than once, which changed the outputs of the other calls.
- `TDMultiheadAttention` now accepts both arguments and ignores `attn_mask` when `is_causal=True`.
- `TransformerTDEquivalentRecipe` and `STATransformerRecipe` convert `MultiheadAttention` outputs taken with `[0]`, as they already did for `out, _ = attn(...)`.
- Single-step `TDScaledDotProductAttention` restarts its output accumulator when an input shape changes, like the multi-step path, instead of subtracting the previous output.

#### spikingjelly.datasets

- `SpeechCommands` builds training sample weights when labels are not `0..K-1`, such as `_silence_` mapped to 0, instead of raising `IndexError`.
- `Bullying10kClassification` sorts categories and files before its every-fifth-file test split, so the split no longer depends on the file system. Delete `events_np/` and frame directories to rebuild it.
- NAV Gesture keeps every accepted event instead of dropping one trailing event per out-of-order timestamp. Check that `navgesture-walk.zip` or `navgesture-sit.zip`, which SpikingJelly cannot download, is in `download/`, then delete `events_np/` and frame directories to rebuild them.
- `create_sub_dataset(use_soft_link=True)` copies files when Windows denies the symlink privilege, like the dataset builders, and its debug summary counts copies separately from links.
- **Breaking change:** SHD and SSC frame datasets now use HDF5 labels. Reuse existing frame caches and [remap old frame checkpoint outputs](https://spikingjelly.readthedocs.io/zh_CN/latest/APIs/spikingjelly.datasets.shd.html#shd-frame-labels) before evaluation.
- `play_frame` and `save_as_pic` clip pixel values to `[0, 1]`, so large event counts no longer wrap around to dark pixels.
- Fixed-duration integration returns one frame for simultaneous events in general and SHD/SSC datasets. `integrate_events_by_fixed_duration` rejects non-positive durations.

#### spikingjelly.activation_based.model

- OTTT VGG models support `fc_hw` for lightweight classifiers and raise `ValueError` for non-`None` values with full classifiers.
- SpikeDHS `newFeature.get_params` returns the non-BatchNorm parameters in its second list instead of putting every parameter in the first.
- SEW-ResNet `Bottleneck` blocks now compute `IAND` as `shortcut * (1 - residual)`, which can change outputs when reusing weights trained with `IAND`.

#### spikingjelly.activation_based.functional

- `kernel_dot_product(kernel="gaussian")` accepts `x` and `y` with different numbers of rows, like the other kernels.
- With explicit neuron precision, `if_multi_step` and PLIF inference no longer allocate the full voltage sequence when `store_v_seq=False`, like `lif_multi_step`.
- `kernel_dot_product(kernel="gaussian")` computes float32 distances in float64 on CPU and CUDA, which reduces cancellation for large, close inputs.

#### spikingjelly.activation_based.lava_exchange

- `CubaLIFNode` copies tensor decays without a `UserWarning`.

#### spikingjelly.activation_based.distributed

- `ChannelShardBatchNorm1d` and `ChannelShardBatchNorm2d` accept `momentum=None` in evaluation and without running statistics, like `torch.nn.BatchNorm2d`.

## 2.1.0 - 2026-11-26

### Neuron interfaces

#### spikingjelly.activation_based.neuron

- Production neurons implement single-step and multi-step dynamics independently; the Simple family applies single-step overrides at every time step.
- Voltage recording no longer changes sequence dispatch; custom production subclasses must implement their sequence transition independently.

#### spikingjelly.activation_based.functional

- Added explicit-state multi-step functions for LIAF, RAF, KLIF, CUBA-LIF, CLIF, and ternary IF/LIF neurons.

Minor releases may require migration; see the [upgrade guide](https://spikingjelly.readthedocs.io/zh_CN/latest/tutorials/en/migrate_from_legacy.html) before upgrading from 2.0.0.

### Fixes

#### spikingjelly.activation_based.layer

- `DropConnectLinear` preserves parameter gradients during invariant online training. Reinitialize old explicit invariant states and use `_sample_masks` to customize invariant mask sampling in subclasses.
- `DropConnectLinear` inference handles zero-variance outputs, including silent spikes and zero drop probability.
- `WSConv2d` honors `padding_mode` (`reflect`, `circular`, `replicate`) instead of always zero-padding.

#### spikingjelly.activation_based.neuron

- LIAF returns its continuous activation in sequence mode, and OTTT/SLTT consistently reject multi-step execution.
- `GatedLIFNode` preserves feature and one-dimensional sequence layouts instead of adding spatial axes or misaligning channel parameters.
- `BaseNode` subclasses reject mismatched state shapes instead of silently reinitializing them. Call `functional.reset_net` before changing input shape, or supply matching explicit states.
- `FlexSN` keeps independent final states when storing HOP or Triton state sequences, allowing `functional.detach_net` to work.
- `FlexSN.functional_forward` defaults to registered static inputs, enabling functional conversion and checkpointing while preserving explicit overrides.
- Cold FlexSN CUDA tracing uses deterministic gradient probes and isolates saved-tensor hooks, preserving checkpoint recomputation.
- `FlexSN` builds Triton kernels for cores that call `Tensor.detach()` on Torch 2.14 and later instead of silently running without them.

#### spikingjelly.activation_based.nir_exchange

- NIR exchange imports without its optional dependencies and reports an installation command when import/export is called without them.
- `export_to_nir` names called unsupported leaves and built-in atomic step layers, preserving model and container tracing errors; untraceable built-in layers fail immediately.

#### spikingjelly.activation_based.memopt

- Module checkpointing preserves gradients to differentiable buffers while isolating buffer updates during recomputation.
- Non-leaf buffer commits preserve autograd source tensors and shared bindings instead of modifying sources in-place.

#### spikingjelly.activation_based.precision

- BF16 capability detection queries non-CUDA accelerator backends instead of rejecting them unconditionally.

#### spikingjelly.activation_based.op_counter

- `FlopCounter` and `MemoryAccessCounter` cover more ATen operations used by supported models, including adaptive pooling, nearest-neighbor interpolation backward, dropout, and cuDNN batch normalization.
- `FlopCounter` counts batch-norm backward without affine parameters and `MemoryAccessCounter` counts `logical_not` as a unary op, instead of raising even with `strict=False`.
- `ACCounter` counts out-of-place `sigmoid` like `sigmoid_` instead of as zero.
- `MemoryAccessCounter` reads the indices in max-pooling backward instead of the pooled input, so backward totals with `MaxPool2d` change.

#### spikingjelly.datasets

- Dataset file links fall back to copies when Windows denies symlink privileges, using additional disk space.
- Lambda-based frame integration uses the `lambda` cache directory on Windows; specify distinct directory names for different functions.
- `CIFAR10DVSTEBNSplit` reports interrupted split creation instead of loading partial results; remove the partial split directories and marker before retrying.
- Time-based fixed-frame integration handles empty intervals and ends each frame where
  the next one starts, so float events on a boundary are counted once; integer
  timestamps give unchanged frames.
  Delete cached `frames_number_*_split_by_time` folders to rebuild them with the fix.
- `SpikingHeidelbergDigits` and `SpikingSpeechCommands` time-split frames no longer
  raise `IndexError` on silent intervals or drop or double-count boundary events.
- `SpikingSpeechCommands` downloads the SSC train/valid/test archives instead of the
  SHD ones, so automatic download no longer fails on the missing `ssc_*.h5` files.
  A root prepared earlier or by `SpikingHeidelbergDigits` now raises a clear error; use
  a separate, empty root for SSC.

#### spikingjelly.activation_based.encoding

- `PoissonEncoder` no longer emits spikes for zero-probability FP16/BF16 pixels;
  seeded spike sequences can change when random draws equal input probabilities.
- `LatencyEncoder` evaluates logarithmic firing times without exponential overflow
  for long periods and low-precision inputs, including binary integer inputs.
- `WeightedPhaseEncoder` outputs spikes in the input floating-point dtype instead
  of the global default dtype, allowing direct use with layers of matching dtype.

#### spikingjelly.activation_based.functional

- CLIF Triton Sigmoid gradients match Torch's stable tail calculation, preserving representable low-precision gradients.
- `reset_net` traverses the current network on every call, fixing resets after module changes; reuse `collect_reset_modules` snapshots with `reset_collected_modules` for fixed structures.
- Removed `invalidate_reset_cache`. Delete its imports and calls; after model changes, rebuild explicit snapshots with `collect_reset_modules`.
- CUDA IF, LIF and PLIF accelerate matching FP16/BF16 inputs and states with FP32 accumulation per call. Rounding can change spikes near threshold.
- Explicit `SJ_*_CUDA_IMPLEMENTATION=torch` accepts profiles requiring Torch reference execution, including custom surrogates and non-FP32 states.
- `kernel_dot_product` evaluates low-precision Gaussian distances in FP32 and retains FP32 outputs under autocast, preserving spike differences and finite similarities.
- TET cross-entropy accepts class probability targets, including MixUp and spatial targets.
- `kernel_dot_product` keeps Gaussian squared distances nonnegative, preventing
  rounded self-similarities above one and resulting BCE failures.

- `spike_similar_loss` matches target dtype to similarities for float64 MSE/BCE
  compatibility; with autocast disabled, explicit FP16/BF16 inputs now produce
  matching low-precision MSE/L1 losses instead of FP32.

#### spikingjelly.activation_based.surrogate

- Torch `Sigmoid` surrogate gradients retain representable positive tails in low-precision training.
- `PoissonPass` preserves the input dtype, allowing matching FP16/BF16/FP64 layers.

#### spikingjelly.activation_based.learning

- FPTT training preserves frozen optimizer parameters and their running-average slots instead of failing on missing gradients.

#### spikingjelly.activation_based.lava_exchange

- `CubaLIFNode` trains scalar or broadcast decay parameters without requiring input or initial-state gradients.

### Changes

- Few-spike, outlier-aware and hierarchically gated neurons add optional native CUDA alongside Triton for eligible FP32 inference, with explicit provider selection and reference fallbacks.

- Neuron dispatch uses version-aware Triton architecture floors in auto mode; explicit Triton attempts retain provider errors.
- Few-spike tracing and incompatible optional Triton imports retain reference execution in automatic mode.

- ST-BIF uses one-third less FP32 state memory and fewer inference allocations.
- FlexSN Triton kernels use runtime sequence dimensions and limit time-loop unrolling to shorten compilation for long sequences.
- Removed `STBIFNode.cur_output`; `functional.stbif_step` and
  `functional.stbif_multi_step` return `(out, q, acc_q)`. Consume returned spikes,
  update tuple unpacking, rebuild native extensions and regenerate compiled/exported graphs.
- `NonSpikingBaseNode(decode="last-mem")` and its noisy variant now return the last membrane
  potential; unsupported `decode` values raise `ValueError`. Replace `last_mem` or `last-me` with `last-mem`.

## 2.0.0 - 2026-10-18

### Features

#### spikingjelly.activation_based.neuron

- Added `TernaryIFNode` and `TernaryLIFNode` with signed spikes, configurable reset,
  surrogate gradients and voltage recording; execution is Torch-only, without
  the paper's learnable spike amplitude or training STE.
- Added `RAFNode` and the explicit two-state `functional.clif_step` transition.
- CLIF supports Triton FP32/FP16/BF16 forward, backward and compilation;
  higher-order gradients and custom/continuous surrogates use Torch.
- Neuron execution follows tensor device placement: CPU uses Torch; CUDA
  automatically selects a compatible native CUDA, Triton or Torch implementation.
- Eager CUDA prefers native kernels; compiled execution prefers Triton;
  higher-order gradients use Torch reference equations.
- FlexSN automatically selects Torch, Triton or Torch/HOP, and retained backward
  graphs remain usable after deleting the node.
- IF/LIF/PLIF support fullgraph compilation with low-precision state and explicit
  precision plans.

#### spikingjelly.activation_based.precision

- Renamed precision settings to `neuron_storage`, `neuron_fwd` and `neuron_bwd`;
  explicit multi-step IF/LIF/PLIF precision uses CUDA Triton.

#### spikingjelly.activation_based.functional

- Added `functional.ternary_if_step` and `functional.ternary_lif_step` for
  explicit-state single-step execution.
- Added fused IF/LIF-Linear, sparse/prepacked Linear and spike packing interfaces,
  with native CUDA acceleration and Torch fallback.
- Fused IF/LIF-Linear supports compiled forward/backward with seven built-in
  surrogates; custom surrogates use eager Torch derivatives.
- Flat spike packing supports CPU, optional Triton CUDA and compilation;
  decompression accepts an output dtype, defaulting to uint8.
- `fuse_conv_bn_eval_modules` supports networks containing atomic multi-step
  modules, including SpikingVGG.

#### spikingjelly.timing_based

- Added experimental FP32 `first_spike_time` solving with first-order implicit gradients;
  callers must supply complete monotone partitions of the threshold residual.
- Added experimental FP32 single-spike `CubicSRM`, `CubicConv2d` and `functional.cubic_conv2d`,
  with compact events and optional Triton acceleration; convolution excludes
  bias, groups and dilation.
- Added experimental fixed-kernel `SRM` with multiple continuous spikes and
  CPU/CUDA FP32/FP64 autograd; overflow and non-finite gradients raise errors.
- Tempotron now solves continuous events with shunting and returns peak voltage,
  earliest peak time and first-spike time, with first-order weight/input-time gradients.
- Optional Tempotron Triton kernels accelerate threshold solving and peak-voltage
  weight gradients; other gradients use Torch, without CUDA Graph capture.
- `GaussianTuning` emits differentiable continuous compact events using fixed
  receptive-field buffers.
- Added two-layer SRM/CubicSRM MNIST examples; Tempotron MNIST uses threshold-scaled
  logits and a firing-state penalty, with 40 epochs by default (`--epoch 100` for reproduction).

#### spikingjelly.activation_based.model

- Added MA-SNN (`MASNN`, `masnn_dvs128_gesture`) and Att-MS-ResNet
  (`AttMSResNet`, `att_ms_resnet18`) with configurable neurons.
- Added `maxformer_cifar` for the official MaxFormer-4-384 CIFAR configuration.
- Model families and shared attention layers accept `spiking_neuron` and neuron
  keyword arguments while retaining their defaults.

#### spikingjelly.activation_based.layer

- `MultiDimensionalAttention` supports `use_temporal`, `use_channel` and
  `use_spatial` subsets; defaults retain all three axes.

#### spikingjelly.activation_based.distributed.vision

- Added serializable `NeuronConfig`; external neuron classes require explicit
  registration in every process.
- Checkpoint uploads and HDF5 prediction writes overlap subsequent work with
  bounded buffering; evaluation/prediction avoid per-batch CUDA synchronization.

#### spikingjelly.nsys

- Added single-host multi-GPU capture, CUDA Graph diagnostics and analysis of
  compute/communication overlap, including uninstrumented CUDA workloads.
- Capture supports profiler windows, named sessions, GIL events and per-node
  CUDA Graph tracing; offline plots accept `--step-index`.
- Analyzer reports use schema v2; recapture old NVTX workloads and use v2
  summaries for comparison.

#### Examples and benchmarks

- Added `examples.plasticity.stdp_mnist`: shallow current-LIF STDP achieves
  90.2233% mean MNIST accuracy over seeds 0, 1 and 2 with the validation-selected recipe.
- Added CIFAR-100 MaxFormer/MaxResNet and Tiny ImageNet CLIF training,
  checkpoint-evaluation and timing workflows in `benchmark/benchmark_image_classification.py`.
- `benchmark.benchmark_snn_single_gpu` supports Spikformer-S ImageNet-size workloads;
  `tools/nsys/nsys_snn.sh` provides model profiling.
- Added installation, numerical/performance and fixed Qwen2.5-0.5B conversion
  checks under `tools/release/`.

### Improvements and fixes

- Native CUDA/Triton neurons accept compact nonoverlapping, channels-last and
  broadcast layouts without layout copies, including states and gradients.
- CLIF's Triton boundary reads strided inputs and gradients directly, avoiding
  redundant layout copies while preserving contiguous outputs.
- Padded Triton neuron indices use 64-bit program IDs when needed, preventing
  int32 overflow for large tensors.
- IF/LIF/PLIF precision preserves spike input dtype; `store_v_seq=False` avoids
  redundant voltage storage, and Triton 3.6 LIF backward compiles correctly.
- Fixed single-step `store_v_seq` recording, including recurrent containers and
  `CubaLIFNode`; `detach_net` also detaches accumulated voltage sequences (#631).
- Single-step voltage recording grows until `reset()` and copies the trajectory
  each step; use it for monitoring/debugging, not performance-critical execution.
- `CubaLIFNode.store_i_seq` remains multi-step-only; `ComplementaryLIFNode` records
  trajectories through `store_state_seqs`, not `v_seq`.
- Fixed Izhikevich detached hard-reset gradients, QIF scalar-decay rounding
  and GatedLIF half-precision state promotion.
- Fixed noncontiguous mixed-precision execution on Triton 3.3.
- Fixed FlexSN fallback for cores without differentiable outputs and restored
  `MaskedPSN` queue updates before single-step overflow errors.
- Fixed `MemoryModule.reset()` after device/dtype conversion and preserved
  overridden sequential `forward` methods in functional conversion (#760).
- `LinearRecurrentContainer` rejects batch/leading-shape changes without
  `functional.reset_net(container)`.
- Fixed OTTT state detachment and consecutive `OTTTLIFNode` spike/trace propagation.
- Fixed `MSTDPLearner` device/dtype handling, activity validation and retained
  reward graphs; learner `close()` releases hooks, records and state.
- Restored `DSpike` construction and DGS search-parameter device/dtype handling.
- Qwen2 `exact_td`/`qcfs_sg` conversion avoids repeated attention; collapsed-QCFS
  SGLang uses base KV heads, requiring re-export of older expanded-head artifacts.
- Restored `WSLinear(gain=True)`, Torch 2.6 spike unpacking and rank-local
  distributed checkpoint loading; fused kernels report shared-memory limits correctly.
- Reduced neuron import-time work and scalar ActivationAwareIF temporary allocations.
- Added `psutil` to the `megatron` extra for distributed checkpoint saving.
- CLIF task benchmarks now use standard SJ `Rect` gradient boundaries;
  earlier inclusive-window training records are not directly comparable.

### Breaking changes and migration

- Removed neuron `backend`, `supported_backends`, `functional.set_backend` and
  duplicate `*_cupy`, `*_triton`, `*_registered` APIs; tensor device selects execution.
- Use `functional.neuron_implementation` for diagnostics;
  `SJ_<NEURON>_CUDA_IMPLEMENTATION` remains a strict advanced override.
- Removed `activation_based/cuda_kernel`, `activation_based/triton_kernel`,
  experimental neuron wrappers and `SJ_USE_TRITON_OP`; custom neurons use
  explicit-state transitions or FlexSN.
- Removed CuPy providers and `cupy11`/`cupy12` extras; optional native CUDA builds
  (`SJ_BUILD_NATIVE_CUDA=1`) require matching Torch/CUDA tooling and fail when prerequisites are missing.
- Rebuild native extensions and regenerate compiled/exported graphs for the
  updated layout support; default wheels remain pure Python.
- Removed `layer.SpikeLinear`/`SpikeConv*`, `functional.spike_linear`/`spike_conv*`
  and `save_bool_spike_level` (`SJ_SAVE_BOOL_SPIKE_LEVEL`); use Torch layers with `memopt`.
- Removed Auto CUDA's translator/DSL, generated-neuron wrappers and
  `surrogate.cuda_codes()`; fixed neurons use explicit CUDA sources.
- Removed `cuda_threads`, `cuda_compiler_options`, `cuda_compiler_backend` and
  `save_spike_as_bool_in_neuron_kernel`, including their `SJ_*` variables.
- Inference artifacts require schema v2; re-export v1 artifacts, whose neuron
  configuration still contains a backend.
- Renamed `STBIFNeuron` to `STBIFNode`; Spikformer positional `tau` and
  `detach_reset` arguments must become keyword arguments.
- `learning` is now a package; existing learner imports still work. Replace
  layer-object step helpers with `functional.learning` tensor rules or learners.
- Import FPTT/OTTT/SLTT functions from `learning.online_learning` and move examples
  to `examples.plasticity.{stdp_trace,mstdp,mstdpet,stdp_mnist}`.
- Remove `MSTDPLearner(batch_size=...)` and reset before batch-size changes;
  reward `step()` consumes one activity pair per forward and modulates retained eligibility.
- STDP time constants must be finite and at least one step; reward-rule constants
  must be finite and positive.
- Tempotron replaces `T`/`ret_type` with `duration`, takes
  `(spike_times, input_indices, batch_offsets)` and returns `(v_max, t_peak, t_spike)`;
  callers supply their loss instead of built-in `mse_loss`.
- Tempotron uses unit-peak PSPs, shunted continuous peaks, weight initialization
  std 0.001; rename checkpoint key `model.summation_layer.weight` to `weight`.
- Tempotron non-firing times are `inf`, grazing does not fire, and output events
  precede simultaneous inputs.
- `GaussianTuning.forward` replaces `encode`, takes positive floating-point
  `duration` and returns compact events; checkpoint buffers are `mu` and `sigma2`.
- Distributed vision diagnostics now use the package logger; enable its namespace
  and configure a sink, or use the CLI's JSON progress output.
- Profiling workloads moved to `examples/profiling/`, NSYS tools to `tools/nsys/`
  and plotting to `tools/viz/`; retired private benchmark runners are replaced
  by current entries in `benchmark/README.md` and `benchmark.snn_llm.cli`.
- The project now uses Apache-2.0 with third-party notices in `LICENSES/NOTICE`;
  existing tags and published distributions retain their original license records.
- Current docs retain the V2 migration guide; older tutorials remain in the
  [legacy documentation](https://spikingjelly.readthedocs.io/zh_CN/0.0.0.0.14/).

## 2.0.0rc1 - 2026-08-29

### Features and improvements

#### spikingjelly.activation_based.distributed

- Added opt-in model-level CUDA Graph execution for Common/Vision workflows and
  native MCore integration, with eager fallback for unsupported shapes.
- Added topology-independent Vision inference artifacts and DP/TP/PP
  evaluation, prediction and export.
- Added MCore loss/perplexity evaluation, cached generation and SGLang export
  without assembling the full model on one GPU.

#### spikingjelly.activation_based.neuron

- Added `ComplementaryLIFNode` with single/multi-step Torch execution and
  optional trajectories for both states.
- Fixed unintended Triton surrogate FP64 arithmetic, redundant LIF voltage
  allocation and multi-step backend setup in SEW-ResNet/Spikformer builders.

#### spikingjelly.activation_based.memopt

- Added `checkpoint`, state-dict-transparent `checkpoint_module`, stateless
  `SpikeCompressor` and explicit temporal chunking.
- Added `optimize_memory` levels 0-4 with configurable checkpoint budgets and
  spatial/temporal rules, integrated with Vision/MCore training only.

#### spikingjelly.activation_based.op_counter

- Validated Lemaire, SpikeSim dense and NeuroMC estimates against author
  code/equations; NeuroMC now uses the author's weight-stationary mapping.

#### spikingjelly.activation_based.monitor

- Added `BaseMonitor.close()` and context managers; `InputMonitor` transforms
  inputs before forward, and STDP learners safely consume/validate monitor records.
- `GPUMonitor` stops promptly, reports `nvidia-smi` failures and closes its writer.

### Breaking changes and migration

- Replace `PredictionConfig.compile=False/True` with `execution_mode="eager"/"compile"`;
  use `"cuda_graph"` for manual capture.
- Replace Common Trainer `--compile` with `--execution-mode compile`;
  `--compile-disable-cudagraphs` is removed and compile options require compile mode.
- Vision CUDA Graph is single-rank and excludes FSDP2, FP8, memopt, CuPy neurons
  and stored voltage trajectories in this release.
- `FlexSN` replaces `FlexSNKernel`, with explicit-state `functional_forward`
  and managed-state `forward`; states, trajectories and multiple outputs use tuples.
- Remove FlexSN `num_inputs`, `num_outputs`, `example_inputs`, `example_outputs`
  and `requires_grad`; arities are inferred, and shared tensor parameters use `static_inputs`.
- FlexSN rejects empty sequences and unsupported explicit Triton requests;
  experimental native scan/while-loop flags are removed.
- Replace `fp8-te` with `fp8` and install `spikingjelly[fp8]`;
  the TorchAO FP8 backend is removed.
- Precision's public API is `PrecisionConfig`, `PrecisionArtifacts` and
  `prepare_model_for_precision()`; policy/helper/report-writer/execution-plan APIs are removed.
- `PrecisionConfig` adds `triton_storage`, `triton_fwd`, `triton_bwd` and
  `fp8_fallback_dtype` (default BF16); misaligned Linear/pointwise Conv1d layers
  stay in high precision and are reported as unsupported.
- Vision supports experimental FP8/Triton precision with DDP and migrates old
  scalar FP32/FP16/BF16 recipes; removed FP8 names are rejected, and MCore keeps native precision configuration.
- The new memopt API replaces `memory_optimization`, `input_compressed_gc`,
  `GCContainer`, `TCGCContainer`, mutable compressors, presets and `__spatial_split__` hooks.
- MCore checkpoints containing the old `use_snn_memopt` recipe field cannot resume directly.

## 2.0.0.dev2 - 2026-08-23

### Features and improvements

#### spikingjelly.activation_based.ann2snn

- Rate-coding percentile calibration now uses exact `torch.quantile`.

#### spikingjelly.activation_based.op_counter

- Added `SimpleEnergy*` estimates combining MAC/AC work and logical neuromorphic
  memory traffic, with configurable memory cost (default `24.96 pJ/byte`).
- Added `NeuromorphicMemoryAccessCounter`, runtime module rules through
  `ModuleCounter`/`ModuleCounterMode`, and provenance/cost settings in reports.
- FLOP counting uses two FLOPs per MAC, supports fused SDPA and reports skipped operations.
- Lemaire uses runtime spike activity and its fixed 32-bit IF/LIF memory model;
  NeuroMC includes register traffic and aggregate SRAM capacities.
- SpikeSim dense uses the released `c2627bc` PE-cycle formula;
  event mode remains a separate SpikingJelly sparse model.

#### spikingjelly.activation_based.nir_exchange

- Added bidirectional Conv1d/current-LIF conversion and explicit imported graph
  state; dependencies are `nir>=1.0.7,<2` and `nirtorch>=2.6,<2.7`.

#### spikingjelly.activation_based.model

- Added QKFormer, MS-ResNet, Max-ResNet, MaxFormer and Spike-driven Transformer v1
  models/builders, available directly from the model package.

### Fixes

- Corrected Lemaire per-layer SRAM/addressing costs, membrane/spike traffic and
  grouped/depthwise fanout; unsupported neurons/transposed convolutions are rejected.
- Spike-convolution counting preserves large integer counts; fused-attention
  traffic includes masks/biases and their available gradients.
- Energy profilers accept keyword tensors, exclude probe internals, preserve
  backward shape metadata and reject rebinding during active contexts.
- NeuroMC handles repeated backward calls and checkpoint recomputation, and
  rejects conflicting stage options or ambiguous selective backward.
- Restored NIR 1.0.8 export, corrected convolution metadata and preserved source
  neuron memories during export shape inference.
- Interrupted dataset preparation leaves a `.building` marker;
  NPZ archives close after reads, and SHD supports spawned DataLoader workers.
- Fixed DSQN replay batches with NumPy 2.x.

### Breaking changes and migration

- Replace `ComputeEnergyCostConfig`, `ComputeEnergyConfig`, `ComputeEnergyProfiler`,
  `ComputeEnergyReport` and `estimate_compute_energy` with their `SimpleEnergy*`
  equivalents and `estimate_simple_energy`.
- Rename `estimate_spikesim_event_energy` to `estimate_spikesim_energy`;
  Lemaire/SpikeSim now default to strict unsupported-path handling (`strict=False` for partial reports).
- Remove NeuroMC `core_type`, `strict`, `extra_ignore_modules`, and Lemaire's
  unused non-binary sparsity/custom-state settings; `NeuronStateCounter` remains available.
- Unsupported NeuroMC runtime operations still fail rather than returning partial estimates.
- NeuroMC stages use `phase`, `reuse_weights` and `batch_norm_backward`;
  manual profiling requires `bind_model()` before entering the context.
- Replace `get_unsupported_ops(counter)` with `get_unsupported(counter)`;
  use `NeuromorphicMemoryAccessCounter` through `ModuleCounterMode`, without its old context-manager or `bind_model()` API.
- Removed unused memory-residency/NeuroMC primitive interfaces and
  `LemaireAddressingCounter`; addressing is included in Lemaire's module counter.
- Import analytical energy symbols from `op_counter` or `op_counter.analytical_energy`;
  `op_counter.analytical_energy.core` is removed.
- NIR rejects soft reset, grouped convolutions and incompatible heterogeneous
  neuron parameters; recurrent graphs require single-step mode.
- Continue imported NIR execution with the returned state; `state=None` restarts,
  while `reset_net` does not reset an already returned state value.
- Remap MaxFormer stage3 checkpoints using the former private SSA parameter layout.
- Move `model.train_*` imports/commands to `activation_based.examples`;
  shared training helpers live in `examples.common` and entry names use `snake_case`.
- Model wildcard exports contain models/builders; import implementation blocks
  from their model modules, whose composite networks now use plain `nn.Module`.
- Removed the example Trainer's unused CIFAR10 loader and no-op epoch hooks.

## 2.0.0.dev1 - 2026-08-14

### Features

#### spikingjelly.configure and spikingjelly.logger

- Configure package options through `SJ_*` variables before first import;
  assigning `spikingjelly.configure` attributes is no longer supported.
- SpikingJelly now uses Loguru, disabled by default; applications enable
  `logger.enable("spikingjelly")` and own sink configuration.

#### spikingjelly.activation_based.base

- Added explicit-state functional execution across stateful modules while
  retaining regular stateful forward and optimized multi-step paths.

#### spikingjelly.activation_based.ann2snn

- Added TD RMSNorm/SiLU and `TransformerTDEquivalentRecipe` conversion support.
- Added experimental `Qwen2SNNConfig`, `Qwen2SNNCalibration`, `Qwen2SNNModel` and
  `Qwen2SNNRecipe` for calibrated, offline layerwise conversion with explicit
  `[T, B, S, H]` layout and KV-cache continuation.
- Added `SignedQCFSSequenceEncoder` and revision-pinned Qwen2.5 evaluation tools;
  these experiments do not establish latency or energy gains.

#### spikingjelly.activation_based.precision

- Added optional Transformer Engine FP8 via `PrecisionConfig(mode="fp8-te")`,
  covering Linear, pointwise Conv1d, LayerNorm/fused patterns and SDPA adapters.
- Added `fp8-te`/`fp8-torchao` extras, capability diagnostics and conversion reports.

#### spikingjelly.activation_based.triton_kernel.neuron_kernel

- Added multi-step inference for `ActivationAwareIFNode` (FP32/BF16), multi-step
  training/inference for `ILIFNode`, and single-step inference for SpikeZIP STBIF.
- Added experimental mixed-precision/FP8 IF/LIF/PLIF kernels;
  FP8 did not consistently outperform BF16 in measured workloads.

#### spikingjelly.activation_based.layer and functional

- Added `SpikeCountToBinary`/`TemporalBinSum` for integer-spike training and
  binary-event evaluation around bias-free weight layers.
- Added single/multi-step `MaxUnpool1d`, `MaxUnpool2d` and `MaxUnpool3d`;
  `seq_to_ann_forward` accepts tuple
  inputs sharing `[T, batch_size]` dimensions and preserves tuple outputs (#626).

#### spikingjelly.activation_based.distributed

- Added MCore LLM training with DP/TP/PP, sequence/context parallelism,
  distributed optimization and sharded checkpoints, keeping SNN time windows rank-local.
- Added native DDP/FSDP2 Vision training, SEW-ResNet34/Spikformer TP/PP and
  channel-sharded Conv/BatchNorm primitives for custom loops.
- Added serializable Vision `TrainingConfig`, model-owned recipes, importable
  losses and `mixup_alpha`.
- Vision `input_layout` supports static `NCHW` images and default-collated
  `NTCHW` neuromorphic frames.
- Added `SpikformerCIFAR10Config` for the official 32×32, four-block configuration.
- Added typed LLM `ModelConfig` subclasses and `plan_training()` configurations
  accepted by `train(config)`.
- Added Vision aggregate evaluation and ordered logits-only HDF5 prediction;
  prediction ignores targets and returns no metrics, and artifacts support topology changes.
- Added optimizer-free MCore loss/perplexity evaluation and DP-sharded cached
  generation with exact prompt ordering.
- Added managed SGLang 0.5.17 engines and distributed `export_sglang_artifact()`;
  Qwen2/SpikeLM adapters live in `benchmark/snn_llm`, outside the wheel.
- Added SpikeLM BF16 pretraining, Qwen2.5 `qcfs_sg` FP8 fine-tuning and
  throughput/memory benchmarks with configurable warmup and per-rank reporting.

### Improvements and fixes

- Fixed `DropConnectLinear(p=0)`, valid multi-step `TemporalEffectiveBatchNorm3d`
  inputs and negative-input `LogTailedReLU` NaNs.
- TD operators retain compact final-step state instead of full cumulative sequences.
- Fixed PyTorch 2.6/2.7 FX conversion for dynamic reshape and PEP 604 annotations,
  signed QCFS non-last-channel boundaries, and Qwen2 position/cache/calibration handling.
- Fixed STBIF Triton half-integer state rounding to match Torch ties-to-even.
- Fixed state advancement in time-last containers, stacked spiking RNN final
  states/dropout and `OTTTSpikingVGG.drop_rate`.
- Fixed uneven temporal checkpoint chunks, excessive chunk-count warnings,
  deepcopy/spawn support and invalid local-rank handling.
- Fixed retained autograd graphs in STDP learners and noncontiguous upstream
  gradients in Triton IF/LIF/PLIF.
- Fixed `LogTailedReLU.cuda_codes(dtype="half2")` compilation and piecewise gradients.
- Fixed Tempotron outputs for singleton batches/features; simplified
  GaussianTuning and Tempotron Torch execution.
- Consolidated CuPy execution and cached generated kernels, avoiding repeated
  wrapper construction and device-to-host token reads.
- Experimental v3 packed/sparse SpikeLinear supports FP32/FP16/BF16 inputs,
  FP32 accumulation and input-dtype output.
- Triton `store_v_seq=False` retains final voltage only; PLIF/STBIF load scalar
  parameters on-device without host synchronization.
- Vision inference uses bounded forward-only pipeline scheduling; evaluation
  timing excludes data loading/collation and supports untimed warmup.
- `set_step_mode()` preserves single-step children of temporal containers;
  DDP synchronizes buffers once per complete temporal window.
- Fixed TP+FSDP2 BF16 BatchNorm, Qwen2 scale restoration and SpikeLM BF16 gradients.
- Added SNN temporal-transform checkpointing with MCore selective `core_attn`
  fallback; full MCore recomputation is never selected automatically.

### Breaking changes and migration

- Stdlib logging handlers and pytest `caplog` no longer capture package records;
  use a Loguru sink and replace diagnostic `verbose` controls with logger configuration.
- Replace removed dataset utilities `save_every_frame_of_an_entire_DVS_dataset()`,
  `save_frames_to_npz_and_print()` and `fast_split_to_train_test_set()` with
  `save_as_pic()`, `numpy.savez` and `split_to_train_test_set()`.
- `GaussianTuning.encode(max_spike_time=0)` now yields an empty encoding window,
  rather than substituting 100.
- Removed neuron `backend="inductor"`; use Triton kernels or compile the Torch
  model with `torch.compile` (FlexSN also supports `"hop"` in this release).
- `to_functional_forward()` uses `(inputs, states, **kwargs) -> (outputs, updated_states)`;
  inputs and outputs remain tuples even for one tensor.
- Custom neurons overriding `neuronal_charge()`, `neuronal_fire()` or
  `neuronal_reset()` must use `SimpleBaseNode`
  or `single_step_functional_forward()`; replace `v_float_to_tensor()` with `materialize_states()`.
- Functional state excludes `v_seq`, `i_seq` and `state_seqs`; regular forward
  stores requested trajectories, and learners continue to compute through `step()`.
- `MemoryModule` subclasses without forward semantics now raise `NotImplementedError`.
- Replace `SurrogateFunctionBase.cuda_code()` with `cuda_codes(y, x, dtype)`,
  using `"float"` or `"half2"`.
- Removed `neuron_cupy`/`neuron_cupy_lite`; use functional CuPy APIs or
  `backend="cupy"`, with custom kernels under `cuda_kernel.neuron_kernel.multi_step`.
- `if_step_cupy` and `lif_step_cupy` accept dynamics, surrogate and `detach_reset`
  arguments instead of caller-created forward/backward kernels.
- Replace ANN2SNN `ActivationRule`, `HookFactory`, `ReLURule`, `ThresholdOptimizer`
  and `NeuronFactory` extensions with `FXConversionRecipe` or
  `RateCodingRecipe(neuron_factory=...)` scale-aware callables.
- Replace `"transformer_spike_equivalent"` with `"transformer_td_equivalent"`;
  remove the no-op `SpikeZIPQANNRecipe.strict` argument.
- Distributed workloads replace Analyze/Plan/Apply, `SNNDistributedConfig`,
  `SNNDistributedRuntime` and the generic registry; use Vision/LLM `TrainingConfig`
  or root `tensor_parallel` primitives.
- Replace `SGLangGenerationConfig`, `create_sglang_engine()` and `generate_sglang()`
  with `SGLangEngineConfig`, `open_sglang_engine()` and native Engine requests.
- Low-level `distributed.llm.generate(transformer_config, model_provider, ...)`
  is now `generate_mcore(...)`; `generate(...)` takes `MCoreGenerationConfig` and `input_ids`.
- Vision PP stage boundaries changed: older PP checkpoints cannot resume;
  non-PP checkpoints are unaffected, and four-block Spikformer supports PP1/PP2, not PP4.
- Move distributed Vision model imports to `activation_based.model`;
  serialized old targets are migrated when loaded.
- Single-step Vision training supports SEW-ResNet34; Spikformer and single-step
  PP/memopt/Triton combinations are rejected.
- Removed `mstdpet_linear_single_step(tau_trace=...)`; `MSTDPETLearner` owns eligibility updates.
- Replace `SpikeSimEventEnergyProfiler`/`SpikeSimEventEnergyReport` with
  `SpikeSimEnergyProfiler`/`SpikeSimEnergyReport`; obsolete memory-residency
  interfaces and `SpikeSimEnergyProfiler.add_warnings()` are removed.
- Use `MemoryHierarchyConfig()` and `dataclasses.replace()` instead of
  `neuromc_like_v1()`/`copy()` or `preset_name`/`technology_nm` constructor fields.
- `PrecisionConfig.from_any()` accepts `None`, a config, mode string or dictionary
  with `mode`, `strictness`, `fp8_recipe` and `device`; replace `precision`,
  `precision_strict`, `fp8_report` and attribute-style aliases.
- Move `Float8TorchAOPolicy`'s `strict`/`fp8_recipe` and
  `Float8TransformerEnginePolicy`'s `strict` into `PrecisionConfig` and
  `prepare_model_for_precision()`; Transformer Engine retains `fp8_recipe`.
- Replace `ensure_cleanup_tmp_python_files()` with caller-owned `tempfile` contexts,
  and `torch_dtype_for_triton_compute_dtype()` with
  `normalize_triton_compute_dtype_name()` or `resolve_triton_compute_dtype()`.
- Replace `TritonNeuronForwardPlan`/`prepare_triton_neuron_forward_plan()` with
  `TritonNeuronExecutionPlan`/`prepare_triton_neuron_execution_plan()`;
  fields become `forward_compute_dtype`, `forward_compute_dtype_name` and
  `forward_compute_tl_dtype`.
- Remove `TritonNeuronExecutionPlan.matches()` and use current-argument preparation;
  replace `multistep_{if,lif,plif}_mixed_precision_forward{,_with_plan}` with
  `multistep_{if,lif,plif}_mp{,_with_plan}`.
- Replace `supports_triton_fp8_e4m3fn()`/`supports_triton_fp8_e5m2()` with
  `supports_triton_fp8_neuron_forward(...)` or the backward capability API;
  `flexsn_kernel_registry_info()` is removed.
- Removed Pydantic and `einops` dependencies; declare them directly if your project uses them.

## 2.0.0.dev0 - 2026-07-09

Changes from `0.0.0.0.14` (`2941330`) through `2.0.0.dev0` (`b4f3b68`).

### Features

- `spikingjelly.activation_based.ann2snn`: recipe-based conversion with LTB,
  STA-style Transformer and SpikeZIP QANN/Transformer experiments.
- `spikingjelly.activation_based.neuron`: few-spike and activation-aware IF neurons
  for ANN-to-SNN research.
- `spikingjelly.activation_based.memopt`: training checkpointing and spike compression.
- `spikingjelly.activation_based.precision`: shared precision policy configuration.
- `spikingjelly.activation_based.distributed`: distributed training and DTensor utilities.
- `spikingjelly.activation_based.op_counter`: operation counting and inference energy estimates.

### Improvements and fixes

- Adopted PEP 440 V2 versioning and raised requirements to Python `>=3.11` and `torch>=2.6.0`.
- Reorganized visualization modules, the website, tutorials and API documentation.
- Fixed neuron initialization/reset, spiking RNN state dtypes, CuPy/Triton
  evaluation dispatch and dataset preprocessing.
- Improved ANN2SNN calibration, validation, step modes, masks, downloads and module replacement.

### Breaking changes and migration

- V2 starts a new compatibility generation; pin `spikingjelly<2` for legacy behavior.
- ANN2SNN interfaces and documentation paths changed; review the V2 README before upgrading.
- Install published prereleases with `pip install --pre spikingjelly`;
  source installations require a PyTorch build matching the target CPU/CUDA environment.
