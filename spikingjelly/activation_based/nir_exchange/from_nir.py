from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch import fx

from .. import base, functional, layer, neuron
from ...logger import logger

try:
    import nir
    import nirtorch
except ImportError as error:
    nir = nirtorch = None
    logger.info("NIR exchange dependencies unavailable: {}", error)


__all__ = ["import_from_nir"]


def _to_python_value(x):
    value = np.asarray(x)
    return value.item() if value.ndim == 0 else tuple(value.tolist())


def _uniform_scalar(value: np.ndarray, name: str):
    unique = np.unique(value)
    if unique.size != 1:
        raise ValueError(f"{name} must be uniform across all neurons.")
    return float(unique.item())


def _is_close_finite(value: float, expected: float) -> bool:
    return bool(
        np.isfinite(value)
        and np.isfinite(expected)
        and np.isclose(value, expected, rtol=1e-6, atol=1e-12)
    )


def _validate_graph(graph: nir.NIRGraph, step_mode: str) -> bool:
    """Check NIRTorch's execution constraints and report delays to the parent graph."""
    if len(graph.inputs) != 1:
        raise NotImplementedError("NIR exchange requires a single input node.")
    delayed = set()
    for name, node in graph.nodes.items():
        if isinstance(node, nir.Delay):
            delayed.add(name)
        elif isinstance(node, nir.NIRGraph) and _validate_graph(node, step_mode):
            delayed.add(name)

    predecessors = {name: set() for name in graph.nodes}
    for source, target in graph.edges:
        predecessors[target].add(source)
    try:
        TopologicalSorter(predecessors).prepare()
    except CycleError:
        if step_mode == "m":
            raise NotImplementedError(
                "Recurrent NIR graphs require step_mode='s'."
            ) from None
        # On feedback edges NIRTorch already reads the previous step's output.
        for name in delayed:
            pending = list(predecessors[name])
            visited = set()
            while pending:
                parent = pending.pop()
                if parent == name:
                    raise NotImplementedError(
                        f"NIR Delay on a feedback path through '{name}' is unsupported."
                    ) from None
                if parent not in visited:
                    visited.add(parent)
                    pending.extend(predecessors[parent])

    outputs = graph.outputs
    if len(outputs) != 1 or sum(dst in outputs for _, dst in graph.edges) != 1:
        raise NotImplementedError(
            "NIR exchange requires one output with one input edge."
        )
    return bool(delayed)


class _Scale(nn.Module):
    def __init__(self, node: nir.Scale):
        super().__init__()
        self.register_buffer("scale", torch.tensor(node.scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class _NIRStatefulModule(nn.Module):
    def __init__(self, module: base.MemoryModule):
        super().__init__()
        self.module = module

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[tuple[object, ...]] = None,
    ) -> tuple[torch.Tensor, tuple[object, ...]]:
        if state is None:
            state = tuple(base.extract_memories(self.module))
        outputs, updated_state = self.module.functional_forward((x,), tuple(state))
        return outputs[0], updated_state


class _NodeMapper:
    def __init__(self, dt: float = 1e-4):
        self.dt = dt

    @property
    def map_dict(self) -> dict:
        return {
            nir.Affine: self.map_linear,
            nir.Linear: self.map_linear,
            nir.Scale: _Scale,
            nir.Conv1d: self.map_conv,
            nir.Conv2d: self.map_conv,
            nir.AvgPool2d: self.map_pool2d,
            nir.SumPool2d: self.map_pool2d,
            nir.Flatten: self.map_flatten,
            nir.Delay: self.map_delay,
            nir.IF: self.map_if,
            nir.LIF: self.map_lif,
            nir.CubaLIF: self.map_cuba_lif,
        }

    def map_linear(self, node: Union[nir.Linear, nir.Affine]) -> layer.Linear:
        affine = isinstance(node, nir.Affine)
        module = layer.Linear(node.weight.shape[-1], node.weight.shape[-2], bias=affine)
        module.weight = nn.Parameter(torch.tensor(node.weight))
        if affine:
            module.bias = nn.Parameter(torch.tensor(node.bias))
        return module

    def map_conv(
        self, node: Union[nir.Conv1d, nir.Conv2d]
    ) -> Union[layer.Conv1d, layer.Conv2d]:
        if _to_python_value(node.groups) != 1:
            raise NotImplementedError(
                "Grouped convolutions are not supported by NIR exchange."
            )
        conv = layer.Conv1d if isinstance(node, nir.Conv1d) else layer.Conv2d
        module = conv(
            in_channels=node.weight.shape[1],
            out_channels=node.weight.shape[0],
            kernel_size=node.weight.shape[2:],
            stride=_to_python_value(node.stride),
            padding=_to_python_value(node.padding),
            dilation=_to_python_value(node.dilation),
        )
        module.weight = nn.Parameter(torch.tensor(node.weight))
        module.bias = nn.Parameter(torch.tensor(node.bias))
        return module

    def map_pool2d(self, node: Union[nir.AvgPool2d, nir.SumPool2d]) -> layer.AvgPool2d:
        kernel_size = _to_python_value(node.kernel_size)
        stride = _to_python_value(node.stride)
        padding = _to_python_value(node.padding)

        return layer.AvgPool2d(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            divisor_override=1 if isinstance(node, nir.SumPool2d) else None,
        )

    def map_flatten(self, node: nir.Flatten) -> layer.Flatten:
        start_dim, end_dim = node.start_dim, node.end_dim
        rank = len(node.input_type["input"])
        if not (-rank <= start_dim < rank and -rank <= end_dim < rank):
            raise ValueError("nir.Flatten dimensions must refer to the feature axes.")
        start_dim = start_dim + 1 if start_dim >= 0 else start_dim
        end_dim = end_dim + 1 if end_dim >= 0 else end_dim
        return layer.Flatten(start_dim, end_dim)

    def map_delay(self, node: nir.Delay) -> nn.Module:
        delay_ms = _uniform_scalar(node.delay, "nir.Delay.delay")
        dt_ms = float(self.dt) * 1000.0
        if not np.isfinite(dt_ms):
            raise ValueError("nir.Delay.delay requires a finite step duration in ms.")
        steps = float(np.rint(delay_ms / dt_ms))
        # Allow storage rounding only when adjacent steps can be distinguished.
        encoded_ms = steps * dt_ms
        if node.delay.dtype.kind == "f" and np.spacing(node.delay.flat[0]) < dt_ms:
            encoded_ms = node.delay.dtype.type(encoded_ms)
        # External writers may round the step duration before multiplication.
        tolerance = min(2 * np.spacing(encoded_ms), dt_ms * 1e-4)
        if (
            not np.isfinite(encoded_ms)
            or delay_ms < 0
            or (steps == 0 and delay_ms > 0)
            or abs(delay_ms - encoded_ms) > tolerance
        ):
            raise ValueError(
                "nir.Delay.delay must be a finite, non-negative integer multiple "
                f"of the step duration ({dt_ms} ms)."
            )
        return _NIRStatefulModule(layer.Delay(int(steps)))

    def map_if(self, node: nir.IF) -> nn.Module:
        r = _uniform_scalar(node.r, "nir.IF.r")
        if not _is_close_finite(r, 1.0 / self.dt):
            raise ValueError("nir.IF.r must equal 1 / dt.")
        return _NIRStatefulModule(
            neuron.IFNode(
                v_threshold=_uniform_scalar(node.v_threshold, "nir.IF.v_threshold"),
                v_reset=_uniform_scalar(node.v_reset, "nir.IF.v_reset"),
            )
        )

    def map_lif(self, node: nir.LIF) -> nn.Module:
        tau = _uniform_scalar(node.tau, "nir.LIF.tau") / self.dt
        if not np.isfinite(tau) or tau <= 1.0:
            raise ValueError("nir.LIF.tau / dt must be finite and greater than 1.")
        r = _uniform_scalar(node.r, "nir.LIF.r")
        # Both tolerances overlap when tau is just above one step.
        decay_input = abs(r - 1.0) <= abs(r - tau)
        if not _is_close_finite(r, 1.0 if decay_input else tau):
            raise ValueError("nir.LIF.r must equal 1 or tau / dt.")

        v_reset = _uniform_scalar(node.v_reset, "nir.LIF.v_reset")
        v_leak = _uniform_scalar(node.v_leak, "nir.LIF.v_leak")
        if not _is_close_finite(v_leak, v_reset):
            raise ValueError("nir.LIF.v_leak must equal v_reset.")

        return _NIRStatefulModule(
            neuron.LIFNode(
                tau=tau,
                decay_input=decay_input,
                v_reset=v_reset,
                v_threshold=_uniform_scalar(node.v_threshold, "nir.LIF.v_threshold"),
            )
        )

    def _cuba_tau(self, value: np.ndarray, name: str) -> float:
        tau = _uniform_scalar(value, name)
        if not np.isfinite(tau):
            raise ValueError("nir.CubaLIF time constants must be finite.")
        # A time constant of exactly one step can round down in storage.
        if value.dtype.kind == "f" and tau == value.dtype.type(self.dt):
            return self.dt
        if tau < self.dt:
            raise ValueError("nir.CubaLIF time constants must be at least dt.")
        return tau

    def map_cuba_lif(self, node: nir.CubaLIF) -> nn.Module:
        tau_syn = self._cuba_tau(node.tau_syn, "nir.CubaLIF.tau_syn")
        tau_mem = self._cuba_tau(node.tau_mem, "nir.CubaLIF.tau_mem")
        r = _uniform_scalar(node.r, "nir.CubaLIF.r")
        if not _is_close_finite(r, tau_mem / self.dt):
            raise ValueError("nir.CubaLIF.r must equal tau_mem / dt.")
        w_in = _uniform_scalar(node.w_in, "nir.CubaLIF.w_in")
        if not _is_close_finite(w_in, tau_syn / self.dt):
            raise ValueError("nir.CubaLIF.w_in must equal tau_syn / dt.")
        v_leak = _uniform_scalar(node.v_leak, "nir.CubaLIF.v_leak")
        if not _is_close_finite(v_leak, 0.0):
            raise ValueError("nir.CubaLIF.v_leak must equal 0.")

        return _NIRStatefulModule(
            neuron.CUBALIFNode(
                c_decay=1.0 - self.dt / tau_syn,
                v_decay=1.0 - self.dt / tau_mem,
                v_threshold=_uniform_scalar(
                    node.v_threshold, "nir.CubaLIF.v_threshold"
                ),
                v_reset=_uniform_scalar(node.v_reset, "nir.CubaLIF.v_reset"),
            )
        )


def import_from_nir(
    graph: Union[nir.NIRNode, str, Path],
    dt: float = 1e-4,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    step_mode: str = "s",
) -> fx.GraphModule:
    r"""
    **API Language** - :ref:`中文 <import_from_nir-cn>` | :ref:`English <import_from_nir-en>`

    ----

    .. _import_from_nir-cn:

    * **中文**

    将 `NIR（Neuromorphic Intermediate Representation） <https://neuroir.org/docs/index.html>`_ 图
    转换为 SpikingJelly 神经网络模型。函数会根据 NIR 节点类型自动映射为对应的
    SpikingJelly 模块（如 Linear、Conv、IF/LIF/CubaLIF 神经元等），并返回可直接运行的
    ``fx.GraphModule`` 对象。模型前向返回 ``(output, state)``；传入 ``state=None``
    会从初始状态运行。逐步循环必须将上一次返回的 ``state`` 传回模型，否则每一步都会
    从初始状态重新运行。:func:`functional.reset_net <spikingjelly.activation_based.functional.reset_net>`
    不会重置已经返回的显式状态；传入 ``state=None`` 可重新开始。

    ``nir.Delay`` 映射为初始队列为空、缺失输入补零的 ``layer.Delay``。
    每个延迟 D 步的节点在返回的 ``state`` 中最多保留 D 个单步输入张量的引用。
    张量出队前请勿原地修改其底层存储。若需复用输入缓冲区，请传入 ``x.clone()``。
    导入不会检查运行时内存预算。
    循环图每次调用推进一步，首步反馈用输入的 dtype 和设备补零，之后读取上一步的输出。
    因此不支持在反馈路径上再放置 ``nir.Delay``。调用会更新传入的状态字典，
    如需保留中间状态供重放，请在续跑前复制它。
    ``nir.SumPool2d`` 映射为 ``layer.AvgPool2d(divisor_override=1)``。
    ``nir.Scale`` 对每个特征乘以固定系数。导入模型的权重与原图独立。

    :param graph: NIR 图、输入形状已知的单个受支持节点或存储 NIR 图的 HDF5 文件路径。
    :type graph: Union[nir.NIRNode, str, Path]

    :param dt: 有限正时间步长，单位为秒，默认 ``1e-4``。神经元时间常量按秒解释。
        ``nir.Delay.delay`` 按毫秒解释，必须处处相同且为 ``dt * 1000`` 的非负整数倍。
        换算后的步长和延迟须为有限值，只有零延迟可映射到零步。
    :type dt: float

    :param device: 模型运行设备，如 ``'cpu'`` （默认）或 ``'cuda'``。
    :type device: str

    :param dtype: 模型张量数据类型，通常为 ``torch.float32`` （默认）或 ``torch.float64``。
    :type dtype: torch.dtype

    :param step_mode: ``'s'`` （默认）处理单步输入 ``[B, ...]``，``'m'`` 处理多步输入
        ``[T, B, ...]``。循环图仅支持 ``'s'``。
    :type step_mode: str

    :return: 转换得到的 ``fx.GraphModule`` 对象
    :rtype: torch.fx.GraphModule
    :raises ImportError: 缺少可选依赖；使用 ``uv pip install 'spikingjelly[nir]'`` 安装
    :raises ValueError: ``dt`` 非有限或非正、``step_mode`` 非法、展平维度越界，或延迟、神经元参数
        不均匀或不符合 SpikingJelly 离散化约束。
    :raises NotImplementedError: 使用分组卷积、多步循环图、反馈路径上的延迟，
        或图没有唯一输入、唯一输出，或输出节点入边数不为一。

    ----

    .. _import_from_nir-en:

    * **English**

    Convert a `NIR（Neuromorphic Intermediate Representation） <https://neuroir.org/docs/index.html>`_
    graph to a SpikingJelly model. The function automatically maps NIR nodes to
    corresponding SpikingJelly modules (e.g., Linear, convolution, and
    IF/LIF/CubaLIF neurons) and returns a runnable
    `fx.GraphModule <https://docs.pytorch.org/docs/stable/fx.html#torch.fx.GraphModule>`_.
    Its forward pass returns ``(output, state)``. Passing ``state=None`` starts
    from the initial state. A step-by-step loop must pass the previously returned
    ``state`` to continue; otherwise every step restarts from the initial state.
    :func:`functional.reset_net <spikingjelly.activation_based.functional.reset_net>`
    does not reset a previously returned explicit state; pass ``state=None`` to restart.

    ``nir.Delay`` maps to ``layer.Delay`` with an initially empty queue and zero
    padding for missing inputs. Across calls or chunks, each D-step delay retains
    references to up to D single-step input tensors in the returned ``state``.
    Keep their storage unchanged until they leave the queue. Pass ``x.clone()``
    if you need to refill the input buffer in place. Import does not
    check the runtime memory budget. Recurrent graphs advance one step per call.
    Feedback starts at zero on the input device with the input dtype and then
    reads the previous output, so ``nir.Delay`` on a feedback path is unsupported.
    Each call updates the supplied state dictionary. Copy it before continuing
    if you need a snapshot for replay.
    ``nir.SumPool2d`` maps to ``layer.AvgPool2d(divisor_override=1)``.
    ``nir.Scale`` multiplies each feature by a fixed factor. Imported weights
    are independent of the original graph.

    :param graph: an NIR graph, a single supported node with a known input shape,
        or the path to an HDF5 file containing an NIR graph.
    :type graph: Union[nir.NIRNode, str, Path]

    :param dt: finite positive step duration in seconds, default ``1e-4``. Neuron
        time constants are interpreted in seconds. ``nir.Delay.delay`` is in
        milliseconds and must be a uniform non-negative integer multiple of
        ``dt * 1000``. Both durations must be finite in milliseconds.
        Only a zero delay maps to zero steps.
    :type dt: float

    :param device: model device, e.g., ``'cpu'`` (default) or ``'cuda'``.
    :type device: str

    :param dtype: model tensor dtype, usually ``torch.float32`` (default) or ``torch.float64``.
    :type dtype: torch.dtype

    :param step_mode: ``'s'`` (default) processes one step ``[B, ...]`` and ``'m'``
        processes a sequence ``[T, B, ...]``. Recurrent graphs support only ``'s'``.
    :type step_mode: str

    :return: the converted SpikingJelly ``fx.GraphModule`` object
    :rtype: torch.fx.GraphModule
    :raises ImportError: If optional dependencies are unavailable; install them
        with ``uv pip install 'spikingjelly[nir]'``
    :raises ValueError: If ``dt`` is non-finite or non-positive, ``step_mode`` is
        invalid, flatten dimensions are out of range, or delays or neuron parameters
        are non-uniform or incompatible with SpikingJelly discretization.
    :raises NotImplementedError: For grouped convolution, multi-step recurrent
        graphs, delays on feedback paths, or graphs without a single input and
        a single output with exactly one incoming edge.
    """
    if nir is None or nirtorch is None:
        raise ImportError(
            "NIR exchange requires nir and nirtorch; "
            "install them with uv pip install 'spikingjelly[nir]'."
        )
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")
    if step_mode not in ("s", "m"):
        raise ValueError("step_mode must be 's' or 'm'.")

    source_is_path = isinstance(graph, (str, Path))
    if source_is_path:
        graph = nir.read(graph)
    if not isinstance(graph, nir.NIRGraph):
        graph = nir.NIRGraph.from_list(graph)
    _validate_graph(graph, step_mode)
    mapper = _NodeMapper(dt=dt)

    gm = nirtorch.nir_to_torch(graph, mapper.map_dict, device=device, dtype=dtype)
    # NIRTorch 2.6 uses state.get(key, torch.zeros(1)) for feedback. A scalar
    # zero follows the other addend's dtype and device without a per-step tensor.
    for module in gm.modules():
        if not isinstance(module, fx.GraphModule):
            continue
        changed = False
        for lookup in module.graph.find_nodes(op="call_method", target="get"):
            state, key, default = lookup.args
            if isinstance(default, fx.Node) and default.target is torch.zeros:
                lookup.args = (state, key, 0)
                module.graph.erase_node(default)
                changed = True
        if changed:
            module.recompile()
    functional.set_step_mode(gm, step_mode)
    logger.info(
        "Import completed: source={} device={} dtype={} step_mode={} modules={}",
        "path" if source_is_path else type(graph).__name__,
        device,
        dtype,
        step_mode,
        sum(1 for _ in gm.modules()),
    )
    return gm
