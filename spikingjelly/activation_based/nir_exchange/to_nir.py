from __future__ import annotations

import operator
from collections import OrderedDict, defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch import fx
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.utils import _pair

from .. import base, layer, neuron
from ..ann2snn.modules import ChannelVoltageScaler, VoltageScaler
from ..functional.conv_bn_fusion import _trace_graph_module, fuse_conv_bn_eval_modules
from ...logger import logger

try:
    import nir
    import nirtorch
    from nirtorch.torch_tracer import NIRTorchTracer
except ImportError as error:
    nir = nirtorch = None
    NIRTorchTracer = fx.Tracer
    logger.info("NIR exchange dependencies unavailable: {}", error)


__all__ = ["export_to_nir"]

_LIBRARY = base.__name__.rpartition(".")[0]


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().to(device="cpu", copy=True).numpy()


def _feature_values(shape: torch.Size, value: float) -> Union[np.ndarray, np.float64]:
    # NIR 1.0.8 tries to compress zero-dimensional arrays, which HDF5 rejects.
    return np.full(shape, value) if shape else np.float64(value)


def _timing_values(shape: torch.Size, value: float) -> Union[np.ndarray, np.float64]:
    if not np.isfinite(value):
        raise ValueError("NIR timing parameters derived from dt must be finite.")
    return _feature_values(shape, value)


def _is_passthrough(module: nn.Module) -> bool:
    return type(module) is nn.Identity or (
        type(module) in (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
        and not module.training
    )


def _is_add(node: fx.Node) -> bool:
    return (
        node.op == "call_function" and node.target in (operator.add, torch.add)
    ) or (node.op == "call_method" and node.target == "add")


def _sum_sources(node: fx.Node, sums: dict[fx.Node, set[fx.Node]]) -> set[fx.Node]:
    inputs = node.all_input_nodes
    if (
        len(inputs) != 2
        or node.kwargs.get("alpha", 1) != 1
        or node.kwargs.get("out") is not None
    ):
        raise NotImplementedError(
            "NIR addition requires two distinct, unscaled tensor inputs."
        )
    # NIRTorch flattens sums to a set of incoming edges, losing multiplicity.
    left, right = (sums.get(source, {source}) for source in inputs)
    if not left.isdisjoint(right):
        raise NotImplementedError("NIR addition requires distinct tensor sources.")
    return left | right


class _ExportTracer(NIRTorchTracer):
    """Diagnose called unmapped leaves and built-in atomic step layers.

    Untraceable built-in layers fail immediately; other diagnostics are reported
    after a successful trace so that model and container errors propagate.
    """

    def __init__(self, module_types: tuple[type[nn.Module], ...], fuse_bn: bool):
        super().__init__(module_types)
        self.module_types = module_types
        self.fuse_bn = fuse_bn
        self.unsupported: dict[str, type[nn.Module]] = {}
        self.multistep_passthrough = False

    def is_library_root(self, root: nn.Module) -> bool:
        # User-defined roots are networks, even when they subclass a mapped layer.
        return type(root).__module__.startswith(("torch.nn.", f"{_LIBRARY}.")) and (
            self.is_leaf_module(root, "") or isinstance(root, base.StepModule)
        )

    def trace(self, root: nn.Module, *args: Any, **kwargs: Any) -> fx.Graph:
        self.multistep_passthrough = getattr(root, "step_mode", "s") == "m"
        # FX only dispatches children to call_module, even for a mapped root.
        if self.is_library_root(root):
            root = nn.Sequential(OrderedDict([(type(root).__name__, root)]))
        graph = super().trace(root, *args, **kwargs)
        if self.unsupported:
            self._raise_unsupported(None)
        return graph

    def call_module(
        self,
        m: nn.Module,
        forward: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        if type(m) in self.module_types or _is_passthrough(m):
            return super().call_module(m, forward, args, kwargs)
        if isinstance(m, base.StepModule) and getattr(m, "step_mode", "s") == "m":
            self.multistep_passthrough = True
        name = self.path_of_module(m)
        if self.is_leaf_module(m, name):
            self.unsupported[name] = type(m)
            return super().call_module(m, forward, args, kwargs)
        if (
            not isinstance(m, base.StepModule)
            or isinstance(m, nn.Sequential)
            or type(m).__module__ == layer.StepModeContainer.__module__
            or not type(m).__module__.startswith(f"{_LIBRARY}.")
        ):
            return super().call_module(m, forward, args, kwargs)

        # Only diagnose built-in atomic step layers; composition errors propagate.
        num_nodes = len(self.graph.nodes)
        try:
            output = super().call_module(m, forward, args, kwargs)
        except (fx.proxy.TraceError, TypeError) as error:
            self.unsupported[name] = type(m)
            self._raise_unsupported(error)
        if any(
            node.op in ("call_function", "call_method") and not _is_add(node)
            for node in list(self.graph.nodes)[num_nodes:]
        ):
            self.unsupported[name] = type(m)
        return output

    def _raise_unsupported(self, cause: Optional[Exception]) -> None:
        modules = ", ".join(
            f"'{name}' ({cls.__module__}.{cls.__qualname__})"
            for name, cls in self.unsupported.items()
        )
        message = f"NIR exchange does not support these modules: {modules}."
        if not self.fuse_bn and any(
            issubclass(cls, _BatchNorm) for cls in self.unsupported.values()
        ):
            message += (
                " Pass fuse_bn=True with an eval() model to fuse a BatchNorm that "
                "directly follows a Conv1d or Conv2d; other BatchNorm placements "
                "and other export restrictions stay unsupported."
            )
        raise NotImplementedError(message) from cause


class _ModuleMapper:
    def __init__(self, dt: float):
        self.dt = dt
        self.module_io_shapes = defaultdict(deque)

    def trace_with_shapes(
        self, net: nn.Module, example_input: torch.Tensor, tracer: _ExportTracer
    ) -> fx.GraphModule:
        with base._temporary_memories(net):
            gm = _trace_graph_module(net, tracer)
            # NIRTorch drops secondary placeholders and tensor constants.
            inputs = [n for n in gm.graph.nodes if n.op == "placeholder"]
            if any(n.users for n in inputs[1:]):
                raise NotImplementedError(
                    "NIR exchange requires a single tensor input."
                )
            with torch.no_grad():
                output = ShapeProp(gm).propagate(example_input)
        if not isinstance(output, torch.Tensor):
            raise NotImplementedError("NIR exchange requires a single tensor output.")

        changed = False
        sums = {}
        for node in gm.graph.nodes:
            if node.op == "get_attr" and node.users:
                raise NotImplementedError(
                    f"NIR cannot preserve tensor constant '{node.target}' as a graph input."
                )
            if node.op == "output" and node.args[0] in sums:
                raise NotImplementedError(
                    "NIRTorch cannot sum inputs directly at the graph output."
                )
            if _is_add(node):
                sums[node] = _sum_sources(node, sums)
                if node.target is torch.add:
                    node.target = operator.add
                    node.args = tuple(node.all_input_nodes)
                    node.kwargs = {}
                    changed = True
            if node.op != "call_module" or "tensor_meta" not in node.meta:
                continue

            module = gm.get_submodule(node.target)
            if _is_passthrough(module):
                # Run ShapeProp before removing dropout so PyTorch still checks the rank.
                node.replace_all_uses_with(node.all_input_nodes[0])
                gm.graph.erase_node(node)
                changed = True
                continue
            if (
                isinstance(module, base.MemoryModule)
                and module in self.module_io_shapes
            ):
                raise NotImplementedError(
                    f"NIR cannot preserve shared state across calls to '{node.target}' "
                    f"({type(module).__name__})."
                )
            # NIRTorch maps each call in FX order, even when a layer is reused.
            self.module_io_shapes[module].append(
                (
                    node.all_input_nodes[0].meta["tensor_meta"].shape,
                    node.meta["tensor_meta"].shape,
                )
            )
        if changed:
            gm.recompile()
        return gm

    @property
    def map_dict(self) -> dict:
        return {
            nn.Linear: self.map_linear,
            layer.Linear: self.map_linear,
            VoltageScaler: self.map_scale,
            ChannelVoltageScaler: self.map_scale,
            nn.Conv1d: self.map_conv,
            layer.Conv1d: self.map_conv,
            nn.Conv2d: self.map_conv,
            layer.Conv2d: self.map_conv,
            nn.AvgPool2d: self.map_avgpool2d,
            layer.AvgPool2d: self.map_avgpool2d,
            nn.AdaptiveAvgPool2d: self.map_avgpool2d,
            layer.AdaptiveAvgPool2d: self.map_avgpool2d,
            nn.Flatten: self.map_flatten,
            layer.Flatten: self.map_flatten,
            layer.Delay: self.map_delay,
            neuron.IFNode: self.map_if,
            neuron.LIFNode: self.map_lif,
            neuron.ParametricLIFNode: self.map_lif,
            neuron.CUBALIFNode: self.map_cuba_lif,
        }

    def map_linear(self, module: nn.Linear) -> nir.NIRNode:
        if module.bias is None:
            return nir.Linear(_to_numpy(module.weight))
        return nir.Affine(_to_numpy(module.weight), _to_numpy(module.bias))

    def map_scale(
        self, module: Union[VoltageScaler, ChannelVoltageScaler]
    ) -> nir.Scale:
        shape = self._feature_shape(module)
        scale = _to_numpy(module.scale)
        if isinstance(module, ChannelVoltageScaler) and scale.ndim:
            # ChannelVoltageScaler sees a batch axis even in multi-step mode.
            axis = module.channel_dim % (len(shape) + 1)
            if axis == 0:
                raise NotImplementedError("NIR Scale cannot depend on the batch axis.")
            scale = scale.reshape((-1,) + (1,) * (len(shape) - axis))
        return nir.Scale(np.broadcast_to(scale, shape)[()])

    def map_conv(
        self, module: Union[nn.Conv1d, nn.Conv2d]
    ) -> Union[nir.Conv1d, nir.Conv2d]:
        if module.groups != 1:
            raise NotImplementedError(
                "Grouped convolutions are not supported by NIR exchange."
            )
        if module.padding_mode != "zeros":
            raise NotImplementedError(
                "NIR exchange supports only zero-padded convolutions."
            )

        weight = _to_numpy(module.weight)
        bias = (
            _to_numpy(module.bias)
            if module.bias is not None
            else np.zeros(weight.shape[0], dtype=weight.dtype)
        )
        input_shape, output_shape = self.module_io_shapes[module].popleft()
        if isinstance(module, nn.Conv1d):
            return nir.Conv1d(
                input_shape=input_shape[-1],
                weight=weight,
                stride=module.stride[0],
                padding=module.padding
                if isinstance(module.padding, str)
                else module.padding[0],
                dilation=module.dilation[0],
                groups=module.groups,
                bias=bias,
            )

        node = nir.Conv2d(
            input_shape=tuple(input_shape[-2:]),
            weight=weight,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=bias,
        )
        inferred = node.output_type["output"]
        if not np.array_equal(inferred, output_shape[-3:]):
            raise ValueError(
                f"nir.Conv2d inferred output shape {inferred.tolist()} instead of "
                f"{list(output_shape[-3:])} for kernel {module.kernel_size}. "
                "Use an NIR version with rectangular kernel support on both sides."
            )
        return node

    def map_avgpool2d(
        self, module: Union[nn.AvgPool2d, nn.AdaptiveAvgPool2d]
    ) -> nir.NIRNode:
        input_shape, output_shape = self.module_io_shapes[module].popleft()
        if isinstance(module, nn.AdaptiveAvgPool2d):
            h, w = input_shape[-2:]
            out_h, out_w = output_shape[-2:]
            if (
                not (0 < out_h <= h and 0 < out_w <= w)
                or h % out_h > 1
                or w % out_w > 1
            ):
                raise NotImplementedError(
                    "AdaptiveAvgPool2d requires a fixed kernel and stride for NIR export."
                )
            # A remainder of one makes adjacent windows overlap by one element.
            sh, sw = h // out_h, w // out_w
            module = nn.AvgPool2d((sh + h % out_h, sw + w % out_w), stride=(sh, sw))
        if (
            module.ceil_mode
            or module.divisor_override not in (None, 1)
            or (
                module.divisor_override is None
                and np.any(module.padding)
                and not module.count_include_pad
            )
        ):
            raise NotImplementedError(
                "NIR does not represent this AvgPool2d configuration."
            )
        pool = nir.SumPool2d if module.divisor_override == 1 else nir.AvgPool2d
        node = pool(
            kernel_size=np.asarray(_pair(module.kernel_size)),
            stride=np.asarray(_pair(module.stride)),
            padding=np.asarray(_pair(module.padding)),
        )
        # A leading pool has no preceding layer for NIRTorch to infer shapes from.
        node.input_type = {"input": np.asarray(input_shape[-3:])}
        node.output_type = {"output": np.asarray(output_shape[-3:])}
        return node

    def map_flatten(self, module: nn.Flatten) -> nir.Flatten:
        shape = self._feature_shape(module)
        start_dim, end_dim = module.start_dim, module.end_dim
        if start_dim == 0 or start_dim < -len(shape):
            raise NotImplementedError("NIR Flatten cannot include the batch dimension.")
        start_dim = start_dim - 1 if start_dim > 0 else start_dim
        end_dim = end_dim - 1 if end_dim > 0 else end_dim

        return nir.Flatten(
            input_type=shape,
            start_dim=start_dim,
            end_dim=end_dim,
        )

    def _feature_shape(self, module: nn.Module) -> torch.Size:
        type_start = 2 if getattr(module, "step_mode", "s") == "m" else 1
        input_shape, _ = self.module_io_shapes[module].popleft()
        return input_shape[type_start:]

    def map_delay(self, module: layer.Delay) -> nir.Delay:
        delay_ms = module.delay_steps * (self.dt * 1000.0)
        return nir.Delay(delay=_timing_values(self._feature_shape(module), delay_ms))

    @staticmethod
    def _hard_reset(module: neuron.BaseNode) -> float:
        if module.v_reset is None:
            raise NotImplementedError("NIR does not distinguish soft reset.")
        return module.v_reset

    def map_if(self, module: neuron.IFNode) -> nir.IF:
        shape = self._feature_shape(module)
        v_reset = self._hard_reset(module)

        return nir.IF(
            r=_timing_values(shape, 1.0 / self.dt),
            v_threshold=_feature_values(shape, module.v_threshold),
            v_reset=_feature_values(shape, v_reset),
        )

    def map_lif(
        self, module: Union[neuron.LIFNode, neuron.ParametricLIFNode]
    ) -> nir.LIF:
        if isinstance(module, neuron.ParametricLIFNode):
            reciprocal_tau = module.w.sigmoid().item()
            if not 0 < reciprocal_tau < 1:
                raise ValueError(
                    "ParametricLIFNode requires 0 < sigmoid(w) < 1 for NIR export."
                )
            tau = 1.0 / reciprocal_tau
        else:
            tau = module.tau
        v_reset = self._hard_reset(module)
        shape = self._feature_shape(module)

        return nir.LIF(
            tau=_timing_values(shape, tau * self.dt),
            r=_timing_values(shape, 1.0 if module.decay_input else tau),
            v_leak=_feature_values(shape, v_reset),
            v_threshold=_feature_values(shape, module.v_threshold),
            v_reset=_feature_values(shape, v_reset),
        )

    def map_cuba_lif(self, module: neuron.CUBALIFNode) -> nir.CubaLIF:
        if not 0.0 <= module.c_decay < 1.0:
            raise ValueError("CUBALIFNode.c_decay must be in [0, 1).")
        if not 0.0 <= module.v_decay < 1.0:
            raise ValueError("CUBALIFNode.v_decay must be in [0, 1).")

        shape = self._feature_shape(module)
        v_reset = self._hard_reset(module)
        tau_syn = self.dt / (1.0 - module.c_decay)
        tau_mem = self.dt / (1.0 - module.v_decay)
        return nir.CubaLIF(
            tau_syn=_timing_values(shape, tau_syn),
            tau_mem=_timing_values(shape, tau_mem),
            r=_timing_values(shape, tau_mem / self.dt),
            v_leak=_feature_values(shape, 0.0),
            v_threshold=_feature_values(shape, module.v_threshold),
            v_reset=_feature_values(shape, v_reset),
            w_in=_timing_values(shape, tau_syn / self.dt),
        )


def export_to_nir(
    net: nn.Module,
    example_input: torch.Tensor,
    save_path: Optional[Union[str, Path]] = None,
    dt: float = 1e-4,
    fuse_bn: bool = False,
) -> nir.NIRNode:
    r"""
    **API Language** - :ref:`中文 <export_to_nir-cn>` | :ref:`English <export_to_nir-en>`

    ----

    .. _export_to_nir-cn:

    * **中文**

    将 SpikingJelly 的模型转换为 `NIR（Neuromorphic Intermediate Representation） <https://neuroir.org/docs/index.html>`_ 图，
    以供后续转换到其它框架或部署到神经形态芯片上。本函数会自动通过示例输入 ``example_input``
    推导每个模块的输入输出形状，将 SpikingJelly 或 PyTorch 模块转换为对应的 NIR 节点。

    不支持层的名称与类型诊断覆盖实际调用的未映射 FX 叶模块，以及内置 SpikingJelly 原子步进层。
    已知内置层无法追踪时立即报错；其他层诊断在追踪成功后报告。模型、自定义模块及组合容器的
    追踪异常原样传播。未调用的模块不会阻止导出；此诊断不检查任意 FX 运算的支持情况。

    导出成功或失败后均恢复已注册的记忆对象和神经元的 ``v_seq`` 引用，并清理形状推导时 FX 新增的张量常量。
    请自行保护其他可变属性，例如自定义 ``forward`` 中的计数器。
    追踪和形状推导会临时替换模型的记忆。导出期间请暂停对同一实例的推理与训练，或使用独立实例。
    导出结果保存权重副本和连接，不包含运行中的膜电位或延迟队列。
    ``VoltageScaler`` 和 ``ChannelVoltageScaler`` 按示例特征形状导出为
    ``nir.Scale``，通道缩放不能依赖批量轴。
    ``Identity`` 和评估模式的 ``Dropout`` 层不产生计算节点。
    ``AvgPool2d(divisor_override=1)`` 映射到 ``nir.SumPool2d``。
    ``AdaptiveAvgPool2d`` 按示例输入导出为固定窗口的 ``nir.AvgPool2d``。
    每个空间维的输出尺寸须为正且不超过输入尺寸，输入尺寸除以输出尺寸的余数须为 0 或 1。

    :param net: 需要转换的 SpikingJelly / PyTorch 模型
    :type net: torch.nn.Module

    :param example_input: 用于推导 ``net`` 中各个子模块输入输出形状的示例输入张量。
        其 dtype、device、批量维和可选时间维应与 ``net`` 的实际输入一致
    :type example_input: torch.Tensor

    :param save_path: 转换后的 NIR 图保存路径。如果不为 ``None``，函数会将 NIR 图写入指定的
        HDF5 文件。默认为 ``None`` ，即不保存 NIR 图
    :type save_path: Optional[Union[str, Path]]

    :param dt: 有限正时间步长，单位为秒，默认 ``1e-4``。神经元时间常量仍以秒保存。
        ``layer.Delay`` 的延迟以毫秒保存，即 ``delay_steps * dt * 1000``。
    :type dt: float

    :param fuse_bn: 默认 ``False`` ，不支持 ``BatchNorm`` 。设为 ``True`` 时，
        将紧跟在 ``Conv1d`` / ``Conv2d`` 后的 ``BatchNorm1d`` / ``BatchNorm2d``
        融合进卷积。模型须已处于 ``eval()`` 模式，融合不原地修改模型或切换模式。
        其他限制仍适用，例如不支持 ``Linear`` 后的 ``BatchNorm`` 。
    :type fuse_bn: bool

    :return: 通常为 ``nir.NIRGraph``。直接传入单个映射层时返回对应的 NIR 节点。
        写入文件时单个节点也会包装为带输入和输出的图。
    :rtype: nir.NIRNode
    :raises ImportError: 缺少可选依赖；使用 ``uv pip install 'spikingjelly[nir]'`` 安装
    :raises ValueError: ``dt`` 非有限或非正、换算后的时间参数非有限、NIR 推导的卷积输出形状与实际不符、
        PLIF 的 ``sigmoid(w)`` 不在开区间 (0, 1) 内、CUBALIF 衰减参数超出可转换范围，或 ``fuse_bn=True`` 时
        ``net`` 仍处于训练模式、匹配到的 ``BatchNorm`` 未跟踪运行统计量
    :raises NotImplementedError: 使用软重置、分组卷积、不支持的层、池化或加法，
        展平批量维、使用额外输入或常量张量分支、产生多个输出或重复调用同一有状态层。

    ----

    .. _export_to_nir-en:

    * **English**

    Convert a SpikingJelly model to a `NIR (Neuromorphic Intermediate Representation) <https://neuroir.org/docs/index.html>`_ graph
    for conversion to other frameworks or deployment on neuromorphic hardware.
    This function automatically infers the input and output shapes of each submodule
    using ``example_input``, and converts SpikingJelly or PyTorch modules to the
    corresponding NIR nodes.

    Name-and-type diagnostics cover called unmapped FX leaf modules and built-in
    SpikingJelly atomic step layers. Untraceable known built-in layers fail
    immediately; other layer diagnostics are reported after a successful trace.
    Tracing errors from models, custom modules, and composition containers
    propagate unchanged. Unused modules do not prevent export; these diagnostics
    do not validate support for arbitrary FX operations.

    On success or failure, export restores registered memories and neuron ``v_seq``
    references and removes FX tensor constants from shape inference. Protect other
    mutable attributes such as counters in custom ``forward`` methods yourself. The graph
    stores copies of weights and connections, excluding live voltages and delay queues.
    Tracing and shape inference temporarily replace the model's memories. Pause
    inference and training on the same instance during export or use a separate instance.
    ``VoltageScaler`` and ``ChannelVoltageScaler`` export as ``nir.Scale`` for the
    example feature shape. Channel scaling cannot depend on the batch axis.
    ``Identity`` and evaluation-mode ``Dropout`` add no computational nodes.
    ``AvgPool2d(divisor_override=1)`` maps to ``nir.SumPool2d``.
    ``AdaptiveAvgPool2d`` exports as fixed-window ``nir.AvgPool2d`` for the example shape.
    Each spatial output size must be positive and at most the input size.
    Dividing input by output size must leave a remainder of zero or one.

    :param net: the SpikingJelly / PyTorch model to convert
    :type net: torch.nn.Module

    :param example_input: an example input tensor used to infer the input and
        output shapes of each submodule in ``net``. Its dtype, device, batch
        dimension, and optional time dimension must match the actual model input
    :type example_input: torch.Tensor

    :param save_path: the path to save the converted NIR graph. If not ``None``,
        the NIR graph will be written to the specified HDF5 file. Defaults to
        ``None``, which means the NIR graph will not be saved
    :type save_path: Optional[Union[str, Path]]

    :param dt: finite positive step duration in seconds, default ``1e-4``. Neuron
        time constants remain in seconds. ``layer.Delay`` durations are stored in
        milliseconds as ``delay_steps * dt * 1000``.
    :type dt: float

    :param fuse_bn: By default (``False``), ``BatchNorm`` is unsupported. With
        ``True``, fold ``BatchNorm1d`` / ``BatchNorm2d`` directly after ``Conv1d`` /
        ``Conv2d`` into the convolution. Fusion requires ``eval()`` and does not
        modify the model in place or switch modes. Other restrictions still apply,
        including no support for ``BatchNorm`` after ``Linear``.
    :type fuse_bn: bool

    :return: a ``nir.NIRGraph``, or the corresponding NIR node when given a single
        mapped layer directly. Files always contain a graph with input and output nodes.
    :rtype: nir.NIRNode
    :raises ImportError: If optional dependencies are unavailable; install them
        with ``uv pip install 'spikingjelly[nir]'``
    :raises ValueError: If ``dt`` is non-finite or non-positive, a derived timing
        parameter is non-finite, NIR infers an
        incorrect convolution output shape, PLIF ``sigmoid(w)`` is outside the
        open interval (0, 1), CUBALIF decay parameters cannot
        be represented, or ``fuse_bn=True`` while ``net`` is still in training
        mode or a matched ``BatchNorm`` does not track running statistics
    :raises NotImplementedError: If the model uses soft reset, grouped convolution,
        unsupported layers, pooling or addition, flattens the batch axis, produces
        multiple outputs, uses extra inputs or constant tensor branches, or calls
        the same stateful layer more than once.
    """
    if nir is None or nirtorch is None:
        raise ImportError(
            "NIR exchange requires nir and nirtorch; "
            "install them with uv pip install 'spikingjelly[nir]'."
        )
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive.")
    if fuse_bn and net.training:
        raise ValueError("fuse_bn=True requires an eval() model.")

    mapper = _ModuleMapper(dt)
    module_map = mapper.map_dict
    tracer = _ExportTracer(tuple(module_map), fuse_bn)
    # Voltage traces are outside registered memories and either FX pass can change them.
    traces = [(m, m.v_seq) for m in net.modules() if isinstance(m, neuron.BaseNode)]
    try:
        if fuse_bn and (
            not tracer.is_library_root(net)
            or (type(net) is layer.StepModeContainer and net.step_mode == "s")
        ):
            net = fuse_conv_bn_eval_modules(net)
        gm = mapper.trace_with_shapes(net, example_input, tracer)
    finally:
        for module, trace in traces:
            module.v_seq = trace

    if type(net) in module_map:
        graph = module_map[type(net)](net)
    elif len(gm.graph.nodes) == 2:
        shape = example_input.shape[2 if tracer.multistep_passthrough else 1 :]
        graph = nir.NIRGraph.from_list(nir.Input(np.asarray(shape)))
    else:
        graph = nirtorch.torch_to_nir(
            gm, module_map, default_dict=None, type_check=True
        )
        if len(graph.outputs) != 1:
            raise NotImplementedError("Unused branches create multiple NIR outputs.")

    if save_path is not None:
        # nir.read expects a graph even for a single layer.
        nir.write(
            save_path,
            graph if isinstance(graph, nir.NIRGraph) else nir.NIRGraph.from_list(graph),
        )
    logger.info(
        "Export completed: model={} device={} dtype={} dt={} save_path={}",
        type(net).__name__,
        example_input.device,
        example_input.dtype,
        dt,
        save_path,
    )
    return graph
