from __future__ import annotations

import copy
import operator
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch import fx
from torch.fx.passes.shape_prop import ShapeProp
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils._pytree import tree_map

from .. import base, layer, neuron
from ..functional.conv_bn_fusion import fuse_conv_bn_eval_modules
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
    return x.detach().cpu().numpy()


class _ExportTracer(NIRTorchTracer):
    """Diagnose called unmapped leaves and built-in atomic step layers.

    Untraceable built-in layers fail immediately; other diagnostics are reported
    after a successful trace so that model and container errors propagate.
    """

    def __init__(
        self, module_types: tuple[type[nn.Module], ...], fuse_bn: bool = False
    ):
        super().__init__(module_types)
        self.module_types = module_types
        self.fuse_bn = fuse_bn
        self.unsupported: dict[str, nn.Module] = {}

    def trace(self, root: nn.Module, *args: Any, **kwargs: Any) -> fx.Graph:
        # fx does not dispatch the root to call_module: check a library module as a
        # child. A user-defined root is a network, so its own errors propagate.
        if (
            type(root) not in self.module_types
            and type(root).__module__.startswith(("torch.nn.", f"{_LIBRARY}."))
            and (self.is_leaf_module(root, "") or isinstance(root, base.StepModule))
        ):
            wrapper = nn.Sequential(OrderedDict([(type(root).__name__, root)]))
            _ExportTracer(self.module_types, self.fuse_bn).trace(wrapper)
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
        if type(m) in self.module_types:
            return super().call_module(m, forward, args, kwargs)
        name = self.path_of_module(m)
        if self.is_leaf_module(m, name):
            self._record_unsupported(name, m)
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
            self._record_unsupported(name, m)
            self._raise_unsupported(error)
        if any(
            (node.op == "call_function" and node.target is not operator.add)
            or (node.op == "call_method" and node.target != "add")
            for node in list(self.graph.nodes)[num_nodes:]
        ):
            self._record_unsupported(name, m)
        return output

    def _record_unsupported(self, name: str, module: nn.Module) -> None:
        self.unsupported[name] = module

    def _raise_unsupported(self, cause: Optional[Exception]) -> None:
        modules = ", ".join(
            f"'{name}' ({type(module).__module__}.{type(module).__qualname__})"
            for name, module in self.unsupported.items()
        )
        message = f"NIR exchange does not support these modules: {modules}."
        if not self.fuse_bn and any(
            isinstance(module, _BatchNorm) for module in self.unsupported.values()
        ):
            message += (
                " Pass fuse_bn=True with an eval() model to fuse a BatchNorm that "
                "directly follows a Conv1d or Conv2d; other BatchNorm placements "
                "and other export restrictions stay unsupported."
            )
        raise NotImplementedError(message) from cause


class _ModuleMapper:
    def __init__(
        self,
        net: nn.Module,
        example_input: torch.Tensor,
        dt: float = 1e-4,
        fuse_bn: bool = False,
    ):
        self.dt = dt
        self.net = net
        self.fuse_bn = fuse_bn
        self.module_io_shape = {}
        self.set_module_io_shape(example_input)

    def set_module_io_shape(self, example_input: torch.Tensor):
        # Memory slots can contain nested non-leaf tensors, which deepcopy rejects.
        memories = tree_map(
            lambda value: (
                value.detach().clone()
                if isinstance(value, torch.Tensor)
                else copy.deepcopy(value)
            ),
            base.extract_memories(self.net),
        )
        try:
            tracer = _ExportTracer(tuple(self.map_dict), self.fuse_bn)
            graph = tracer.trace(self.net)
            gm = fx.GraphModule(tracer.root, graph)
            with torch.no_grad():
                ShapeProp(gm).propagate(example_input)
        finally:
            base.load_memories(self.net, memories)

        for node in gm.graph.nodes:
            if node.op != "call_module":
                continue
            if "tensor_meta" not in node.meta:
                continue

            module = gm.get_submodule(node.target)
            input_shapes = []
            for in_node in node.all_input_nodes:
                if "tensor_meta" in in_node.meta:
                    input_shapes.append(in_node.meta["tensor_meta"].shape)
            input_shape = input_shapes[0]  # most modules has only one input
            self.module_io_shape[module] = input_shape

    @property
    def map_dict(self) -> dict:
        return {
            nn.Linear: self.map_linear,
            layer.Linear: self.map_linear,
            nn.Conv1d: self.map_conv1d,
            layer.Conv1d: self.map_conv1d,
            nn.Conv2d: self.map_conv2d,
            layer.Conv2d: self.map_conv2d,
            nn.AvgPool2d: self.map_avgpool2d,
            layer.AvgPool2d: self.map_avgpool2d,
            nn.Flatten: self.map_flatten,
            layer.Flatten: self.map_flatten,
            neuron.IFNode: self.map_if,
            neuron.LIFNode: self.map_lif,
            neuron.ParametricLIFNode: self.map_plif,
            neuron.CUBALIFNode: self.map_cuba_lif,
        }

    def map_linear(self, module: nn.Linear) -> nir.NIRNode:
        if module.bias is None:
            return nir.Linear(_to_numpy(module.weight))
        return nir.Affine(_to_numpy(module.weight), _to_numpy(module.bias))

    @staticmethod
    def _validate_conv(module: nn.Module) -> None:
        if module.groups != 1:
            raise NotImplementedError(
                "Grouped convolutions are not supported by NIR exchange."
            )
        if module.padding_mode != "zeros":
            raise NotImplementedError(
                "NIR exchange supports only zero-padded convolutions."
            )

    def map_conv1d(self, module: nn.Conv1d) -> nir.Conv1d:
        self._validate_conv(module)
        weight = _to_numpy(module.weight)
        bias = (
            _to_numpy(module.bias)
            if module.bias is not None
            else np.zeros(weight.shape[0], dtype=weight.dtype)
        )
        padding = (
            module.padding if isinstance(module.padding, str) else module.padding[0]
        )
        return nir.Conv1d(
            input_shape=self.module_io_shape[module][-1],
            weight=weight,
            stride=module.stride[0],
            padding=padding,
            dilation=module.dilation[0],
            groups=module.groups,
            bias=bias,
        )

    def map_conv2d(self, module: nn.Conv2d) -> nir.Conv2d:
        self._validate_conv(module)
        weight = _to_numpy(module.weight)
        bias = (
            _to_numpy(module.bias)
            if module.bias is not None
            else np.zeros(weight.shape[0], dtype=weight.dtype)
        )
        height, width = self.module_io_shape[module][-2:]
        return nir.Conv2d(
            input_shape=(height, width),
            weight=weight,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=bias,
        )

    def map_avgpool2d(self, module: nn.AvgPool2d) -> nir.NIRNode:
        if (
            module.ceil_mode
            or (np.any(module.padding) and not module.count_include_pad)
            or module.divisor_override is not None
        ):
            raise NotImplementedError(
                "NIR does not represent this AvgPool2d configuration."
            )
        return nir.AvgPool2d(
            kernel_size=module.kernel_size,
            stride=module.stride,
            padding=module.padding,
        )

    def map_flatten(self, module: nn.Flatten) -> nir.Flatten:
        start_dim, end_dim = module.start_dim, module.end_dim
        start_dim = start_dim - 1 if start_dim > 0 else start_dim
        end_dim = end_dim - 1 if end_dim > 0 else end_dim

        input_shape = self.module_io_shape[module]
        input_type_start = 1
        if hasattr(module, "step_mode") and module.step_mode == "m":
            input_type_start = 2

        return nir.Flatten(
            input_type=input_shape[input_type_start:],  # remove the T and B dims
            start_dim=start_dim,
            end_dim=end_dim,
        )

    def _neuron_shape(self, module: nn.Module) -> torch.Size:
        type_start = 1 if module.step_mode == "s" else 2
        return self.module_io_shape[module][type_start:]

    @staticmethod
    def _hard_reset(module: neuron.BaseNode) -> float:
        if module.v_reset is None:
            raise NotImplementedError("NIR does not distinguish soft reset.")
        return module.v_reset

    def map_if(self, module: neuron.IFNode) -> nir.IF:
        shape = self._neuron_shape(module)
        v_reset = self._hard_reset(module)

        return nir.IF(
            r=np.full(shape, 1.0 / self.dt),
            v_threshold=np.full(shape, module.v_threshold),
            v_reset=np.full(shape, v_reset),
        )

    def map_lif(self, module: neuron.LIFNode) -> nir.LIF:
        tau = module.tau
        v_reset = self._hard_reset(module)
        shape = self._neuron_shape(module)

        return nir.LIF(
            tau=np.full(shape, tau * self.dt),
            r=np.full(shape, 1.0 if module.decay_input else tau),
            v_leak=np.full(shape, v_reset),
            v_threshold=np.full(shape, module.v_threshold),
            v_reset=np.full(shape, v_reset),
        )

    def map_plif(self, module: neuron.ParametricLIFNode) -> nir.LIF:
        tau = 1.0 / module.w.sigmoid().item()
        v_reset = self._hard_reset(module)
        shape = self._neuron_shape(module)

        return nir.LIF(
            tau=np.full(shape, tau * self.dt),
            r=np.full(shape, 1.0 if module.decay_input else tau),
            v_leak=np.full(shape, v_reset),
            v_threshold=np.full(shape, module.v_threshold),
            v_reset=np.full(shape, v_reset),
        )

    def map_cuba_lif(self, module: neuron.CUBALIFNode) -> nir.CubaLIF:
        if not 0.0 <= module.c_decay < 1.0:
            raise ValueError("CUBALIFNode.c_decay must be in [0, 1).")
        if not 0.0 <= module.v_decay < 1.0:
            raise ValueError("CUBALIFNode.v_decay must be in [0, 1).")

        shape = self._neuron_shape(module)
        v_reset = self._hard_reset(module)
        tau_syn = self.dt / (1.0 - module.c_decay)
        tau_mem = self.dt / (1.0 - module.v_decay)
        return nir.CubaLIF(
            tau_syn=np.full(shape, tau_syn),
            tau_mem=np.full(shape, tau_mem),
            r=np.full(shape, tau_mem / self.dt),
            v_leak=np.zeros(shape),
            v_threshold=np.full(shape, module.v_threshold),
            v_reset=np.full(shape, v_reset),
            w_in=np.full(shape, tau_syn / self.dt),
        )


def export_to_nir(
    net: nn.Module,
    example_input: torch.Tensor,
    save_path: Optional[Union[str, Path]] = None,
    dt: float = 1e-4,
    fuse_bn: bool = False,
) -> nir.NIRGraph:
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

    ``BatchNorm`` 默认不在支持范围内。 ``fuse_bn=True`` 时，本函数要求 ``net`` 已经处于
    ``eval()`` 模式，调用
    ``spikingjelly.activation_based.functional.conv_bn_fusion.fuse_conv_bn_eval_modules``
    把紧跟在 ``Conv1d`` / ``Conv2d`` 之后的 ``BatchNorm1d`` / ``BatchNorm2d`` （ ``torch.nn`` 或
    :mod:`spikingjelly.activation_based.layer` ）融合进卷积，再对返回的 ``fx.GraphModule``
    做形状推导、诊断与追踪。 ``net`` 不会被修改，也不会被切换模式。 ``Linear`` 后接
    ``BatchNorm`` 、不跟踪运行统计量的 ``BatchNorm`` 等无法融合的场景，以及分组卷积、 ``Conv3d``
    等其它导出限制仍然生效。默认的 ``fuse_bn=False`` 行为不变；此时报告的不支持层中包含
    ``BatchNorm`` ，错误信息会提示 ``fuse_bn=True`` 。

    :param net: 需要转换的 SpikingJelly / PyTorch 模型
    :type net: torch.nn.Module

    :param example_input: 用于推导 ``net`` 中各个子模块输入输出形状的示例输入张量。
        其 dtype、device、批量维和可选时间维应与 ``net`` 的实际输入一致
    :type example_input: torch.Tensor

    :param save_path: 转换后的 NIR 图保存路径。如果不为 ``None``，函数会将 NIR 图写入指定的
        HDF5 文件。默认为 ``None`` ，即不保存 NIR 图
    :type save_path: Optional[Union[str, Path]]

    :param dt: 网络时间步长，单位为秒，用于计算 NIR 神经元节点的时间常量等超参数。默认值为 ``1e-4``，
        与大多数兼容 NIR 的框架一致
    :type dt: float

    :param fuse_bn: 是否在导出前融合紧跟在 ``Conv1d`` / ``Conv2d`` 之后的 ``BatchNorm`` 。
        默认为 ``False`` ，即不做任何融合。设为 ``True`` 时， ``net`` 必须已经处于 ``eval()``
        模式；本函数不会修改 ``net`` ，也不会切换其模式
    :type fuse_bn: bool

    :return: 转换得到的 NIRGraph 对象
    :rtype: nir.NIRGraph
    :raises ImportError: 缺少可选依赖；使用 ``uv pip install 'spikingjelly[nir]'`` 安装
    :raises ValueError: ``dt`` 非正，CUBALIF 衰减参数超出可转换范围，或 ``fuse_bn=True`` 时
        ``net`` 仍处于训练模式、匹配到的 ``BatchNorm`` 未跟踪运行统计量
    :raises NotImplementedError: 模型使用 soft reset、grouped convolution 或 NIR 无法表示的层配置，
        或在上述诊断范围内调用了不支持的层，此时错误信息包含层的名称和类型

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

    ``BatchNorm`` is not supported by default. With ``fuse_bn=True``, ``net`` must
    already be in ``eval()`` mode, and
    ``spikingjelly.activation_based.functional.conv_bn_fusion.fuse_conv_bn_eval_modules``
    folds each ``BatchNorm1d`` / ``BatchNorm2d`` that directly follows a ``Conv1d``
    / ``Conv2d`` (from ``torch.nn`` or :mod:`spikingjelly.activation_based.layer`)
    into the convolution; shape inference, diagnostics, and tracing then run on the
    returned ``fx.GraphModule``. ``net`` is neither modified nor switched between
    modes. Combinations that cannot be fused, such as ``BatchNorm`` after a
    ``Linear`` or a ``BatchNorm`` without running statistics, and other export
    restrictions such as grouped convolutions or ``Conv3d``, still apply. The
    default ``fuse_bn=False`` keeps the previous behaviour, and the error message
    points to ``fuse_bn=True`` when a reported unsupported layer is a
    ``BatchNorm``.

    :param net: the SpikingJelly / PyTorch model to convert
    :type net: torch.nn.Module

    :param example_input: an example input tensor used to infer the input and
        output shapes of each submodule in ``net``. Its dtype, device, batch
        dimension, and optional time dimension must match the actual model input
    :type example_input: torch.Tensor

    :param save_path: the path to save the converted NIR graph. If not ``None``,
        the NIR graph will be written to the specified HDF5 file. Defaults to
        `None`, which means the NIR graph will not be saved
    :type save_path: Optional[Union[str, Path]]

    :param dt: simulation time step in seconds, used to compute time constants
        and other hyperparameters for NIR neuron nodes. The default value is ``1e-4``,
        consistent with other frameworks that support NIR
    :type dt: float

    :param fuse_bn: whether to fuse each ``BatchNorm`` that directly follows a
        ``Conv1d`` / ``Conv2d`` before export. Defaults to ``False``, which fuses
        nothing. With ``True``, ``net`` must already be in ``eval()`` mode; this
        function neither modifies ``net`` nor switches its mode
    :type fuse_bn: bool

    :return: the converted NIRGraph object
    :rtype: nir.NIRGraph
    :raises ImportError: If optional dependencies are unavailable; install them
        with ``uv pip install 'spikingjelly[nir]'``
    :raises ValueError: If ``dt`` is not positive, CUBALIF decay parameters cannot
        be represented, or ``fuse_bn=True`` while ``net`` is still in training
        mode or a matched ``BatchNorm`` does not track running statistics
    :raises NotImplementedError: If the model uses soft reset, grouped convolution,
        or another layer configuration that NIR cannot represent, or calls
        unsupported layers within the diagnostic scope above; the message
        includes their names and types
    """
    if nir is None or nirtorch is None:
        raise ImportError(
            "NIR exchange requires nir and nirtorch; "
            "install them with uv pip install 'spikingjelly[nir]'."
        )
    if dt <= 0:
        raise ValueError("dt must be positive.")

    if fuse_bn:
        net = fuse_conv_bn_eval_modules(net)

    mapper = _ModuleMapper(net, example_input, dt=dt, fuse_bn=fuse_bn)

    graph = nirtorch.torch_to_nir(net, mapper.map_dict, type_check=True)

    if save_path is not None:
        nir.write(save_path, graph)
    logger.info(
        "Export completed: model={} device={} dtype={} dt={} save_path={}",
        type(net).__name__,
        example_input.device,
        example_input.dtype,
        dt,
        save_path,
    )
    return graph
