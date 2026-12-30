from collections import defaultdict
from math import prod
from typing import Any, Callable

import torch
import torch.nn as nn

from ._aten import (
    _adaptive_pool_window_elements,
    _convolution_args,
    _matrix_args,
    _projection_rules,
)
from .base import BaseCounter, is_binary_tensor

aten = torch.ops.aten
__all__ = ["ACCounter"]


def _spike_nnz(x: torch.Tensor) -> int | None:
    return int(x.count_nonzero().item()) if is_binary_tensor(x) else None


def _ac_element_wise(args, kwargs, out):
    x = args[0]
    y = args[1] if (len(args) > 1 and torch.is_tensor(args[1])) else None
    nnz_x = _spike_nnz(x)
    nnz_y = _spike_nnz(y) if y is not None else None

    if (nnz_x is not None) and (nnz_y is not None):
        return nnz_x + nnz_y  # two binary tensors
    else:
        return out.numel()


def _spike_matrix(op, args, kwargs, out):
    x, w, bias = _matrix_args(op, args)
    nnz_x, nnz_w = _spike_nnz(x), _spike_nnz(w)
    if nnz_x is not None and nnz_w is not None:
        if bias is not None:
            # The observed result includes bias, which is not a synaptic event.
            with torch.no_grad():
                right = w.t() if op is aten.linear.default else w
                out = x.double() @ right.double()
        return int(out.sum(dtype=torch.float64).item())
    if kwargs.get("alpha", 1) != 1:
        return 0
    if nnz_x is not None:
        return nnz_x * (out.shape[-1] if w.ndim > 1 else 1)
    if nnz_w is not None:
        rows = x.shape[-2] if w.ndim == 3 else prod(x.shape[:-1])
        return nnz_w * rows
    return 0


def _spike_convolution(op, args, kwargs, out):
    conv = _convolution_args(op, args)
    if is_binary_tensor(conv.x):
        if is_binary_tensor(conv.weight):
            with torch.no_grad():
                hits = conv.apply_without_bias(conv.x.double(), conv.weight.double())
                return int(hits.sum().item())
        return conv.spike_uses()
    nnz_w = _spike_nnz(conv.weight)
    if nnz_w is not None:
        ref = conv.x if conv.transposed else out
        channel_axis = ref.ndim - conv.weight.ndim + 1
        return (
            nnz_w * prod(ref.shape[:channel_axis]) * prod(ref.shape[channel_axis + 1 :])
        )
    return 0


def _ac_avg_pool2d(args, kwargs, out):
    kernel_size = args[1]
    return out.numel() * (prod(kernel_size) - 1)


def _ac_adaptive_avg_pool2d(args, kwargs, out):
    return _adaptive_pool_window_elements(args[0], out, 2) - out.numel()


def _ac_reduction(args, kwargs, out):
    x = args[0]
    return max(0, x.numel() - out.numel())


def _ac_sigmoid(args, kwargs, out):
    return out.numel()


def _ac_native_batch_norm(args, kwargs, out):
    x, train = args[0], args[5]
    n, c = x.numel(), x.shape[1]
    has_running_stats = args[3] is not None
    if train:
        ac = n - c  # mean: reduction sum per channel
        ac += n  # var: E[x^2] - E[x]^2
        ac += c  # var + eps
        ac += n  # x - mean
        if has_running_stats:
            ac += 2 * c  # old + m * (new - old) ; mean and var
    else:
        ac = c + n  # var + eps, x - mean
    return ac


class ACCounter(BaseCounter):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ):
        r"""
        **API Language** - :ref:`中文 <ACCounter.__init__-cn>` | :ref:`English <ACCounter.__init__-en>`

        ----

        .. _ACCounter.__init__-cn:

        * **中文**

        硬件级累加（Accumulate，AC）操作计数器，从硬件视角统计网络中的纯加法次数。

        与 :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>` 的区别：
        ``SynOpCounter`` 只关注脉冲驱动的矩阵乘法和卷积；
        ``ACCounter`` 还会统计 BN、add/sub 等算子内部的加法，范围更广但语义更宽泛。
        例如，SEW ResNet 中残差连接处的加法操作将被计入 AC。

        ``ACCounter`` 应与 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>` 搭配使用。

        .. warning::

            ``ACCounter`` 只能统计前向传播期间的 AC 数量。部分专用于反向传播的算子还未覆盖。

            目前，``ACCounter`` 支持的 aten 操作类型有限。查看源代码以获取操作列表。如需添加新操作，
            可以使用 ``extra_rules`` 参数；也欢迎提交 pull request 来完善默认的 :attr:`rules`！

        .. warning::

            ``ACCounter`` 会如实考虑 BN 内部的 AC 操作。如果想在推理时忽略 BN 内部的 AC，请将 BN
            融合到线性层中；或者使用 ``extra_ignore_modules`` 参数将 BN 模块加入忽略列表。

        :param extra_rules: 额外的操作规则，格式为 ``{aten_op: func}``，
            其中 ``func`` 是一个函数，接受 ``(args, kwargs, out)`` 并返回 AC 次数
        :type extra_rules: dict[Any, Callable]

        :param extra_ignore_modules: 额外需要忽略的模块类型列表
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _ACCounter.__init__-en:

        * **English**

        Hardware-level Accumulate (AC) operation counter that counts pure additions in a network
        from a hardware perspective.

        Compared with :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`:
        ``SynOpCounter`` only covers spike-driven matmul and conv;
        ``ACCounter`` also covers BN, add/sub, etc., thus is broader but more semantically general.

        ``ACCounter`` should be used with :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`.

        .. warning::

            ``ACCounter`` can only count ACs during the forward pass. Some operators
            dedicated to backward pass are not yet covered.

            Currently, ``ACCounter`` supports a limited number of aten operations.
            See the source code for the operation list.
            If you want to add new operations, use the ``extra_rules`` parameter.
            Welcome to submit a pull request to improve the default :attr:`rules`!

        .. warning::

            ``ACCounter`` counts AC operations inside BN. To ignore AC inside BN during inference,
            please fuse BN into linear/conv layers; or use the ``extra_ignore_modules`` parameter to add
            BN modules to the ignore list.

        :param extra_rules: additional operation rules, format as ``{aten_op: func}``,
            where ``func`` is a function that takes ``(args, kwargs, out)`` and returns the AC count
        :type extra_rules: dict[Any, Callable]

        :param extra_ignore_modules: additional module types to ignore
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                ACCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn

            model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
            spike = (torch.rand(32, 100) < 0.1).float()  # sparse binary input

            ac_counter = ACCounter()
            with DispatchCounterMode([ac_counter]):
                model(spike)

            print(f"Total ACs: {ac_counter.get_total()}")  # only the 1st layer counts
        """
        self.records: dict[str, dict[Any, int]] = defaultdict(lambda: defaultdict(int))
        self.rules: dict[Any, Callable] = {
            **_projection_rules(_spike_matrix, _spike_convolution),
            aten.batch_norm.default: _ac_native_batch_norm,
            aten.native_batch_norm.default: _ac_native_batch_norm,
            aten.adaptive_avg_pool2d.default: _ac_adaptive_avg_pool2d,
            aten._adaptive_avg_pool2d.default: _ac_adaptive_avg_pool2d,
            aten.avg_pool2d.default: _ac_avg_pool2d,
            aten.sum.default: _ac_reduction,
            aten.sum.dim_IntList: _ac_reduction,
            aten.mean.dim: _ac_reduction,
            aten.add.Tensor: _ac_element_wise,
            aten.add_.Tensor: _ac_element_wise,
            aten.add.Scalar: _ac_element_wise,
            aten.add_.Scalar: _ac_element_wise,
            aten.sub.Tensor: _ac_element_wise,
            aten.sub_.Tensor: _ac_element_wise,
            aten.sub.Scalar: _ac_element_wise,
            aten.sub_.Scalar: _ac_element_wise,
            aten.rsub.Tensor: _ac_element_wise,
            aten.rsub.Scalar: _ac_element_wise,
            aten.sigmoid.default: _ac_sigmoid,
            aten.sigmoid_.default: _ac_sigmoid,
            # other aten ops do not involve AC operations
        }
        self.ignore_modules = []
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
