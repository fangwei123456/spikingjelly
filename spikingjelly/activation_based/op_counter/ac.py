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
from ._sparse_memory import active_element_count
from .base import BaseCounter, is_binary_tensor

aten = torch.ops.aten
__all__ = ["ACCounter"]


def _ac_element_wise(args, kwargs, out):
    x = args[0]
    y = args[1] if len(args) > 1 else None
    if torch.is_tensor(y) and is_binary_tensor(x) and is_binary_tensor(y):
        return active_element_count(x) + active_element_count(y)
    return out.numel()


def _spike_matrix(op, args, kwargs, out):
    x, w, bias = _matrix_args(op, args)
    binary_x, binary_w = is_binary_tensor(x), is_binary_tensor(w)
    if binary_x and binary_w:
        if bias is not None:
            # The observed result includes bias, which is not a synaptic event.
            with torch.no_grad():
                right = w.t() if op is aten.linear.default else w
                out = x.double() @ right.double()
        return int(out.sum(dtype=torch.float64).item())
    if kwargs.get("alpha", 1) != 1:
        return 0
    if binary_x:
        return active_element_count(x) * (out.shape[-1] if w.ndim > 1 else 1)
    if binary_w:
        rows = x.shape[-2] if w.ndim == 3 else prod(x.shape[:-1])
        return active_element_count(w) * rows
    return 0


def _spike_convolution(op, args, kwargs, out):
    conv = _convolution_args(op, args)
    if is_binary_tensor(conv.x):
        if is_binary_tensor(conv.weight):
            with torch.no_grad():
                hits = conv.apply_without_bias(conv.x.double(), conv.weight.double())
                return int(hits.sum().item())
        return conv.spike_uses()
    if is_binary_tensor(conv.weight):
        nnz_w = active_element_count(conv.weight)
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


class ACCounter(BaseCounter[int | float]):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <ACCounter.__init__-cn>` | :ref:`English <ACCounter.__init__-en>`

        ----

        .. _ACCounter.__init__-cn:

        * **中文**

        用 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        统计累加（AC）次数。AC 包括
        :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`
        统计的突触操作，也包括残差相加、池化和 BatchNorm 等算子中的加减法。

        若推理时无需单独统计 BatchNorm，可将它融入前一层，
        或通过 ``extra_ignore_modules`` 忽略该模块。

        默认规则面向前向传播，无法覆盖全部反向算子。

        :param extra_rules: 用 ``{aten_op: func}`` 补充或替换规则。
            ``func(args, kwargs, out)`` 返回 AC 次数。默认 ``None``，只用内置规则。
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: 要跳过的模块类型。其子模块也会跳过。
            默认 ``None``，不额外排除模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _ACCounter.__init__-en:

        * **English**

        Use :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        to count accumulations (ACs). The total includes the synaptic operations
        reported by :class:`SynOpCounter <spikingjelly.activation_based.op_counter.synop.SynOpCounter>`
        as well as additions and subtractions in residual connections, pooling
        and BatchNorm.

        To exclude BatchNorm at inference, fuse it into the preceding layer
        or pass its type in ``extra_ignore_modules``.

        The built-in rules cover the forward pass. Backward coverage is incomplete.

        :param extra_rules: Add or replace rules with ``{aten_op: func}``.
            ``func(args, kwargs, out)`` returns the AC count.
            The default ``None`` uses only the built-in rules.
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: Skip modules of these types and their children.
            The default ``None`` excludes no additional modules.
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
        super().__init__()
        self.rules = {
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
        }
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
