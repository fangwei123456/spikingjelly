from functools import partial
from math import prod
from typing import Any, Callable

import torch
import torch.nn as nn

from ._aten import (
    _ADAPTIVE_AVG_POOL_OPS,
    _ADD_SUB_OPS,
    _AVG_POOL_DIMS,
    _FORWARD_PROJECTIONS,
    _adaptive_pool_window_elements,
    _linear_backward_products,
    _spatial,
)
from ._projection import _Projection
from ._sparse_memory import active_element_count
from .base import _NetworkCounter, is_binary_tensor

aten = torch.ops.aten
__all__ = ["ACCounter"]


def _ac_element_wise(args, kwargs, out):
    x = args[0] if args else kwargs["self"]
    y = args[1] if len(args) > 1 else kwargs["other"]
    n = out.numel()
    if not torch.is_tensor(y) or not is_binary_tensor(x) or not is_binary_tensor(y):
        return n
    return sum(active_element_count(t) * (n // t.numel()) for t in (x, y) if t.numel())


def _spike_projection(op, args, kwargs, out):
    return _Projection(op, args, kwargs, out).synops()


def _ac_avg_pool(ndim, args, kwargs, out):
    return out.numel() * (prod(_spatial(args[1], ndim)) - 1)


def _ac_adaptive_avg_pool(args, kwargs, out):
    return _adaptive_pool_window_elements(args[0], out, len(args[1])) - out.numel()


def _ac_reduction(args, kwargs, out):
    x = args[0]
    return max(0, x.numel() - out.numel())


def _synop_linear_backward(args, kwargs, out):
    return sum(
        _spike_projection(aten.mm.default, operands, {}, result)
        for operands, result in _linear_backward_products(args, out)
    )


def _ac_linear_backward(args, kwargs, out):
    total = _synop_linear_backward(args, kwargs, out)
    _, grad, _, mask = args
    if mask[2]:
        total += _ac_reduction((grad,), {}, out[2])
    return total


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


_SYNOP_RULES = {op: partial(_spike_projection, op) for op in _FORWARD_PROJECTIONS}
_SYNOP_RULES[aten.linear_backward.default] = _synop_linear_backward
_AC_RULES = {
    aten.batch_norm.default: _ac_native_batch_norm,
    aten.native_batch_norm.default: _ac_native_batch_norm,
    aten.cudnn_batch_norm.default: _ac_native_batch_norm,
    **dict.fromkeys(_ADAPTIVE_AVG_POOL_OPS, _ac_adaptive_avg_pool),
    **{op: partial(_ac_avg_pool, dim) for op, dim in _AVG_POOL_DIMS.items()},
    aten.sum.default: _ac_reduction,
    aten.sum.dim_IntList: _ac_reduction,
    aten.mean.dim: _ac_reduction,
    aten.mean.default: _ac_reduction,
    **dict.fromkeys(_ADD_SUB_OPS, _ac_element_wise),
    aten.sigmoid.default: _ac_sigmoid,
    aten.sigmoid_.default: _ac_sigmoid,
}


class ACCounter(_NetworkCounter):
    _inplace_rule = staticmethod(_ac_element_wise)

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
        神经元的充电、发放和复位不计入 AC。神经元的前向钩子也在该作用域内，
        单独的逐元素加法不计入 AC。要统计残差相加，请在神经元返回后执行。
        钩子以及 OTTT、DPET 组合层中的突触投影仍计入。

        两个张量都只含 0 和 1 时，逐元素加减按广播后两个输入中 1 的总数计 AC。
        原地操作取写入前的值。其他逐元素加减每个输出元素计 1 次 AC。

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
        and BatchNorm. Charge, firing and reset contribute no ACs. A neuron's
        scope includes standalone additions in its forward hooks, so the
        counter excludes those too. To count a residual addition, perform it
        after the neuron returns. Synaptic projections in hooks and in OTTT
        and DPET layers still count.

        When both tensors are binary, elementwise addition and subtraction
        count the ones in both inputs after broadcasting. In-place operations
        use the original values. Other additions and subtractions cost one
        AC per output element.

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
        self.rules.update(_SYNOP_RULES)
        self.rules.update(_AC_RULES)
        self.rules[aten.linear_backward.default] = _ac_linear_backward
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
