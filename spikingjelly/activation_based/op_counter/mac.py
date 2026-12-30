from typing import Any, Callable

import torch
import torch.nn as nn

from ._aten import _convolution_args, _matrix_args, _projection_rules
from .base import BaseCounter, is_binary_tensor

aten = torch.ops.aten
__all__ = ["MACCounter"]


def _mac_matrix(op, args, kwargs, out):
    x, w, _ = _matrix_args(op, args)
    if is_binary_tensor(x) or is_binary_tensor(w):
        return 0
    return out.numel() * x.shape[-1]


def _mac_convolution(op, args, kwargs, out):
    conv = _convolution_args(op, args)
    if is_binary_tensor(conv.x) or is_binary_tensor(conv.weight):
        return 0
    return conv.dense_uses(out)


def _mac_native_batch_norm(args, kwargs, out):
    x, train = args[0], args[5]
    c = x.shape[1]
    has_affine = args[1] is not None
    has_running_stats = args[3] is not None
    mac = 0
    if has_affine:
        mac += x.numel()  # x_hat * gamma + beta
    if train and has_running_stats:
        mac += 2 * c  # old + m * (new - old) ; mean & var
    return mac


class MACCounter(BaseCounter[int | float]):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <MACCounter.__init__-cn>` | :ref:`English <MACCounter.__init__-en>`

        ----

        .. _MACCounter.__init__-cn:

        * **中文**

        用 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        统计乘累加（MAC）次数。矩阵乘法或卷积的任一乘数只含 0 和 1 时，
        该投影的 MAC 为零。脉冲触发的累加由
        :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>` 统计。

        默认计入 BatchNorm 内的乘累加。推理时若已将 BatchNorm 融入前一层，
        无需单独处理。也可以通过 ``extra_ignore_modules`` 忽略该模块。

        默认规则面向前向传播，无法覆盖全部反向算子。

        :param extra_rules: 用 ``{aten_op: func}`` 补充或替换规则。
            ``func(args, kwargs, out)`` 返回 MAC 次数。默认 ``None``，只用内置规则。
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: 要跳过的模块类型。其子模块也会跳过。
            默认 ``None``，不额外排除模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _MACCounter.__init__-en:

        * **English**

        Use :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        to count multiply-accumulates (MACs). A matrix product or convolution
        contributes zero MACs if either operand contains only zeros and ones.
        :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`
        counts the spike-driven additions.

        BatchNorm contributes MACs unless you fuse it into the preceding layer
        for inference or exclude it with ``extra_ignore_modules``.

        The built-in rules cover the forward pass. Backward coverage is incomplete.

        :param extra_rules: Add or replace rules with ``{aten_op: func}``.
            ``func(args, kwargs, out)`` returns the MAC count.
            The default ``None`` uses only the built-in rules.
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: Skip modules of these types and their children.
            The default ``None`` excludes no additional modules.
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                MACCounter,
                ACCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn

            model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
            x = (torch.randn(32, 100) < 0.1).float()  # sparse binary input

            mac_counter = MACCounter()
            with DispatchCounterMode([mac_counter]):
                output = model(x)

            print(f"Total MACs: {mac_counter.get_total()}")  # only the 2nd layer counts
        """
        super().__init__()
        self.rules = {
            **_projection_rules(_mac_matrix, _mac_convolution),
            aten.batch_norm.default: _mac_native_batch_norm,
            aten.native_batch_norm.default: _mac_native_batch_norm,
        }
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
