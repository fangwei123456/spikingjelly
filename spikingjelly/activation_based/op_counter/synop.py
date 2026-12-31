from typing import Any, Callable

import torch.nn as nn

from .ac import _SYNOP_RULES
from .base import _NetworkCounter

__all__ = ["SynOpCounter"]


class SynOpCounter(_NetworkCounter):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SynOpCounter.__init__-cn>` | :ref:`English <SynOpCounter.__init__-en>`

        ----

        .. _SynOpCounter.__init__-cn:

        * **中文**

        用 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        统计矩阵和向量乘积、线性层及卷积中的突触累加次数（SynOps）。
        神经元状态更新不产生 SynOps，OTTT 和 DPET 组合层的投影仍计入。
        输入或权重只含 0 和 1 时，值为 1 的位置触发累加。
        若两者都只含 0 和 1，则只统计同时为 1 的位置。
        :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`
        还会统计残差相加和 BatchNorm 等操作。

        默认规则面向前向传播，无法覆盖全部反向算子。

        :param extra_rules: 用 ``{aten_op: func}`` 补充或替换规则。
            ``func(args, kwargs, out)`` 返回突触操作次数。默认 ``None``，只用内置规则。
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: 要跳过的模块类型。其子模块也会跳过。
            默认 ``None``，不额外排除模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _SynOpCounter.__init__-en:

        * **English**

        Use :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        to count synaptic additions (SynOps) in matrix and vector products,
        linear layers and convolutions. If the input or weight tensor contains
        only zeros and ones, its ones trigger additions. If both tensors are
        binary, only pairs of ones count. Neuron state updates contribute no
        SynOps. The synaptic projections in OTTT and DPET layers still count.
        :class:`ACCounter <spikingjelly.activation_based.op_counter.ac.ACCounter>`
        also counts additions in residual connections and BatchNorm.

        The built-in rules cover the forward pass. Backward coverage is incomplete.

        :param extra_rules: Add or replace rules with ``{aten_op: func}``.
            ``func(args, kwargs, out)`` returns the SynOp count.
            The default ``None`` uses only the built-in rules.
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: Skip modules of these types and their children.
            The default ``None`` excludes no additional modules.
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                SynOpCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn

            model = nn.Linear(10, 5, bias=False)
            spike = (torch.rand(4, 10) < 0.2).float()

            counter = SynOpCounter()
            with DispatchCounterMode([counter]):
                model(spike)

            print(f"SynOp count: {counter.get_total()}")
        """
        super().__init__()
        self.rules.update(_SYNOP_RULES)
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
