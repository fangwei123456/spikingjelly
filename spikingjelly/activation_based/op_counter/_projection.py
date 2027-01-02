from functools import cached_property

import torch

from ._aten import _CONVOLUTION_OPS, _convolution_args, _matrix_args
from ._sparse_memory import active_element_count
from .base import is_binary_tensor

aten = torch.ops.aten


class _Projection:
    """Share operand tests and fanout only within this ATen call."""

    def __init__(self, op, args, kwargs, out):
        self.op, self.kwargs, self.out = op, kwargs, out
        self.conv = _convolution_args(op, args) if op in _CONVOLUTION_OPS else None
        self.x, self.w, self.bias = (
            self.conv[:3] if self.conv else _matrix_args(op, args)
        )

    @cached_property
    def binary_x(self):
        return is_binary_tensor(self.x)

    @cached_property
    def binary_weight(self):
        return is_binary_tensor(self.w)

    @cached_property
    def dense_uses(self):
        if self.conv:
            return self.conv.dense_uses(self.out)
        return self.out.numel() * self.x.shape[-1]

    @cached_property
    def input_uses(self):
        if self.conv:
            return self.conv.spike_uses()
        n = self.x.numel()
        return active_element_count(self.x) * (self.dense_uses // n) if n else 0

    @cached_property
    def weight_uses(self):
        if self.conv:
            return self.conv.weight_uses(self.out)
        n = self.w.numel()
        return active_element_count(self.w) * (self.dense_uses // n) if n else 0

    def macs(self):
        return 0 if self.binary_x or self.binary_weight else self.dense_uses

    def synops(self):
        if self.kwargs.get("alpha", 1) != 1:
            return 0
        if self.binary_x and self.binary_weight:
            if self.conv:
                with torch.no_grad():
                    x, w = (
                        (self.x.cpu().double(), self.w.cpu().double())
                        if self.x.device.type == "mps"
                        else (self.x.double(), self.w.double())
                    )
                    hits = self.conv.apply_without_bias(x, w)
                    return int(hits.sum().item())
            # Each contracted index pairs every active row with every active column.
            # The actual product may have rounded, overflowed or included a bias.
            left = self.x
            right = self.w.t() if self.op is aten.linear.default else self.w
            rows = left.count_nonzero(dim=-2) if left.ndim > 1 else left.long()
            cols = right.count_nonzero(dim=-1) if right.ndim > 1 else right.long()
            return int((rows * cols).sum().item())
        if self.binary_x:
            return self.input_uses
        if self.binary_weight:
            return self.weight_uses
        return 0

    def reads(self, linear):
        if self.conv and self.conv.transposed:
            return {}
        operands = self.x, self.w, self.bias
        if not self.conv:
            operands = linear.operands(self.op, operands, self.kwargs)
            if operands is None:
                return {}
        data, weight, bias = operands
        # mv puts a vector input to Linear on the right.
        if data is self.x:
            uses = self.input_uses if self.binary_x else self.dense_uses
        else:
            uses = self.weight_uses if self.binary_weight else self.dense_uses
        counts = {"weight_read_bytes": uses * weight.element_size()}
        if bias is not None:
            counts["bias_read_bytes"] = self.out.numel() * bias.element_size()
        return counts
