from functools import cached_property
from math import prod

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
        return active_element_count(self.x) * (
            self.out.shape[-1] if self.w.ndim > 1 else 1
        )

    @cached_property
    def weight_uses(self):
        if self.conv:
            ref = self.x if self.conv.transposed else self.out
            channel = ref.ndim - self.w.ndim + 1
            sites = prod(ref.shape[:channel]) * prod(ref.shape[channel + 1 :])
        else:
            sites = self.x.shape[-2] if self.w.ndim == 3 else prod(self.x.shape[:-1])
        return active_element_count(self.w) * sites

    def macs(self):
        return 0 if self.binary_x or self.binary_weight else self.dense_uses

    def synops(self):
        if self.binary_x and self.binary_weight:
            # Only pairs of ones contribute. The output may already include a bias.
            hits = self.out
            with torch.no_grad():
                if self.conv:
                    hits = self.conv.apply_without_bias(
                        self.x.double(), self.w.double()
                    )
                elif self.bias is not None:
                    right = self.w.t() if self.op is aten.linear.default else self.w
                    hits = self.x.double() @ right.double()
                return int(hits.sum(dtype=torch.float64).item())
        if self.kwargs.get("alpha", 1) != 1:
            return 0
        if self.binary_x:
            return self.input_uses
        if self.binary_weight:
            return self.weight_uses
        return 0

    def reads(self, linear):
        operands = self.x, self.w, self.bias
        if self.conv:
            if self.conv.transposed:
                return {}
        else:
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
