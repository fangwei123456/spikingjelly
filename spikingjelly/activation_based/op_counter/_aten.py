"""Decode dispatched operations without assigning a hardware cost."""

from functools import partial
from math import gcd, prod
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

aten = torch.ops.aten


def _binary_ops(*packets):
    return {overload for op in packets for overload in (op.Tensor, op.Scalar)}


_ADD_SUB_OPS = _binary_ops(aten.add, aten.add_, aten.sub, aten.sub_, aten.rsub)
_INPLACE_ADD_SUB = (aten.add_.Tensor, aten.sub_.Tensor)
_MUL_DIV_OPS = _binary_ops(aten.mul, aten.mul_, aten.div, aten.div_)
_COMPARISON_OPS = _binary_ops(aten.eq, aten.ne, aten.lt, aten.le, aten.gt, aten.ge)
_SOFTMAX_OPS = (aten.softmax.int, aten._softmax.default, aten._safe_softmax.default)
_AVG_POOL_DIMS = {
    aten.avg_pool1d.default: 1,
    aten.avg_pool2d.default: 2,
    aten.avg_pool3d.default: 3,
}
_ADAPTIVE_AVG_POOL_OPS = {
    aten.adaptive_avg_pool1d.default,
    aten.adaptive_avg_pool2d.default,
    aten._adaptive_avg_pool2d.default,
    aten.adaptive_avg_pool3d.default,
    aten._adaptive_avg_pool3d.default,
}
_BIAS_ADD_OPS = {aten.add.Tensor, aten.add_.Tensor}
_ADDMM = {aten.addmm.default, aten.baddbmm.default, aten.addmv.default}
_PRODUCTS = {
    aten.mm.default,
    aten.bmm.default,
    aten.mv.default,
    aten.dot.default,
}
_MATRIX_OPS = _ADDMM | _PRODUCTS | {aten.linear.default}
_TRANSPOSED = {
    aten.conv_transpose1d.default,
    aten.conv_transpose2d.input,
    aten.conv_transpose3d.input,
}
_CONVOLUTION_OPS = _TRANSPOSED | {
    aten.convolution.default,
    aten.conv1d.default,
    aten.conv1d.padding,
    aten.conv2d.default,
    aten.conv2d.padding,
    aten.conv3d.default,
    aten.conv3d.padding,
}
_FORWARD_PROJECTIONS = _MATRIX_OPS | _CONVOLUTION_OPS
_PROJECTION_OPS = _FORWARD_PROJECTIONS | {
    aten.linear_backward.default,
    aten.convolution_backward.default,
}


# Position of the optional bias in each kernel's backward operands.
_SDPA_KERNELS = {
    "_scaled_dot_product_flash_attention_for_cpu": None,
    "_scaled_dot_product_flash_attention": None,
    "_scaled_dot_product_efficient_attention": 4,
    "_scaled_dot_product_cudnn_attention": 8,
}
_SDPA_OPS = [aten.scaled_dot_product_attention.default] + [
    getattr(aten, name).default for name in _SDPA_KERNELS if hasattr(aten, name)
]
_SDPA_BACKWARD_BIAS = {
    getattr(aten, name + "_backward").default: index
    for name, index in _SDPA_KERNELS.items()
    if hasattr(aten, name + "_backward")
}


_IF_FORWARD = "sj_if.forward.default"
_LIF_FORWARD = "sj_lif.forward.default"
_REGISTERED_NEURON_STATES = {
    _IF_FORWARD: (1,),
    _LIF_FORWARD: (1,),
    "sj_plif.forward.default": (1,),
    "sj_qif.forward.default": (1,),
    "sj_eif.forward.default": (1,),
    "sj_izhikevich.forward.default": (1, 2),
    "sj_ilif.forward.default": (1,),
    "sj_activation_aware_if.forward.default": (1,),
    "sj_stbif.forward.default": (1, 2),
}


_RESHAPE_OPS = {
    aten.contiguous.default,
    aten.flatten.using_ints,
    aten.reshape.default,
    aten.reshape_as.default,
    aten.unflatten.int,
}
_TO_OPS = {aten.to.dtype, aten.to.device, aten.to.other, aten.to.dtype_layout}
_DROPOUT_OPS = {
    aten.dropout.default,
    aten.dropout_.default,
    aten.feature_dropout.default,
    aten.feature_dropout_.default,
    aten.alpha_dropout.default,
    aten.alpha_dropout_.default,
    aten.feature_alpha_dropout.default,
    aten.feature_alpha_dropout_.default,
}


def _is_identity(func, args, out):
    if func in _TO_OPS:
        return out is args[0]
    return func in _DROPOUT_OPS and (not args[2] or args[1] == 0)


def _adaptive_pool_window_elements(x: torch.Tensor, y: torch.Tensor, ndim: int):
    # Each non-integral boundary adds one shared element. Of the m - 1
    # interior boundaries i * n / m, gcd(n, m) - 1 are integral.
    return prod(x.shape[:-ndim]) * prod(
        n + m - gcd(n, m) for n, m in zip(x.shape[-ndim:], y.shape[-ndim:])
    )


_ALLOCATION_OPS = {
    aten.empty.memory_format,
    aten.empty_like.default,
    aten.empty_strided.default,
    aten.full.default,
    aten.full_like.default,
    aten.lift_fresh.default,
    aten.new_empty.default,
    aten.new_empty_strided.default,
    aten.new_ones.default,
    aten.new_zeros.default,
    aten.ones.default,
    aten.ones_like.default,
    aten.zeros.default,
    aten.zeros_like.default,
}

_SIGNAL_OPS = (
    _ALLOCATION_OPS
    | _RESHAPE_OPS
    | {
        aten._unsafe_view.default,
        aten.alias.default,
        aten.as_strided.default,
        aten.as_strided_.default,
        aten.cat.default,
        aten.chunk.default,
        aten.clone.default,
        aten.constant_pad_nd.default,
        aten.detach.default,
        aten.expand.default,
        aten.expand_as.default,
        aten.movedim.int,
        aten.movedim.intlist,
        aten.narrow.default,
        aten.permute.default,
        aten.ravel.default,
        aten.reflection_pad1d.default,
        aten.reflection_pad2d.default,
        aten.reflection_pad3d.default,
        aten.replication_pad1d.default,
        aten.replication_pad2d.default,
        aten.replication_pad3d.default,
        aten.select.int,
        aten.slice.Tensor,
        aten.split.Tensor,
        aten.split_with_sizes.default,
        aten.squeeze.default,
        aten.squeeze.dim,
        aten.squeeze.dims,
        aten.squeeze_.default,
        aten.squeeze_.dim,
        aten.squeeze_.dims,
        aten.stack.default,
        aten.swapaxes.default,
        aten.swapdims.default,
        aten.t.default,
        aten.t_.default,
        aten.transpose.int,
        aten.transpose_.default,
        aten.unbind.int,
        aten.unfold.default,
        aten.unsqueeze.default,
        aten.unsqueeze_.default,
        aten.view.default,
        aten.view.dtype,
        aten.view_as.default,
    }
)


def _projection_rules(matrix, convolution):
    return {
        **{op: partial(matrix, op) for op in _MATRIX_OPS | {aten.matmul.default}},
        **{op: partial(convolution, op) for op in _CONVOLUTION_OPS},
    }


def _linear_backward_products(args, out):
    x, grad, w, (dx, dw, _) = args
    if not (dx or dw):
        return
    rows, features = prod(x.shape[:-1]), prod(w.shape[:-1])
    grad = grad.reshape(rows, features)
    if dx:
        yield (grad, w.reshape(features, x.shape[-1])), out[0]
    if dw:
        yield (grad.t(), x.reshape(rows, x.shape[-1])), out[1]


class _LinearContext(TorchFunctionMode):
    """Preserve explicit linear operand roles across matrix decomposition."""

    input = None
    weight = None
    bias = None
    product = None
    grad_nodes = None

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in (F.linear, aten.linear, aten.linear.default):
            return func(*args, **kwargs)
        previous = self.input, self.weight, self.bias, self.product
        self.input = args[0] if args else kwargs.get("input")
        self.weight = args[1] if len(args) > 1 else kwargs.get("weight")
        self.product = None
        self.bias = args[2] if len(args) > 2 else kwargs.get("bias")
        try:
            return func(*args, **kwargs)
        finally:
            self.bind_product()
            self.input, self.weight, self.bias, self.product = previous

    def bind_product(self):
        if self.product is None or self.grad_nodes is None:
            return
        # Autograd attaches grad_fn after dispatch. Keep only the node's metadata.
        node = self.product.grad_fn
        self.product = None
        if node is not None:
            metadata = node.metadata
            self.grad_nodes[id(metadata)] = metadata

    def operands(self, op, operands, kwargs):
        if op is not aten.linear.default and self.weight is None:
            return None
        x, weight, bias = operands
        # mv always puts the matrix first, even for a vector input to Linear.
        if op in (aten.mv.default, aten.addmv.default) and self.weight.ndim == 2:
            x, weight = weight, x
        return x, weight, None if kwargs.get("beta", 1) == 0 else bias

    def track_bias_copy(self, func, args, out):
        # vmap can lower addmm to (bias * 1) + (x @ weight.T).
        if func is aten.mul.Scalar and args[0] is self.bias and args[1] == 1:
            self.bias = out
            return True
        return False

    def observe(self, func, args, out):
        if self.bias is None:
            return None
        # A decomposed linear may pass the product through a view before adding bias.
        product = self.product
        self.product = out if func in _PRODUCTS else None
        if product is None or func not in _BIAS_ADD_OPS:
            return None
        left, right = args[:2]
        if right is self.bias:
            left, right = right, left
        if (
            left is self.bias
            and torch.is_tensor(right)
            and torch._C._is_alias_of(product, right)
        ):
            return self.bias
        return None


def _has_scaled_operands(kwargs):
    return kwargs.get("alpha", 1) != 1 or kwargs.get("beta", 1) not in (0, 1)


def _matrix_args(op, args):
    if op in _ADDMM:
        bias, x, w = args[:3]
    else:
        x, w = args[:2]
        bias = args[2] if op is aten.linear.default and len(args) > 2 else None
    if op in (
        aten.mm.default,
        aten.addmm.default,
        aten.bmm.default,
        aten.baddbmm.default,
    ):
        if x.shape[-1] != w.shape[-2] or x.shape[:-2] != w.shape[:-2]:
            raise AssertionError(
                f"{op}: matrix dimensions mismatch [{x.shape} and {w.shape}]"
            )
    return x, w, bias


def _transposed_conv_axis_hits(x, out, weight, stride, padding, dilation):
    dims = weight.ndim - 2
    stride = _spatial(stride, dims)
    padding = _spatial(padding, dims)
    dilation = _spatial(dilation, dims)
    return [
        [
            max(
                0,
                min(n_in, (n_out + p - ki * d - 1) // s + 1)
                - max(0, -((ki * d - p) // s)),
            )
            for ki in range(k)
        ]
        for n_in, n_out, k, s, p, d in zip(
            x.shape[-dims:],
            out.shape[-dims:],
            weight.shape[2:],
            stride,
            padding,
            dilation,
            strict=True,
        )
    ]


def _transposed_conv_uses(x, out, weight, stride, padding, dilation):
    dims = weight.ndim - 2
    axis_hits = _transposed_conv_axis_hits(x, out, weight, stride, padding, dilation)
    return prod(x.shape[:-dims]) * weight.shape[1] * prod(sum(h) for h in axis_hits)


class _ConvArgs(NamedTuple):
    x: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor | None
    stride: tuple[int, ...]
    padding: tuple[int, ...] | str
    dilation: tuple[int, ...]
    transposed: bool
    output_padding: tuple[int, ...]
    groups: int

    def dense_uses(self, out):
        if self.transposed:
            return _transposed_conv_uses(
                self.x, out, self.weight, self.stride, self.padding, self.dilation
            )
        return out.numel() * prod(self.weight.shape[1:])

    def weight_uses(self, out):
        if self.transposed and any(self.padding):
            axis_hits = _transposed_conv_axis_hits(
                self.x, out, self.weight, self.stride, self.padding, self.dilation
            )
            active = self.weight.ne(0).sum(dim=(0, 1))
            for dim, hits in enumerate(axis_hits):
                shape = [1] * len(axis_hits)
                shape[dim] = len(hits)
                active = active * torch.tensor(
                    hits, dtype=torch.int64, device=active.device
                ).reshape(shape)
            batch = self.x.shape[0] if self.x.ndim == self.weight.ndim else 1
            return int(active.sum().item()) * batch
        ref = self.x if self.transposed else out
        channel = ref.ndim - self.weight.ndim + 1
        sites = prod(ref.shape[:channel]) * prod(ref.shape[channel + 1 :])
        return int(self.weight.count_nonzero().item()) * sites

    def spike_uses(self):
        # A single occupancy map per group counts hits at borders and padded sites.
        weight = self.weight
        if self.transposed:
            kernel = torch.ones_like(weight, dtype=torch.float32)
            fanout = 1
        else:
            kernel = torch.ones(
                (self.groups, *weight.shape[1:]),
                dtype=torch.float32,
                device=self.x.device,
            )
            fanout = weight.shape[0] // self.groups
        hits = self.apply_without_bias(self.x.float(), kernel)
        return int(hits.sum(dtype=torch.float64).item()) * fanout

    def apply_without_bias(self, x, weight):
        if self.transposed:
            conv = (F.conv_transpose1d, F.conv_transpose2d, F.conv_transpose3d)[
                weight.ndim - 3
            ]
            return conv(
                x,
                weight,
                None,
                self.stride,
                self.padding,
                self.output_padding,
                self.groups,
                self.dilation,
            )
        conv = (F.conv1d, F.conv2d, F.conv3d)[weight.ndim - 3]
        return conv(
            x, weight, None, self.stride, self.padding, self.dilation, self.groups
        )


def _spatial(values, dims):
    # ATen accepts one value for all spatial dimensions, even for conv2d/3d.
    return tuple(values) * (dims if len(values) == 1 else 1)


def _convolution_args(op, args):
    x, w = args[:2]
    dims = w.ndim - 2
    if op is aten.convolution.default:
        bias, stride, padding, dilation, transposed, output_padding, groups = args[2:]
    else:
        # Inference dispatch preserves convNd and elides trailing defaults.
        bias = args[2] if len(args) > 2 else None
        stride = args[3] if len(args) > 3 else (1,)
        padding = args[4] if len(args) > 4 else (0,)
        groups = args[6] if len(args) > 6 else 1
        transposed = op in _TRANSPOSED
        dilation_idx = 7 if transposed else 5
        dilation = args[dilation_idx] if len(args) > dilation_idx else (1,)
        output_padding = args[5] if transposed and len(args) > 5 else (0,)
    return _ConvArgs(
        x,
        w,
        bias,
        _spatial(stride, dims),
        padding if isinstance(padding, str) else _spatial(padding, dims),
        _spatial(dilation, dims),
        transposed,
        _spatial(output_padding, dims),
        groups,
    )
