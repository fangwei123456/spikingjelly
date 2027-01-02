from ctypes import c_float
from functools import partial
from math import ceil, prod
from typing import Any, Callable

import torch
import torch.nn as nn

from ._aten import (
    _ADAPTIVE_AVG_POOL_OPS,
    _ADD_SUB_OPS,
    _AVG_POOL_DIMS,
    _COMPARISON_OPS,
    _IF_FORWARD,
    _LIF_FORWARD,
    _MUL_DIV_OPS,
    _RESHAPE_OPS,
    _SDPA_BACKWARD_BIAS,
    _SDPA_OPS,
    _SOFTMAX_OPS,
    _TO_OPS,
    _adaptive_pool_window_elements,
    _convolution_args,
    _linear_backward_products,
    _matrix_args,
    _projection_rules,
    _spatial,
    _transposed_conv_uses,
)
from .base import BaseCounter

aten = torch.ops.aten
__all__ = ["FlopCounter"]


def _flop_null(args, kwargs, out):
    return 0


def _flop_matrix(op, args, kwargs, out):
    x, _, bias = _matrix_args(op, args)
    flops = 2 * out.numel() * x.shape[-1]
    if kwargs.get("alpha", 1) != 1:
        flops += out.numel()
    beta = kwargs.get("beta", 1)
    if bias is not None and beta != 0:
        flops += out.numel()
        if beta != 1:
            flops += bias.numel()
    return flops


def _flop_convolution(op, args, kwargs, out):
    conv = _convolution_args(op, args)
    return 2 * conv.dense_uses(out) + (out.numel() if conv.bias is not None else 0)


def _flop_convolution_backward(args, kwargs, out):
    grad_out, x, w, bias, stride, padding, dilation = args[:7]
    transposed, _, _, output_mask = args[7:]
    # Each requested input/weight gradient traverses the forward connections once.
    if transposed:
        products = _transposed_conv_uses(x, grad_out, w, stride, padding, dilation)
    else:
        products = grad_out.numel() * prod(w.shape[1:])
    flops = 2 * products * (int(output_mask[0]) + int(output_mask[1]))
    if output_mask[2] and bias is not None:
        flops += max(0, grad_out.numel() - grad_out.shape[1])
    return flops


def _flop_max_pool(ndim, args, kwargs, out):
    kernel_size = _spatial(args[1], ndim)
    y = out[0] if isinstance(out, tuple) else out
    return y.numel() * (prod(kernel_size) - 1)  # K-1 * max


def _flop_avg_pool(ndim, args, kwargs, out):
    return out.numel() * prod(_spatial(args[1], ndim))  # K-1 adds, one division


def _flop_avg_pool_backward(ndim, args, kwargs, out):
    grad_output, kernel_size = args[0], args[2]
    # One scale per output gradient and one add per window element.
    return grad_output.numel() * (1 + prod(_spatial(kernel_size, ndim)))


def _flop_adaptive_avg_pool(args, kwargs, out):
    return _adaptive_pool_window_elements(args[0], out, len(args[1]))


def _flop_adaptive_avg_pool_backward(args, kwargs, out, *, ndim):
    grad_output, x = args[:2]
    return grad_output.numel() + _adaptive_pool_window_elements(x, grad_output, ndim)


def _flop_adaptive_max_pool(args, kwargs, out):
    y = out[0]
    return _adaptive_pool_window_elements(args[0], y, len(args[1])) - y.numel()


def _flop_adaptive_max_pool_backward(args, kwargs, out):
    return args[0].numel()  # one indexed add per output gradient


def _flop_sum(args, kwargs, out):
    x = args[0]
    y = out
    return max(0, x.numel() - y.numel())


def _flop_linear_backward(args, kwargs, out):
    total = sum(
        _flop_matrix(aten.mm.default, operands, {}, result)
        for operands, result in _linear_backward_products(args, out)
    )
    _, grad, _, mask = args
    if mask[2]:
        total += _flop_sum((grad,), {}, out[2])
    return total


def _flop_max_dim(args, kwargs, out):
    return args[0].numel() - out[0].numel()  # comparisons, as for sum


def _flop_mean(args, kwargs, out):
    x = args[0]
    return x.numel()


def _flop_var(args, kwargs, out):
    # mean (counted as in _flop_mean), then x - mean, square, sum and divide
    return 4 * args[0].numel()


def _flop_add(args, kwargs, out):
    alpha = kwargs.get("alpha", 1.0)
    if alpha == 1.0:
        return out.numel()
    else:
        nb = args[1].numel() if torch.is_tensor(args[1]) else 1
        return nb + out.numel()


def _flop_addcmul(args, kwargs, out):
    return out.numel() * (2 if kwargs.get("value", 1) == 1 else 3)


def _flop_element_wise(args, kwargs, out):
    return out.numel()


def _flop_sigmoid(args, kwargs, out):
    return 4 * out.numel()


def _flop_sigmoid_backward(args, kwargs, out):
    return 3 * out.numel()  # grad * y * (1 - y)


def _flop_silu(args, kwargs, out):
    return 5 * out.numel()  # x * sigmoid(x)


def _flop_silu_backward(args, kwargs, out):
    return 9 * out.numel()  # s = sigmoid(x); grad * s * (1 + x * (1 - s))


def _flop_gelu(args, kwargs, out):
    # Exact erf formula (5) or tanh approximation (8, matching ELECTRA).
    factor = 8 if kwargs.get("approximate", "none") == "tanh" else 5
    return factor * out.numel()


def _flop_gelu_backward(args, kwargs, out):
    # Exact: grad * (0.5 * (1 + erf(x / sqrt(2))) + x * exp(-0.5 * x^2) / sqrt(2*pi)).
    factor = 18 if kwargs.get("approximate", "none") == "tanh" else 11
    return factor * out.numel()


def _flop_embedding_backward(args, kwargs, out):
    grad_output, indices, _, padding_idx, scale_grad_by_freq = args
    active = (
        int(indices.ne(padding_idx).sum().item()) * grad_output.shape[-1]
        if padding_idx >= 0
        else grad_output.numel()
    )
    return active * (2 if scale_grad_by_freq else 1)


def _norm_backward_flops(n, param_size, weight, mask):
    dx, dw, db = mask
    reductions = max(0, n - param_size)
    flops = 2 * n if dx or dw else 0  # z = (x - mean) * rstd
    if dx:
        # g = grad * weight, dx = (g - mean(g) - z * mean(g * z)) * rstd
        flops += (7 + (weight is not None)) * n
    if dw:
        flops += n + reductions
    if db:
        flops += reductions
    return flops


def _flop_group_norm(args, kwargs, out, *, native=True):
    x = args[0]
    n = x.numel()
    if native:
        rows = int(args[3]) * int(args[6]) if n else 0
        affine = sum(t is not None for t in args[1:3])
    else:
        rows = x.shape[0] * int(args[1]) if n else 0
        affine = sum(t is not None for t in args[2:4])
    return (5 + affine) * n + 2 * rows


def _flop_group_norm_backward(args, kwargs, out):
    _grad, x, _mean, _rstd, weight, _n_batch, channels, _hxw, _group, mask = args
    return _norm_backward_flops(x.numel(), int(channels), weight, mask)


def _flop_sdpa(args, kwargs, out):
    q, k, v = args[:3]
    y = out[0] if isinstance(out, tuple) else out
    return 2 * prod(y.shape[:-1]) * k.shape[-2] * (q.shape[-1] + v.shape[-1])


def _flop_sdpa_backward(args, kwargs, out):
    grad_out, q, k, v = args[:4]
    scores = prod(grad_out.shape[:-1]) * k.shape[-2]
    return 2 * scores * (3 * q.shape[-1] + 2 * v.shape[-1])


def _flop_softmax(args, kwargs, out, *, backward=False):
    n = out.numel()
    dim = args[2] if backward else args[1]
    rows = n // out.shape[dim] if n and out.ndim else n
    # Forward: max, subtract, exp, sum, divide. Backward: y * (dy - sum(dy * y)).
    return 4 * n - rows if backward else 5 * n - 2 * rows


def _flop_layer_norm(args, kwargs, out):
    x, shape = args[:2]
    n = x.numel()
    rows = n // prod(shape) if n else 0
    affine = sum(t is not None for t in args[2:4])
    # Center once, then reuse the centered values for variance and normalization.
    return (5 + affine) * n + 2 * rows


def _flop_layer_norm_backward(args, kwargs, out):
    _grad, x, shape, _mean, _rstd, weight, _bias, mask = args
    return _norm_backward_flops(x.numel(), prod(shape), weight, mask)


def _flop_native_batch_norm(args, kwargs, out):
    x, train = args[0], args[5]
    n, c = x.numel(), x.shape[1]
    has_affine = args[1] is not None
    has_running_stats = args[3] is not None
    flops = 0
    if train:
        flops += n  # batch mean
        flops += 2 * n + 2 * c  # batch var ; E[x^2] - E[x]^2
        flops += 2 * c  # sqrt(var + eps)
        flops += 2 * n  # x - mean / std
        if has_affine:
            flops += 2 * n  # * gamma, + beta
        if has_running_stats:
            flops += 6 * c  # old + m * (new - old); mean and var
    else:
        flops += 2 * c  # sqrt(var + eps)
        flops += 2 * n  # x - mean / std
        if has_affine:
            flops += 2 * n  # * gamma, + beta
    return flops


def _flop_native_batch_norm_backward(args, kwargs, out):
    return _flop_batch_norm_backward(args[0], args[-3], args[-1])


def _flop_batch_norm_backward(grad_output, train, output_mask):
    n, c = grad_output.numel(), grad_output.shape[1]

    flops = 0
    if train:
        if output_mask[0]:  # grad_input
            flops += 2 * n  # x_hat = (x - mean) * invstd
            flops += n - c  # term1: sum(grad_output) per channel (grad_beta)
            flops += (
                2 * n - c
            )  # term2: sum(grad_output * x_hat) per channel (grad_gamma)
            flops += (
                5 * n + 2 * c
            )  # invstd*gamma/n * (grad_output*n - term1 - term2*x_hat)
        if output_mask[1] and not output_mask[0]:  # grad_gamma
            flops += 2 * n  # x_hat
            flops += 2 * n - c
        if output_mask[2] and not output_mask[0]:  # grad_beta
            flops = flops + n - c
    else:
        if output_mask[0]:  # grad_input
            flops += 2 * n  # grad_output * saved_invstd * gamma
        if output_mask[1]:  # grad_gamma
            flops += 2 * n  # x_hat = (x - mean) / std
            flops += 2 * n - c
        if output_mask[2]:  # grad_beta
            flops += n - c
    return flops


def _flop_cudnn_batch_norm_backward(args, kwargs, out):
    # cuDNN computes all three gradients for training batch norm.
    return _flop_batch_norm_backward(args[1], True, (True, True, True))


def _flop_native_dropout(args, kwargs, out):
    x, p, train = args
    if train is False or (x.is_cuda and p == 1):
        return 0
    return 2 * out[0].numel()


def _flop_native_dropout_backward(args, kwargs, out):
    return 2 * out.numel()  # grad * mask * scale


def _flop_dropout(args, kwargs, out):
    _, p, train = args
    if not train or p == 0:
        return 0
    return out.numel() if p == 1 else 2 * out.numel()


def _flop_upsample_nearest_backward(args, kwargs, out):
    grad_output = args[0]
    if not grad_output.is_cuda:
        return grad_output.numel()
    if grad_output.shape == out.shape:
        return 0  # CUDA copies the gradient for equal sizes.

    # CUDA gathers from adjacent ranges. Their total span is the final
    # boundary on each axis, including when explicit scales disagree with sizes.
    scales = tuple(args[3:]) + (None,) * (5 - len(args))
    additions = out.shape[0] * out.shape[1]
    for n, m, scale in zip(out.shape[-2:], grad_output.shape[-2:], scales):
        scale = c_float(scale if scale is not None and scale > 0 else m / n).value
        additions *= ceil(min(m, c_float(c_float(n).value * scale).value))
    return additions


class FlopCounter(BaseCounter[int | float]):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <FlopCounter.__init__-cn>` | :ref:`English <FlopCounter.__init__-en>`

        ----

        .. _FlopCounter.__init__-cn:

        * **中文**

        用 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        统计已支持的前向和反向算子的浮点运算次数（FLOPs）。一次乘法和一次加法
        各计 1 FLOP。逐元素运算也计入总数。注册的 IF 和 LIF 前向算子按参考方程
        统计每个元素每步的运算次数，包括阈值比较。硬复位分别为 7 和 10，软复位为 5 和 8。
        单个缩放点积注意力前向算子只计两次矩阵乘法。若 PyTorch 将其拆开执行，
        单独派发的缩放和 Softmax 也计入总数。

        :param extra_rules: 用 ``{aten_op: func}`` 补充或替换规则。
            ``func(args, kwargs, out)`` 返回浮点运算次数。默认 ``None``，只用内置规则。
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: 要跳过的模块类型。其子模块也会跳过。
            默认 ``None``，不额外排除模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _FlopCounter.__init__-en:

        * **English**

        Use :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        to count floating-point operations in supported forward and backward
        operators. Each multiplication or addition costs one FLOP. The total
        includes elementwise operations. Registered IF and LIF forward operators
        use the reference equations, including the threshold comparison. Per
        element and step, hard reset costs 7 and 10 FLOPs, soft reset 5 and 8.
        A single scaled dot-product attention forward operator counts the two
        matrix products. Separately dispatched scaling and softmax operations
        also count when PyTorch decomposes attention.

        :param extra_rules: Add or replace rules with ``{aten_op: func}``.
            ``func(args, kwargs, out)`` returns the FLOP count.
            The default ``None`` uses only the built-in rules.
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: Skip modules of these types and their children.
            The default ``None`` excludes no additional modules.
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                FlopCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn

            model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
            x = torch.randn(32, 100)

            flop_counter = FlopCounter()

            with DispatchCounterMode([flop_counter]):
                output = model(x)

            # Get FLOP counts
            total_flops = flop_counter.get_total()
            print(f"Total FLOPs: {total_flops}")
        """
        super().__init__()
        self.rules = {
            **_projection_rules(_flop_matrix, _flop_convolution),
            # Charge (1 or 4), threshold (2) and reset (4 or 2).
            _IF_FORWARD: lambda args, kwargs, out: (
                args[0].numel() * (5 if args[3] is None else 7)
            ),
            _LIF_FORWARD: lambda args, kwargs, out: (
                args[0].numel() * (8 if args[5] is None else 10)
            ),
            **dict.fromkeys(_SDPA_OPS, _flop_sdpa),
            **dict.fromkeys(_SDPA_BACKWARD_BIAS, _flop_sdpa_backward),
            **dict.fromkeys(_SOFTMAX_OPS, _flop_softmax),
            aten._softmax_backward_data.default: partial(_flop_softmax, backward=True),
            aten.layer_norm.default: _flop_layer_norm,
            aten.native_layer_norm.default: _flop_layer_norm,
            aten.native_layer_norm_backward.default: _flop_layer_norm_backward,
            aten.group_norm.default: partial(_flop_group_norm, native=False),
            aten.native_group_norm.default: _flop_group_norm,
            aten.native_group_norm_backward.default: _flop_group_norm_backward,
            aten.convolution_backward.default: _flop_convolution_backward,
            aten.linear_backward.default: _flop_linear_backward,
            aten.batch_norm.default: _flop_native_batch_norm,
            aten.native_batch_norm.default: _flop_native_batch_norm,
            aten.native_batch_norm_backward.default: _flop_native_batch_norm_backward,
            aten.cudnn_batch_norm.default: _flop_native_batch_norm,
            aten.cudnn_batch_norm_backward.default: _flop_cudnn_batch_norm_backward,
            aten.dropout.default: _flop_dropout,
            aten.dropout_.default: _flop_dropout,
            aten.native_dropout.default: _flop_native_dropout,
            aten.native_dropout_backward.default: _flop_native_dropout_backward,
            aten.max_pool2d.default: partial(_flop_max_pool, 2),
            aten.max_pool2d_with_indices.default: partial(_flop_max_pool, 2),
            aten.max_pool2d_with_indices_backward.default: _flop_null,
            aten.max_pool3d.default: partial(_flop_max_pool, 3),
            aten.max_pool3d_with_indices.default: partial(_flop_max_pool, 3),
            aten.max_pool3d_with_indices_backward.default: _flop_null,
            **{op: partial(_flop_avg_pool, dim) for op, dim in _AVG_POOL_DIMS.items()},
            aten.avg_pool2d_backward.default: partial(_flop_avg_pool_backward, 2),
            aten.avg_pool3d_backward.default: partial(_flop_avg_pool_backward, 3),
            **dict.fromkeys(_ADAPTIVE_AVG_POOL_OPS, _flop_adaptive_avg_pool),
            aten._adaptive_avg_pool2d_backward.default: partial(
                _flop_adaptive_avg_pool_backward, ndim=2
            ),
            aten._adaptive_avg_pool3d_backward.default: partial(
                _flop_adaptive_avg_pool_backward, ndim=3
            ),
            aten.adaptive_max_pool1d.default: _flop_adaptive_max_pool,
            aten.adaptive_max_pool2d.default: _flop_adaptive_max_pool,
            aten.adaptive_max_pool2d_backward.default: _flop_adaptive_max_pool_backward,
            aten.adaptive_max_pool3d.default: _flop_adaptive_max_pool,
            aten.adaptive_max_pool3d_backward.default: _flop_adaptive_max_pool_backward,
            aten.sum.default: _flop_sum,
            aten.sum.dim_IntList: _flop_sum,
            aten.mean.dim: _flop_mean,
            aten.mean.default: _flop_mean,
            aten.var.dim: _flop_var,
            aten.var.correction: _flop_var,
            aten.max.dim: _flop_max_dim,
            **dict.fromkeys(_ADD_SUB_OPS, _flop_add),
            **dict.fromkeys(_MUL_DIV_OPS | _COMPARISON_OPS, _flop_element_wise),
            aten.addcmul.default: _flop_addcmul,
            aten.neg.default: _flop_element_wise,
            aten.neg_.default: _flop_element_wise,
            aten.logical_and.default: _flop_element_wise,
            aten.logical_or.default: _flop_element_wise,
            aten.logical_xor.default: _flop_element_wise,
            aten.logical_not.default: _flop_element_wise,
            aten.sigmoid.default: _flop_sigmoid,
            aten.sigmoid_.default: _flop_sigmoid,
            aten.sigmoid_backward.default: _flop_sigmoid_backward,
            aten.silu.default: _flop_silu,
            aten.silu_.default: _flop_silu,
            aten.silu_backward.default: _flop_silu_backward,
            aten.gelu.default: _flop_gelu,
            aten.gelu_backward.default: _flop_gelu_backward,
            aten.embedding.default: _flop_null,
            aten.embedding_dense_backward.default: _flop_embedding_backward,
            aten.abs.default: _flop_element_wise,
            aten.abs_.default: _flop_element_wise,
            aten.relu.default: _flop_element_wise,
            aten.relu_.default: _flop_element_wise,
            aten.threshold_backward.default: _flop_element_wise,
            aten.pow.Tensor_Scalar: _flop_element_wise,
            aten.pow_.Scalar: _flop_element_wise,
            aten.reciprocal.default: _flop_element_wise,
            aten.cosh_.default: _flop_element_wise,
            aten.masked_fill_.Scalar: _flop_null,  # selection, no arithmetic
            aten.where.self: _flop_null,
            aten.scalar_tensor.default: _flop_null,
            aten.upsample_nearest2d.vec: _flop_null,
            aten.upsample_nearest2d.default: _flop_null,
            aten.upsample_nearest2d_backward.default: _flop_upsample_nearest_backward,
            aten.is_nonzero.default: _flop_null,
            aten._local_scalar_dense.default: _flop_null,  # Tensor.item()
            aten.stack.default: _flop_null,
            aten.cat.default: _flop_null,
            aten.repeat.default: _flop_null,
            aten.copy_.default: _flop_null,
            aten.scatter.src: _flop_null,
            **dict.fromkeys(_RESHAPE_OPS | _TO_OPS, _flop_null),
            aten.clone.default: _flop_null,
            aten._to_copy.default: _flop_null,
            aten.full_like.default: _flop_null,
            aten.ones_like.default: _flop_null,
            aten.zeros_like.default: _flop_null,
            aten.empty_like.default: _flop_null,
            aten.zeros.default: _flop_null,
            aten.new_zeros.default: _flop_null,
            aten.new_ones.default: _flop_null,
            aten.new_empty_strided.default: _flop_null,
            aten.bernoulli_.float: _flop_null,
            aten.view.default: _flop_null,
            aten.view_as.default: _flop_null,
            aten._unsafe_view.default: _flop_null,
            aten.as_strided.default: _flop_null,
            aten.transpose.int: _flop_null,
            aten.permute.default: _flop_null,
            aten.chunk.default: _flop_null,
            aten.split.Tensor: _flop_null,
            aten.slice.Tensor: _flop_null,
            aten.unsqueeze.default: _flop_null,
            aten.squeeze.dim: _flop_null,
            aten.unbind.int: _flop_null,
            aten.empty.memory_format: _flop_null,
            aten.select.int: _flop_null,
            aten.select_backward.default: _flop_null,
            aten.detach.default: _flop_null,
            aten.t.default: _flop_null,
            aten.expand.default: _flop_null,
        }
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
