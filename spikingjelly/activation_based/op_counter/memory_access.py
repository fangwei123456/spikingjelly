from functools import partial
from typing import Any, Callable

import torch
import torch.nn as nn

from ._aten import (
    _ADAPTIVE_AVG_POOL_OPS,
    _ADD_SUB_OPS,
    _AVG_POOL_DIMS,
    _COMPARISON_OPS,
    _MUL_DIV_OPS,
    _IF_FORWARD,
    _LIF_FORWARD,
    _RESHAPE_OPS,
    _SDPA_BACKWARD_BIAS,
    _SDPA_OPS,
    _SOFTMAX_OPS,
    _TO_OPS,
    _convolution_args,
    _matrix_args,
    _projection_rules,
)
from .base import BaseCounter

aten = torch.ops.aten
__all__ = ["MemoryAccessCounter"]


def _bytes(x: torch.Tensor):
    return x.element_size() * x.numel() if torch.is_tensor(x) else 0


def _memory_null(args, kwargs, out):
    return 0


def _memory_neuron(args, kwargs, out):
    # Sequence input, initial voltage and the outputs visible at the operator boundary.
    return sum(_bytes(t) for t in (*args[:2], *out))


def _memory_matrix(op, args, kwargs, out):
    x, w, bias = _matrix_args(op, args)
    reads = _bytes(x) + _bytes(w)
    if kwargs.get("beta", 1) != 0:
        reads += _bytes(bias)
    return reads + _bytes(out)


def _memory_convolution(op, args, kwargs, out):
    conv = _convolution_args(op, args)
    return _bytes(conv.x) + _bytes(conv.weight) + _bytes(conv.bias) + _bytes(out)


def _memory_projection_backward(args, kwargs, out, *, linear=False):
    if linear:
        x, grad_out, w = args[:3]
    else:
        grad_out, x, w = args[:3]
    output_mask = args[-1]
    total = _bytes(grad_out)
    if output_mask[0]:
        total += _bytes(w) + _bytes(out[0])
    if output_mask[1]:
        total += _bytes(x) + _bytes(out[1])
    if output_mask[2]:
        total += _bytes(out[2])
    return total


def _memory_max_pool2d_with_indices(args, kwargs, out):
    x = args[0]
    y, indices = out
    return _bytes(x) + _bytes(y) + _bytes(indices)


def _memory_max_pool2d_with_indices_backward(args, kwargs, out):
    # aten signature: (grad_output, self, kernel_size, stride, padding, dilation,
    # ceil_mode, indices); self is only needed for its shape.
    grad_output, indices = args[0], args[7]
    grad_x = out
    return _bytes(grad_output) + _bytes(indices) + _bytes(grad_x)


def _memory_adaptive_max_pool_backward(args, kwargs, out):
    grad_output, indices = args[0], args[2]
    return _bytes(grad_output) + _bytes(indices) + _bytes(out)


def _memory_read_write(args, kwargs, out):
    x = args[0]
    return _bytes(x) + _bytes(out)


def _memory_maybe_copy(args, kwargs, out):
    return 0 if torch._C._is_alias_of(args[0], out) else _bytes(args[0]) + _bytes(out)


def _memory_read_write_tuple(args, kwargs, out):
    return _bytes(args[0]) + sum(_bytes(y) for y in out)


def _memory_copy_(args, kwargs, out):
    return _bytes(args[1]) + _bytes(out)  # read src, write self


def _memory_scatter_src(args, kwargs, out):
    x, _dim, index, src = args[:4]
    return _bytes(x) + _bytes(index) + _bytes(src) + _bytes(out)


def _memory_element_wise_ternary(args, kwargs, out):
    return sum(_bytes(x) for x in args[:3]) + _bytes(out)


def _memory_element_wise_binary(args, kwargs, out):
    x, y = args[:2]
    return _bytes(x) + _bytes(y) + _bytes(out)


def _memory_stack(args, kwargs, out):
    tensor_list = args[0]
    return sum(_bytes(x) for x in tensor_list) + _bytes(out)


def _memory_full_like(args, kwargs, out):
    return _bytes(out)


def _memory_select_backward(args, kwargs, out):
    return _bytes(args[0]) + _bytes(out)


def _memory_sdpa(args, kwargs, out):
    primary_out = out[0] if isinstance(out, (tuple, list)) else out
    bias = args[3] if len(args) > 3 and torch.is_tensor(args[3]) else None
    if bias is None:
        bias = kwargs.get("attn_mask", kwargs.get("attn_bias"))
    return sum(_bytes(x) for x in (*args[:3], bias, primary_out))


def _memory_sdpa_backward(args, kwargs, out, *, bias_index):
    bias = (
        args[bias_index]
        if bias_index is not None
        and len(args) > bias_index
        and torch.is_tensor(args[bias_index])
        else kwargs.get("attn_mask", kwargs.get("attn_bias"))
    )
    outputs = out if isinstance(out, (tuple, list)) else (out,)
    return sum(_bytes(x) for x in (*args[:4], bias, *outputs))


def _memory_layer_norm(args, kwargs, out):
    outputs = out if isinstance(out, tuple) else (out,)
    return sum(_bytes(t) for t in (*args[:4], *outputs))


def _norm_backward_memory(grad, x, mean, rstd, weight, mask, out):
    dx, dw, _db = mask
    total = _bytes(grad) + sum(_bytes(t) for t in out)
    if dx or dw:
        total += _bytes(x) + _bytes(mean) + _bytes(rstd)
    if dx:
        total += _bytes(weight)
    return total


def _memory_layer_norm_backward(args, kwargs, out):
    grad, x, _shape, mean, rstd, weight, _bias, mask = args
    return _norm_backward_memory(grad, x, mean, rstd, weight, mask, out)


def _memory_group_norm_backward(args, kwargs, out):
    grad, x, mean, rstd, weight, _, _, _, _, mask = args
    return _norm_backward_memory(grad, x, mean, rstd, weight, mask, out)


def _memory_embedding(args, kwargs, out):
    return _bytes(args[1]) + 2 * _bytes(out)


def _memory_embedding_backward(args, kwargs, out):
    return _bytes(args[0]) + _bytes(args[1]) + _bytes(out)


def _memory_native_batch_norm(args, kwargs, out):
    reads = sum(_bytes(t) for t in args[:5])
    if torch.is_tensor(out):
        return reads + _bytes(out)
    writes = out[:3] if args[5] else out[:1]
    return reads + sum(_bytes(t) for t in writes)


def _memory_native_batch_norm_backward(args, kwargs, out):
    grad_output, x, gamma, running_mean, running_var, saved_mean, saved_invstd = args[
        :7
    ]
    train, output_mask = args[-3], args[-1]

    m = sum(_bytes(grad) for grad in out)
    if train:
        if output_mask[0]:  # grad_input
            m += _bytes(grad_output)
            m += _bytes(x) + _bytes(saved_mean) + _bytes(saved_invstd)
            m += _bytes(gamma)
            # grad_gamma and grad_beta has been computed!
        elif output_mask[1]:  # grad_gamma
            m += _bytes(grad_output)
            m += _bytes(x) + _bytes(saved_mean) + _bytes(saved_invstd)
        elif output_mask[2]:  # grad_beta
            m += _bytes(grad_output)
    else:
        mean = saved_mean if _bytes(saved_mean) else running_mean
        var = saved_invstd if _bytes(saved_invstd) else running_var
        if output_mask[0]:  # grad_input
            m += _bytes(grad_output) + _bytes(var) + _bytes(gamma)
        if output_mask[1]:  # grad_gamma
            m += _bytes(x) + _bytes(mean)
            if not output_mask[0]:
                m += _bytes(var) + _bytes(grad_output)
        if output_mask[2] and not output_mask[0] and not output_mask[1]:
            m += _bytes(grad_output)
    return m


def _memory_cudnn_batch_norm(args, kwargs, out):
    return _memory_native_batch_norm(args, kwargs, out) + _bytes(out[3])


def _memory_cudnn_batch_norm_backward(args, kwargs, out):
    x, grad_output, weight = args[:3]
    saved_mean, saved_invstd, _, reserve = args[5:]
    return sum(
        _bytes(t)
        for t in (x, grad_output, weight, saved_mean, saved_invstd, reserve, *out)
    )


def _memory_native_dropout(args, kwargs, out):
    x, p, train = args
    if x.is_cuda and p == 1 and train is not False:
        return sum(_bytes(t) for t in out)
    return _memory_read_write_tuple(args, kwargs, out)


def _memory_dropout(args, kwargs, out, *, inplace=False):
    x, p, train = args
    n = x.numel()
    if not train or p == 0 or n == 0:
        return 0
    element_bytes = x.element_size()
    data_bytes = n * element_bytes
    if p == 1:
        return 2 * (data_bytes + element_bytes)  # write and read zero
    if x.is_cuda and not inplace:
        return 2 * data_bytes + n  # fused bool mask
    # Fill the mask, read and scale it, then read it again to multiply x.
    return 6 * data_bytes


class MemoryAccessCounter(BaseCounter[int | float]):
    def __init__(
        self,
        extra_rules: dict[Any, Callable] | None = None,
        extra_ignore_modules: list[type[nn.Module]] | None = None,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <MemoryAccessCounter.__init__-cn>` | :ref:`English <MemoryAccessCounter.__init__-en>`

        ----

        .. _MemoryAccessCounter.__init__-cn:

        * **中文**

        用 :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        按算子读写的张量大小估算理想访存量下界，单位为字节。
        视图操作无需搬运数据。注册的 IF 和 LIF 前向算子只计输入和输出张量，
        内部临时张量不可见。实际硬件流量取决于内核实现和缓存。
        单个缩放点积注意力前向算子读取 Q、K、V 和可选掩码，写入主输出。
        LayerNorm 返回均值和标准差倒数时，写入这两个张量也计入访存。

        :param extra_rules: 用 ``{aten_op: func}`` 补充或替换规则。
            ``func(args, kwargs, out)`` 返回读写字节数。默认 ``None``，只用内置规则。
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: 要跳过的模块类型。其子模块也会跳过。
            默认 ``None``，不额外排除模块。
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        .. _MemoryAccessCounter.__init__-en:

        * **English**

        Use :class:`DispatchCounterMode <spikingjelly.activation_based.op_counter.base.DispatchCounterMode>`
        to estimate a lower bound on memory traffic in bytes from the tensors
        each operator reads and writes. Views move no data. Actual hardware
        traffic depends on the kernel and the cache. For registered IF and
        LIF forward operators, only tensor inputs and outputs are visible.
        A single scaled dot-product attention forward operator reads Q, K, V
        and the optional mask and writes the main output. LayerNorm also
        writes the mean and reciprocal standard deviation when it returns them.

        :param extra_rules: Add or replace rules with ``{aten_op: func}``.
            ``func(args, kwargs, out)`` returns the number of bytes read and written.
            The default ``None`` uses only the built-in rules.
        :type extra_rules: Optional[dict[Any, Callable]]
        :param extra_ignore_modules: Skip modules of these types and their children.
            The default ``None`` excludes no additional modules.
        :type extra_ignore_modules: Optional[list[type[torch.nn.Module]]]

        ----

        * **代码示例 | Example**

        .. code-block:: python

            from spikingjelly.activation_based.op_counter import (
                MemoryAccessCounter,
                DispatchCounterMode,
            )
            import torch
            import torch.nn as nn

            model = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
            x = torch.randn(32, 100)

            memory_counter = MemoryAccessCounter()

            with DispatchCounterMode([memory_counter]):
                output = model(x)

            total_bytes = memory_counter.get_total()
            print(f"Total memory access: {total_bytes / 1024:.2f} KB")
        """
        super().__init__()
        self.rules = {
            **_projection_rules(_memory_matrix, _memory_convolution),
            _IF_FORWARD: _memory_neuron,
            _LIF_FORWARD: _memory_neuron,
            **dict.fromkeys(_SDPA_OPS, _memory_sdpa),
            **dict.fromkeys(_SOFTMAX_OPS, _memory_read_write),
            aten._softmax_backward_data.default: _memory_element_wise_binary,
            aten.layer_norm.default: _memory_layer_norm,
            aten.native_layer_norm.default: _memory_layer_norm,
            aten.native_layer_norm_backward.default: _memory_layer_norm_backward,
            aten.group_norm.default: _memory_layer_norm,
            aten.native_group_norm.default: _memory_layer_norm,
            aten.native_group_norm_backward.default: _memory_group_norm_backward,
            **{
                op: partial(_memory_sdpa_backward, bias_index=index)
                for op, index in _SDPA_BACKWARD_BIAS.items()
            },
            aten.convolution_backward.default: _memory_projection_backward,
            aten.linear_backward.default: partial(
                _memory_projection_backward, linear=True
            ),
            aten.batch_norm.default: _memory_native_batch_norm,
            aten.native_batch_norm.default: _memory_native_batch_norm,
            aten.native_batch_norm_backward.default: _memory_native_batch_norm_backward,
            aten.cudnn_batch_norm.default: _memory_cudnn_batch_norm,
            aten.cudnn_batch_norm_backward.default: _memory_cudnn_batch_norm_backward,
            aten.dropout.default: _memory_dropout,
            aten.dropout_.default: partial(_memory_dropout, inplace=True),
            aten.native_dropout.default: _memory_native_dropout,
            aten.native_dropout_backward.default: _memory_element_wise_binary,
            aten.max_pool2d.default: _memory_read_write,
            aten.max_pool2d_with_indices.default: _memory_max_pool2d_with_indices,
            aten.max_pool2d_with_indices_backward.default: _memory_max_pool2d_with_indices_backward,
            aten.max_pool3d.default: _memory_read_write,
            aten.max_pool3d_with_indices.default: _memory_max_pool2d_with_indices,
            aten.max_pool3d_with_indices_backward.default: _memory_max_pool2d_with_indices_backward,
            **dict.fromkeys(_AVG_POOL_DIMS, _memory_read_write),
            aten.avg_pool2d_backward.default: _memory_read_write,
            aten.avg_pool3d_backward.default: _memory_read_write,
            **dict.fromkeys(_ADAPTIVE_AVG_POOL_OPS, _memory_read_write),
            aten._adaptive_avg_pool2d_backward.default: _memory_read_write,
            aten._adaptive_avg_pool3d_backward.default: _memory_read_write,
            aten.adaptive_max_pool1d.default: _memory_read_write_tuple,
            aten.adaptive_max_pool2d.default: _memory_read_write_tuple,
            aten.adaptive_max_pool2d_backward.default: _memory_adaptive_max_pool_backward,
            aten.adaptive_max_pool3d.default: _memory_read_write_tuple,
            aten.adaptive_max_pool3d_backward.default: _memory_adaptive_max_pool_backward,
            aten.sum.default: _memory_read_write,
            aten.sum.dim_IntList: _memory_read_write,
            aten.mean.dim: _memory_read_write,
            aten.mean.default: _memory_read_write,
            aten.var.dim: _memory_read_write,
            aten.var.correction: _memory_read_write,
            aten.max.dim: _memory_read_write_tuple,
            **dict.fromkeys(
                _ADD_SUB_OPS | _MUL_DIV_OPS | _COMPARISON_OPS,
                _memory_element_wise_binary,
            ),
            aten.addcmul.default: _memory_element_wise_ternary,
            aten.where.self: _memory_element_wise_ternary,
            aten.scalar_tensor.default: _memory_full_like,
            aten.neg.default: _memory_read_write,
            aten.neg_.default: _memory_read_write,
            aten.abs.default: _memory_read_write,
            aten.abs_.default: _memory_read_write,
            aten.relu.default: _memory_read_write,
            aten.relu_.default: _memory_read_write,
            aten.silu.default: _memory_read_write,
            aten.silu_.default: _memory_read_write,
            aten.silu_backward.default: _memory_element_wise_binary,
            aten.gelu.default: _memory_read_write,
            aten.gelu_backward.default: _memory_element_wise_binary,
            aten.embedding.default: _memory_embedding,
            aten.embedding_dense_backward.default: _memory_embedding_backward,
            aten.pow.Tensor_Scalar: _memory_read_write,
            aten.pow_.Scalar: _memory_read_write,
            aten.reciprocal.default: _memory_read_write,
            aten.cosh_.default: _memory_read_write,
            aten.masked_fill_.Scalar: _memory_element_wise_binary,
            aten.upsample_nearest2d.vec: _memory_read_write,
            aten.upsample_nearest2d.default: _memory_read_write,
            aten.upsample_nearest2d_backward.default: _memory_read_write,
            aten.is_nonzero.default: _memory_null,
            aten._local_scalar_dense.default: _memory_null,  # Tensor.item()
            aten.threshold_backward.default: _memory_element_wise_binary,
            aten.sigmoid_backward.default: _memory_element_wise_binary,
            aten.logical_and.default: _memory_element_wise_binary,
            aten.logical_or.default: _memory_element_wise_binary,
            aten.logical_xor.default: _memory_element_wise_binary,
            aten.logical_not.default: _memory_read_write,
            aten.sigmoid.default: _memory_read_write,
            aten.sigmoid_.default: _memory_read_write,
            aten.stack.default: _memory_stack,
            aten.cat.default: _memory_stack,
            aten.repeat.default: _memory_read_write,
            aten.copy_.default: _memory_copy_,
            aten.scatter.src: _memory_scatter_src,
            **dict.fromkeys(_RESHAPE_OPS | _TO_OPS, _memory_maybe_copy),
            aten.clone.default: _memory_read_write,
            aten._to_copy.default: _memory_read_write,
            aten.full_like.default: _memory_full_like,
            aten.ones_like.default: _memory_full_like,
            aten.zeros_like.default: _memory_full_like,
            aten.zeros.default: _memory_full_like,
            aten.new_zeros.default: _memory_full_like,
            aten.new_ones.default: _memory_full_like,
            aten.bernoulli_.float: _memory_full_like,  # in-place random fill
            aten.empty_like.default: _memory_null,
            aten.new_empty_strided.default: _memory_null,
            aten.view.default: _memory_null,
            aten.view_as.default: _memory_null,
            aten._unsafe_view.default: _memory_null,
            aten.as_strided.default: _memory_null,
            aten.transpose.int: _memory_null,
            aten.permute.default: _memory_null,
            aten.chunk.default: _memory_null,
            aten.split.Tensor: _memory_null,
            aten.slice.Tensor: _memory_null,
            aten.unsqueeze.default: _memory_null,
            aten.squeeze.dim: _memory_null,
            aten.unbind.int: _memory_null,
            aten.empty.memory_format: _memory_null,
            aten.select.int: _memory_null,  # return a view
            aten.select_backward.default: _memory_select_backward,  # involve load store
            aten.detach.default: _memory_null,
            aten.t.default: _memory_null,
            aten.expand.default: _memory_null,
        }
        self.rules.update(extra_rules or {})
        self.ignore_modules.extend(extra_ignore_modules or [])
