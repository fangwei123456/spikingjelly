from __future__ import annotations

import math
from collections import Counter
from copy import copy
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F

from .._aten import _CONVOLUTION_OPS, _convolution_args
from ..base import BaseCounter, is_binary_tensor
from .config import SpikeSimEnergyConfig


__all__ = ["SpikeSimCounter"]


_EVENT_METRICS = (
    "dense_pe_cycle_count",
    "active_patch_tile_count",
    "active_row_count",
    "active_output_tile_site_count",
    "dense_patch_tile_count",
    "dense_row_count",
    "dense_output_tile_site_count",
)
_CALL_METRICS = ("total_calls", "event_driven_calls", "dense_fallback_calls")


@dataclass
class _StageMetadata:
    scope: str
    in_channels: int
    out_channels: int
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    out_channel_tiles: int
    input_tile_channels: list[int]
    shape_mismatch_detected: bool = False


@dataclass
class _Stage:
    metadata: _StageMetadata
    totals: Counter[str] = field(default_factory=Counter)
    active_rows: list[int] | None = field(default_factory=list)
    dense_rows: list[int] | None = field(default_factory=list)


def _sum_rows(previous, delta):
    if previous is None:
        return None
    if not previous:
        return delta.copy()
    if len(previous) != len(delta):
        return None
    return [a + b for a, b in zip(previous, delta)]


class SpikeSimCounter(BaseCounter[dict[str, int]]):
    metric_names = (*_EVENT_METRICS, *_CALL_METRICS)

    def __init__(
        self,
        *,
        config: SpikeSimEnergyConfig,
        strict: bool,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <SpikeSimCounter-cn>` | :ref:`English <SpikeSimCounter-en>`

        ----

        .. _SpikeSimCounter-cn:

        * **中文**

        在评估模式下关闭梯度，统计普通二维卷积的 PE 周期、分块活动和调用次数。
        ``get_total()`` 逐项返回总数。``get_stage_stats()`` 按卷积几何参数分组，
        另给出每个输入分块的行数。

        :param config: SpikeSim 能量配置
        :type config: SpikeSimEnergyConfig
        :param strict: 严格模式开关
        :type strict: bool

        ----

        .. _SpikeSimCounter-en:

        * **English**

        Count PE cycles, tile activity and calls for ungrouped Conv2d inference
        with gradients disabled. ``get_total()`` sums each metric separately.
        ``get_stage_stats()`` groups calls by convolution geometry and includes
        row counts for each input tile.

        :param config: SpikeSim energy configuration
        :type config: SpikeSimEnergyConfig
        :param strict: Whether to use strict mode
        :type strict: bool

        """
        super().__init__()
        self.config = config
        self.strict = strict
        self._stages: dict[str, _Stage] = {}
        self.warnings: list[str] = []
        self._warning_keys: set[str] = set()
        self._ones_kernel_cache: dict[
            tuple[int, int, int, torch.device], torch.Tensor
        ] = {}
        self.rules = {
            op: partial(self._count_convolution, op) for op in _CONVOLUTION_OPS
        }

    def reset(self) -> None:
        r"""清空最近一次分析的全部状态。Clear all state from the latest profile."""
        super().reset()
        self._stages.clear()
        self.warnings.clear()
        self._warning_keys.clear()
        self._ones_kernel_cache.clear()

    def count(
        self,
        func: Any,
        args: tuple,
        kwargs: dict,
        out: Any,
        active_modules: set[torch.nn.Module] | None = None,
        parent_names: set[str] | None = None,
    ) -> dict[str, int]:
        r"""
        **API Language** - :ref:`中文 <SpikeSimCounter.count-cn>` | :ref:`English <SpikeSimCounter.count-en>`

        ----

        .. _SpikeSimCounter.count-cn:

        * **中文**

        统计单次前向传播的计算成本。

        :param func: 待统计的算子
        :type func: Callable
        :param args: 位置参数
        :type args: tuple
        :param kwargs: 关键字参数
        :type kwargs: dict
        :param out: 卷积输出
        :type out: torch.Tensor
        :param active_modules: 活跃模块集合，默认 ``None`` 表示没有活跃模块。
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: 作用域名称集合，默认 ``None`` 时使用 ``Global``。
        :type parent_names: Optional[set[str]]
        :return: 本次卷积的指标增量。非严格模式下跳过的操作返回空字典。
        :rtype: dict[str, int]
        :raises KeyError: 未注册算子。
        :raises NotImplementedError: 严格模式下卷积超出模型范围。

        ----

        .. _SpikeSimCounter.count-en:

        * **English**

        Count the computation cost of a single forward propagation.

        :param func: The operator to count
        :type func: Callable
        :param args: Positional arguments
        :type args: tuple
        :param kwargs: Keyword arguments
        :type kwargs: dict
        :param out: Convolution output.
        :type out: torch.Tensor
        :param active_modules: Active modules. The default ``None`` means none.
        :type active_modules: Optional[set[torch.nn.Module]]
        :param parent_names: Enclosing scopes. The default ``None`` uses ``Global``.
        :type parent_names: Optional[set[str]]
        :return: Metric increments for this convolution, empty for a skipped call.
        :rtype: dict[str, int]
        :raises KeyError: The operator has no rule.
        :raises NotImplementedError: A convolution is out of scope in strict mode.
        """
        return self.rules[func](
            args,
            kwargs,
            out,
            active_modules=active_modules,
            parent_names=parent_names,
        )

    def _warn_or_raise(self, key: str, message: str) -> None:
        if self.strict:
            raise NotImplementedError(message)
        if key not in self._warning_keys:
            self._warning_keys.add(key)
            self.warnings.append(message)

    def _leaf_scope(self, parent_names: set[str] | None) -> str:
        names = [name for name in (parent_names or set()) if name != "Global"]
        if not names:
            return "Global"
        return max(names, key=lambda name: (name.count("."), len(name)))

    def _spike_event_counts(
        self,
        *,
        x: torch.Tensor,
        w: torch.Tensor,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        out_channel_tiles: int,
    ) -> tuple[int, list[int], int]:
        xbar_size = self.config.xbar_size
        c_in = x.shape[1]
        num_tiles = math.ceil(c_in / xbar_size)
        k_h, k_w = w.shape[2], w.shape[3]
        padded_channels = num_tiles * xbar_size
        if padded_channels == c_in:
            x_padded = x
        else:
            x_padded = F.pad(x, (0, 0, 0, 0, 0, padded_channels - c_in))

        tile_sums = (
            x_padded.reshape(x.shape[0], num_tiles, xbar_size, x.shape[2], x.shape[3])
            .sum(dim=2)
            .to(dtype=torch.float32)
        )
        cache_key = (num_tiles, k_h, k_w, tile_sums.device)
        if cache_key not in self._ones_kernel_cache:
            self._ones_kernel_cache[cache_key] = tile_sums.new_ones(
                (num_tiles, 1, k_h, k_w)
            )
        ones_kernel = self._ones_kernel_cache[cache_key]
        occupancy = F.conv2d(
            tile_sums, ones_kernel, None, stride, padding, dilation, num_tiles
        )

        active_patch = occupancy.gt(0)
        active_patch_tile_count = int(active_patch.sum().item())
        active_row_count_by_tile = [
            int(v) for v in occupancy.sum(dim=(0, 2, 3), dtype=torch.float64).tolist()
        ]
        active_site_mask = active_patch.any(dim=1)
        active_output_tile_site_count = out_channel_tiles * int(
            active_site_mask.sum().item()
        )
        return (
            active_patch_tile_count,
            active_row_count_by_tile,
            active_output_tile_site_count,
        )

    def _update_stage(
        self,
        *,
        scope: str,
        x: torch.Tensor,
        w: torch.Tensor,
        out: torch.Tensor,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
    ) -> dict[str, int]:
        tile_size = self.config.xbar_size
        out_channel_tiles = math.ceil(w.shape[0] / tile_size)
        input_tiles = [
            min(tile_size, w.shape[1] - start)
            for start in range(0, w.shape[1], tile_size)
        ]
        stage = self._stages.get(scope)
        if stage is None:
            metadata = _StageMetadata(
                scope=scope,
                in_channels=int(w.shape[1]),
                out_channels=int(w.shape[0]),
                kernel_size=(int(w.shape[2]), int(w.shape[3])),
                stride=stride,
                padding=padding,
                dilation=dilation,
                input_shape=tuple(x.shape),
                output_shape=tuple(out.shape),
                out_channel_tiles=out_channel_tiles,
                input_tile_channels=input_tiles,
            )
            stage = self._stages[scope] = _Stage(metadata)
        else:
            metadata = stage.metadata
            if metadata.input_shape != x.shape or metadata.output_shape != out.shape:
                metadata.shape_mismatch_detected = True
                self._warn_or_raise(
                    f"shape-mismatch:{scope}",
                    f"SpikeSim stage '{scope}' was invoked with inconsistent shapes.",
                )

        sites = out.shape[0] * out.shape[2] * out.shape[3]
        dense_patches = sites * len(input_tiles)
        dense_rows = [
            sites * channels * w.shape[2] * w.shape[3] for channels in input_tiles
        ]
        dense_outputs = sites * out_channel_tiles
        event = self.config.activity_mode == "event" and is_binary_tensor(x)
        if event:
            active_patches, active_rows, active_outputs = self._spike_event_counts(
                x=x,
                w=w,
                stride=stride,
                padding=padding,
                dilation=dilation,
                out_channel_tiles=out_channel_tiles,
            )
        else:
            active_patches, active_rows, active_outputs = (
                dense_patches,
                dense_rows,
                dense_outputs,
            )

        counts = {
            "dense_pe_cycle_count": dense_patches * out_channel_tiles,
            "active_patch_tile_count": active_patches,
            "active_row_count": sum(active_rows),
            "active_output_tile_site_count": active_outputs,
            "dense_patch_tile_count": dense_patches,
            "dense_row_count": sum(dense_rows),
            "dense_output_tile_site_count": dense_outputs,
            "total_calls": 1,
            "event_driven_calls": int(event),
            "dense_fallback_calls": int(not event),
        }
        # Different geometries can share the same module and ATen overload.
        stage.totals.update(counts)
        stage.active_rows = _sum_rows(stage.active_rows, active_rows)
        stage.dense_rows = _sum_rows(stage.dense_rows, dense_rows)
        return counts

    def _count_convolution(
        self,
        func,
        args,
        kwargs,
        out,
        *,
        active_modules=None,
        parent_names=None,
    ) -> dict[str, int]:
        scope = self._leaf_scope(parent_names)
        conv = _convolution_args(func, args)
        x, w = conv.x, conv.weight
        if x.ndim == 3 and w.ndim == 4:
            x, out = x.unsqueeze(0), out.unsqueeze(0)

        if conv.transposed:
            self._warn_or_raise(
                f"transposed-conv:{scope}",
                "SpikeSim energy only covers original SpikeSim Conv2d inference "
                f"stages; transposed convolutions are outside scope: {scope}.",
            )
            return {}
        if torch.is_grad_enabled() or any(m.training for m in (active_modules or ())):
            self._warn_or_raise(
                f"outside-scope:{scope}",
                f"SpikeSim requires Conv2d inference in eval mode without gradients: {scope}.",
            )
            return {}
        if conv.groups != 1:
            self._warn_or_raise(
                f"grouped-conv:{scope}",
                "SpikeSim event energy does not support grouped/depthwise "
                f"convolutions: {scope}.",
            )
            return {}
        if x.dim() != 4 or w.dim() != 4 or out.dim() != 4:
            self._warn_or_raise(
                f"conv-rank:{scope}",
                "SpikeSim event energy only supports Conv2d-like calls, but got "
                f"x.shape={tuple(x.shape)}, w.shape={tuple(w.shape)}, "
                f"out.shape={tuple(out.shape)}.",
            )
            return {}

        stride = conv.stride
        dilation = conv.dilation
        if conv.padding == "same":
            total = tuple((k - 1) * d for k, d in zip(w.shape[2:], dilation))
            padding = tuple(p // 2 for p in total)
            if any(p % 2 for p in total):
                x = F.pad(x, (0, total[1] % 2, 0, total[0] % 2))
        else:
            padding = (0, 0) if conv.padding == "valid" else conv.padding

        if scope in self._stages:
            metadata = self._stages[scope].metadata
            # Functional projections can share a module scope.
            kernel = (
                metadata.out_channels,
                metadata.in_channels,
                *metadata.kernel_size,
            )
            if kernel != tuple(w.shape):
                scope += f"[{','.join(map(str, w.shape))}]"
            if (metadata.stride, metadata.padding, metadata.dilation) != (
                stride,
                padding,
                dilation,
            ):
                scope += f"[stride={stride},padding={padding},dilation={dilation}]"
            # ATen can lower asymmetric "same" padding to a larger input.
            if metadata.input_shape[2:] != x.shape[2:] and not any(
                isinstance(m, torch.nn.Conv2d) for m in (active_modules or ())
            ):
                scope += f"[input={tuple(x.shape[2:])}]"

        return self._update_stage(
            scope=scope,
            x=x,
            w=w,
            out=out,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )

    def get_stage_stats(self) -> dict[str, dict[str, Any]]:
        r"""
        **API Language** - :ref:`中文 <SpikeSimCounter.get_stage_stats-cn>` | :ref:`English <SpikeSimCounter.get_stage_stats-en>`

        ----

        .. _SpikeSimCounter.get_stage_stats-cn:

        * **中文**

        :return: 各阶段的 PE 周期和活动量快照。若输入分块数发生变化，逐块行数为 ``None``。
        :rtype: dict[str, dict[str, Any]]

        ----

        .. _SpikeSimCounter.get_stage_stats-en:

        * **English**

        :return: PE cycles and activity by stage. Per-tile row counts are
            ``None`` if the number of input tiles changed.
        :rtype: dict[str, dict[str, Any]]
        """
        return {
            name: {
                **{key: stage.totals[key] for key in _EVENT_METRICS},
                "active_row_count_by_tile": copy(stage.active_rows),
                "dense_row_count_by_tile": copy(stage.dense_rows),
            }
            for name, stage in self._stages.items()
        }

    def get_stage_metadata(self) -> dict[str, dict[str, Any]]:
        r"""
        **API Language** - :ref:`中文 <SpikeSimCounter.get_stage_metadata-cn>` | :ref:`English <SpikeSimCounter.get_stage_metadata-en>`

        ----

        .. _SpikeSimCounter.get_stage_metadata-cn:

        * **中文**

        :return: 各阶段的卷积参数、张量形状、分块布局和调用次数快照。
        :rtype: dict[str, dict[str, Any]]

        ----

        .. _SpikeSimCounter.get_stage_metadata-en:

        * **English**

        :return: A snapshot of convolution parameters, shapes, tile layout
            and call counts by stage.
        :rtype: dict[str, dict[str, Any]]
        """
        return {
            name: {
                **asdict(stage.metadata),
                **{key: stage.totals[key] for key in _CALL_METRICS},
            }
            for name, stage in self._stages.items()
        }
