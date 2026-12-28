from __future__ import annotations

import concurrent.futures
import copy
import functools
import inspect
import weakref
from typing import Callable, Optional

import torch

from .. import base
from spikingjelly.logger import logger

__all__ = ["FlexSN"]

# Live FlexSN modules by id: torch.compile passes only constants to
# _select_while_tracing, so it finds its module here.
_SELECTION_OWNERS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_NESTED_BUILD_SUPPORTED = torch.__version__ >= "2.11"


@torch.compiler.assume_constant_result
def _select_while_tracing(
    owner_id: int, device: torch.device, dtype: torch.dtype
) -> bool:
    # Selecting the implementation may trace the core and build Triton kernels,
    # which needs real tensors. torch.compile runs this function eagerly while
    # tracing and keeps its result, so a first call under torch.compile, with
    # fullgraph=True too, builds the kernels without a graph break. The build
    # runs in a fresh thread, outside the caller's compile state. Before Torch
    # 2.11, compile metrics are process-wide and a nested AOT trace corrupts the
    # caller's compilation, so it returns False and the caller selects outside
    # the graph instead.
    module = _SELECTION_OWNERS[owner_id]
    if module._selection_ready(device, dtype):
        return True
    if not _NESTED_BUILD_SUPPORTED:
        return False
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        pool.submit(module._select_implementation, device, dtype).result()
    return True


def _as_tuple(value) -> tuple:
    return (value,) if isinstance(value, torch.Tensor) else tuple(value)


def _contains_tensor(value) -> bool:
    if isinstance(value, (torch.Tensor, torch.nn.Module)):
        return True
    if isinstance(value, functools.partial):
        return (
            _contains_tensor(value.func)
            or _contains_tensor(value.args)
            or _contains_tensor(value.keywords)
        )
    if isinstance(value, dict):
        return any(_contains_tensor(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(v) for v in value)
    return False


def _reject_captured_tensors(core: Callable) -> None:
    if isinstance(core, torch.nn.Module):
        raise TypeError(
            "FlexSN core must be a pure callable. Pass tensor parameters through "
            "static_inputs instead of capturing an nn.Module."
        )
    if isinstance(core, functools.partial) and _contains_tensor(core):
        raise TypeError(
            "FlexSN core cannot capture tensor-valued partial arguments; "
            "pass them through static_inputs."
        )
    while isinstance(core, functools.partial):
        core = core.func
    closure = getattr(core, "__closure__", None)
    if closure is not None:
        for cell in closure:
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if _contains_tensor(value):
                raise TypeError(
                    "FlexSN core cannot capture tensors or modules; pass tensor "
                    "values through static_inputs."
                )


def _infer_num_inputs(core: Callable, num_states: int, num_static: int) -> int:
    parameters = tuple(inspect.signature(core).parameters.values())
    if any(
        parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters
    ):
        raise TypeError("FlexSN core cannot use variadic positional arguments.")
    positional = sum(
        parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    )
    num_inputs = positional - num_states - num_static
    if num_inputs <= 0:
        raise ValueError("FlexSN core must accept at least one step input.")
    return num_inputs


class FlexSN(base.MemoryModule):
    _trace_attributes = ("state_seqs",)

    def __init__(
        self,
        core: Callable,
        num_states: int,
        static_inputs: tuple[torch.Tensor, ...] = (),
        step_mode: str = "m",
        store_state_seqs: bool = False,
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <FlexSN.__init__-cn>` | :ref:`English <FlexSN.__init__-en>`

        ----

        .. _FlexSN.__init__-cn:

        * **中文**

        根据纯 PyTorch 单步函数构造有状态脉冲神经元。``core`` 的签名为
        ``core(*step_inputs, *states, *static_inputs)``，返回
        ``(*outputs, *updated_states)``。输入和输出数量由函数签名与一次单位
        张量追踪推导，``num_states`` 个更新状态始终位于返回值末尾。
        公开和底层显式前向省略 ``static_inputs`` 时都使用当前登记值。
        显式传入的元组只覆盖本次调用，不替换参数或缓冲区。

        :param core: 不捕获 Tensor 或 ``nn.Module`` 的纯单步函数。
            构造时会用与首个 static input 相同 dtype/device 的单位张量执行
            一次 ``core`` 以推导输出数量；没有 static input 时使用 CPU float32。
        :type core: Callable
        :param num_states: 状态张量数量。
        :type num_states: int
        :param static_inputs: 每个时间步复用的 Tensor。Parameter 注册为参数，
            其他 Tensor 注册为 buffer。
        :type static_inputs: tuple[torch.Tensor, ...]
        :param step_mode: ``"s"`` 或 ``"m"``；CUDA 多步调用自动选择兼容实现。
        :type step_mode: str
        :param store_state_seqs: managed 多步调用是否保存完整状态序列。
        :type store_state_seqs: bool
        :raises TypeError: ``core`` 捕获 Tensor/模块，或 static input 不是 Tensor。
        :raises ValueError: 参数或 step_mode 无效。
        :raises RuntimeError: ``core`` 无法使用构造期单位张量执行。

        ----

        .. _FlexSN.__init__-en:

        * **English**

        Build a stateful spiking neuron from a pure PyTorch single-step
        callable. ``core`` has signature
        ``core(*step_inputs, *states, *static_inputs)`` and returns
        ``(*outputs, *updated_states)``. Input and output arities are inferred
        from the callable signature and a unit-tensor trace; the final
        ``num_states`` returns are the updated states.

        All explicit forward methods use the current registered static tensors
        when ``static_inputs`` is omitted. A supplied tuple applies only to this call.

        :param core: Pure single-step callable that captures no Tensor or module.
            Construction runs ``core`` once with unit tensors matching the first
            static input's dtype/device to infer output arity; CPU float32 is
            used when no static input exists.
        :type core: Callable
        :param num_states: Number of state tensors.
        :type num_states: int
        :param static_inputs: Tensors reused at every step. Parameters are
            registered as parameters and other tensors as buffers.
        :type static_inputs: tuple[torch.Tensor, ...]
        :param step_mode: ``"s"`` or ``"m"``; CUDA multi-step calls select a compatible implementation automatically.
        :type step_mode: str
        :param store_state_seqs: Save full state sequences for managed multi-step calls.
        :type store_state_seqs: bool
        :raises TypeError: If ``core`` captures tensors/modules or a static input is not a Tensor.
        :raises ValueError: If an argument or step_mode is invalid.
        :raises RuntimeError: If ``core`` cannot run with the construction-time unit tensors.
        """
        super().__init__()
        if not callable(core):
            raise TypeError("FlexSN core must be callable.")
        if not isinstance(num_states, int) or num_states < 0:
            raise ValueError("FlexSN num_states must be a non-negative integer.")
        _reject_captured_tensors(core)

        self.core = core
        self.num_states = num_states
        self._static_input_names = tuple(
            f"_static_input_{i}" for i in range(len(static_inputs))
        )
        for name, tensor in zip(self._static_input_names, static_inputs, strict=True):
            if isinstance(tensor, torch.nn.Parameter):
                self.register_parameter(name, tensor)
            elif isinstance(tensor, torch.Tensor):
                self.register_buffer(name, tensor)
            else:
                raise TypeError(
                    "FlexSN static_inputs must contain tensors, but got "
                    f"{type(tensor).__name__}."
                )

        self._state_names = tuple(f"_state_{i}" for i in range(num_states))
        for name in self._state_names:
            self.register_memory(name, None)

        self._num_inputs = _infer_num_inputs(
            core, num_states, len(self._static_input_names)
        )
        self._num_outputs: int | None = None
        self._triton_handle: int | None = None
        self._triton_handle_finalizer = None
        self._triton_runtime_dtype: torch.dtype | None = None
        self._triton_capability: dict[tuple[torch.device, torch.dtype], bool] = {}
        self.state_seqs: tuple[torch.Tensor, ...] | None = None
        self._store_state_seqs = bool(store_state_seqs)

        self._infer_output_arity()
        self.step_mode = step_mode
        _SELECTION_OWNERS[id(self)] = self

    @property
    def static_inputs(self) -> tuple[torch.Tensor, ...]:
        return tuple(getattr(self, name) for name in self._static_input_names)

    def _get_states(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(self._memories[name] for name in self._state_names)

    def _set_states(self, values: tuple[torch.Tensor, ...]) -> None:
        values = tuple(values)
        if len(values) != self.num_states:
            raise ValueError(
                f"FlexSN expected {self.num_states} states, but got {len(values)}."
            )
        for name, value in zip(self._state_names, values, strict=True):
            if not isinstance(value, torch.Tensor):
                raise TypeError("FlexSN states must be tensors.")
            self._memories[name] = value

    states = property(_get_states, _set_states)

    @property
    def store_state_seqs(self) -> bool:
        return self._store_state_seqs

    @store_state_seqs.setter
    def store_state_seqs(self, value: bool) -> None:
        self._store_state_seqs = bool(value)
        self.state_seqs = None

    @property
    def step_mode(self) -> str:
        return self._step_mode

    @step_mode.setter
    def step_mode(self, value: str) -> None:
        if value not in ("s", "m"):
            raise ValueError(f"Unsupported FlexSN step_mode: {value!r}.")
        self._step_mode = value
        if hasattr(self, "state_seqs"):
            self.state_seqs = None

    def reset(self) -> None:
        super().reset()
        self.state_seqs = None

    @staticmethod
    def init_states(
        num_states: int, step_mode: str, *inputs: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        if not inputs:
            raise ValueError("FlexSN requires at least one input tensor.")
        if step_mode == "m" and inputs[0].dim() == 0:
            raise ValueError("FlexSN multi-step inputs must have a time dimension.")
        if step_mode == "m" and inputs[0].shape[0] == 0:
            raise ValueError("FlexSN does not support empty multi-step inputs.")
        reference = inputs[0] if step_mode == "s" else inputs[0][0]
        return tuple(torch.zeros_like(reference) for _ in range(num_states))

    def materialize_states(
        self,
        inputs: tuple[object, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[object, ...]:
        if len(states) != self.num_states:
            raise ValueError(
                f"FlexSN expected {self.num_states} states, but got {len(states)}."
            )
        if any(state is None for state in states):
            return self.init_states(self.num_states, step_mode, *inputs)
        return states

    def _validate_operands(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
        step_mode: str,
    ) -> torch.Tensor:
        if not inputs:
            raise ValueError("FlexSN requires at least one input tensor.")
        if len(states) != self.num_states:
            raise ValueError(
                f"FlexSN expected {self.num_states} states, but got {len(states)}."
            )
        if len(static_inputs) != len(self._static_input_names):
            raise ValueError(
                f"FlexSN expected {len(self._static_input_names)} static inputs, "
                f"but got {len(static_inputs)}."
            )
        operands = (*inputs, *states, *static_inputs)
        if any(not isinstance(tensor, torch.Tensor) for tensor in operands):
            raise TypeError("FlexSN inputs, states, and static_inputs must be tensors.")
        if step_mode == "m":
            if any(tensor.dim() == 0 for tensor in inputs):
                raise ValueError("FlexSN multi-step inputs must have a time dimension.")
            T = inputs[0].shape[0]
            if T == 0:
                raise ValueError("FlexSN does not support empty multi-step inputs.")
            if any(tensor.shape[0] != T for tensor in inputs):
                raise ValueError("FlexSN input sequences must share the same T.")
            step_inputs = tuple(tensor[0] for tensor in inputs)
            reference = step_inputs[0]
        else:
            step_inputs = inputs
            reference = inputs[0]
        for tensor in (*step_inputs, *states):
            if (
                tensor.numel() != reference.numel()
                or tensor.dtype != reference.dtype
                or tensor.device != reference.device
            ):
                raise ValueError(
                    "FlexSN inputs and states must share per-step numel, dtype, "
                    "and device."
                )
        for tensor in static_inputs:
            if (
                tensor.numel() not in (1, reference.numel())
                or tensor.dtype != reference.dtype
                or tensor.device != reference.device
            ):
                raise ValueError(
                    "FlexSN static inputs must be scalar or match the per-step "
                    "numel, dtype, and device."
                )
        if len(inputs) != self._num_inputs:
            raise ValueError(
                f"FlexSN core interface expects {self._num_inputs} inputs, "
                f"but got {len(inputs)}."
            )
        return reference

    def _split_returns(
        self, returns, reference: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        returns = _as_tuple(returns)
        if len(returns) < self.num_states:
            raise ValueError(
                f"FlexSN core returned {len(returns)} tensors, fewer than "
                f"num_states={self.num_states}."
            )
        num_outputs = len(returns) - self.num_states
        if num_outputs != self._num_outputs:
            raise ValueError(
                f"FlexSN core interface expects {self._num_outputs} outputs, "
                f"but returned {num_outputs}."
            )
        if any(not isinstance(tensor, torch.Tensor) for tensor in returns):
            raise TypeError("FlexSN core must return tensors.")
        for tensor in returns:
            if (
                tensor.numel() != reference.numel()
                or tensor.dtype != reference.dtype
                or tensor.device != reference.device
            ):
                raise ValueError(
                    "FlexSN outputs and updated states must match the per-step "
                    "numel, dtype, and device."
                )
        return returns[:num_outputs], returns[num_outputs:]

    def _core_step(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        reference = self._validate_operands(inputs, states, static_inputs, "s")
        return self._split_returns(
            self.core(*inputs, *states, *static_inputs), reference
        )

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        *,
        static_inputs: Optional[tuple[torch.Tensor, ...]] = None,
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <FlexSN.single_step_functional_forward-cn>` | :ref:`English <FlexSN.single_step_functional_forward-en>`

        ----

        .. _FlexSN.single_step_functional_forward-cn:

        * **中文**

        使用已物化的状态计算一步，不写入模块或记录轨迹。

        :param inputs: 单步输入。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 与单步输入元素数、类型、设备一致的状态张量。
        :type states: tuple[object, ...]
        :param static_inputs: 默认为 ``None``，使用已登记的张量。每个张量须与输入的
            dtype 和设备一致，元素数为 1 或与单步输入相同。
        :type static_inputs: Optional[tuple[torch.Tensor, ...]]
        :param kwargs: 保留的关键字参数。
        :type kwargs: object
        :return: 输出元组和末态元组。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises TypeError: 输入、状态、静态输入或核心函数的返回值含非张量。
        :raises ValueError: 张量个数、元素数、dtype 或设备不匹配。

        ----

        .. _FlexSN.single_step_functional_forward-en:

        * **English**

        Run one step from materialized states without recording traces.

        :param inputs: Input tensors for one step.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: State tensors matching the element count, dtype and device
            of one input step.
        :type states: tuple[object, ...]
        :param static_inputs: Use registered tensors when ``None`` (default). Each tensor must
            match the input dtype and device and contain either one element or
            as many elements as one input step.
        :type static_inputs: Optional[tuple[torch.Tensor, ...]]
        :param kwargs: Reserved keyword arguments.
        :type kwargs: object
        :return: Output tuple and final state tuple.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises TypeError: An input, state, static input or core result is not a tensor.
        :raises ValueError: Tensor counts, element counts, dtypes or devices do not match.
        """
        if static_inputs is None:
            static_inputs = self.static_inputs
        return self._core_step(inputs, states, tuple(static_inputs))

    def _torch_scan(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
        store_state_seqs: bool,
    ):
        output_steps = None
        state_steps = None
        for t in range(inputs[0].shape[0]):
            outputs, states = self._core_step(
                tuple(tensor[t] for tensor in inputs), states, static_inputs
            )
            if output_steps is None:
                output_steps = [[] for _ in outputs]
                state_steps = [[] for _ in states] if store_state_seqs else None
            for values, value in zip(output_steps, outputs, strict=True):
                values.append(value)
            if state_steps is not None:
                for values, value in zip(state_steps, states, strict=True):
                    values.append(value)
        outputs = tuple(torch.stack(values) for values in (output_steps or ()))
        state_seqs = (
            tuple(torch.stack(values) for values in state_steps)
            if state_steps is not None
            else None
        )
        return outputs, states, state_seqs

    def _expanded_static_inputs(
        self, reference: torch.Tensor, static_inputs: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        return tuple(
            tensor.expand_as(reference)
            if tensor.numel() == 1
            else tensor.reshape_as(reference)
            for tensor in static_inputs
        )

    def _wrapped_core(self, num_inputs: int, num_outputs: int):
        core = self.core
        num_states = self.num_states
        num_static = len(self._static_input_names)

        def wrapped(*args):
            inputs = args[:num_inputs]
            carried = args[num_inputs:]
            states = carried[:num_states]
            static_inputs = carried[num_states : num_states + num_static]
            returns = _as_tuple(core(*inputs, *states, *static_inputs))
            outputs = returns[:num_outputs]
            next_states = returns[num_outputs : num_outputs + num_states]
            # Keep static tensors differentiable as identity-carry states. AOT
            # removes tangent inputs for direct aliases.
            return (*outputs, *next_states, *(value * 1.0 for value in static_inputs))

        return wrapped

    def _hop_scan(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
        store_state_seqs: bool,
    ):
        from ..._ops.flexsn.hop import _eager_scan
        from .flexsn_hop import _hop_scan

        num_outputs = self._num_outputs
        flat_args = (*inputs, *states, *static_inputs)
        scan = _hop_scan if store_state_seqs else _eager_scan
        results = scan(
            self.core,
            len(inputs),
            self.num_states,
            num_outputs,
            len(static_inputs),
            store_state_seqs,
            *flat_args,
        )
        outputs = tuple(results[:num_outputs])
        state_results = tuple(results[num_outputs : num_outputs + self.num_states])
        if store_state_seqs:
            state_seqs = state_results
            states = tuple(sequence[-1].clone() for sequence in state_seqs)
        else:
            state_seqs = None
            states = state_results
        return outputs, states, state_seqs

    def _ensure_triton_runtime(
        self,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if device.type != "cuda":
            raise RuntimeError("FlexSN Triton lowering requires CUDA tensors.")
        if self._triton_handle is not None:
            if self._triton_runtime_dtype == dtype:
                return
            self._release_triton_runtime()
        if not torch.cuda.is_available():
            raise RuntimeError("FlexSN Triton lowering requires CUDA.")

        from ..._ops.flexsn.triton import (
            _attach_handle_finalizer,
            _register_kernel_handle,
        )
        from ..._ops.flexsn.kernel import _build_kernels
        from .flexsn_trace import _trace_core

        total_states = self.num_states + len(self._static_input_names)
        examples = tuple(
            torch.zeros(1, dtype=dtype, device=device)
            for _ in range(self._num_inputs + total_states)
        )
        wrapped = self._wrapped_core(self._num_inputs, self._num_outputs)
        graphs = _trace_core(wrapped, examples, self._num_outputs, total_states)
        kernels = _build_kernels(
            wrapped.__name__, self._num_inputs, total_states, self._num_outputs, *graphs
        )
        self._triton_handle = _register_kernel_handle(**kernels)
        self._triton_handle_finalizer = _attach_handle_finalizer(
            self, self._triton_handle
        )
        self._triton_runtime_dtype = dtype

    def _infer_output_arity(self) -> None:
        static_inputs = self.static_inputs
        dtype = static_inputs[0].dtype if static_inputs else torch.float32
        device = static_inputs[0].device if static_inputs else torch.device("cpu")
        reference = torch.zeros(1, dtype=dtype, device=device)
        try:
            returns = self.core(
                *(reference for _ in range(self._num_inputs + self.num_states)),
                *(reference for _ in static_inputs),
            )
        except Exception as error:
            raise RuntimeError(
                "FlexSN core must run with construction-time unit tensors to "
                "infer its output arity."
            ) from error
        returns = _as_tuple(returns)
        if len(returns) < self.num_states:
            raise ValueError(
                f"FlexSN core returned {len(returns)} tensors, fewer than "
                f"num_states={self.num_states}."
            )
        self._num_outputs = len(returns) - self.num_states
        self._split_returns(returns, reference)

    def _triton_scan(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
        store_state_seqs: bool,
        reference: torch.Tensor,
    ):
        from ..._ops.flexsn.triton import (
            flexsn_triton_inference,
            flexsn_triton_training,
        )

        num_outputs = self._num_outputs
        self._ensure_triton_runtime(reference.dtype, reference.device)
        expanded_static = self._expanded_static_inputs(reference, static_inputs)
        flat_args = [*inputs, *states, *expanded_static]
        use_training = torch.is_grad_enabled() and any(
            tensor.requires_grad for tensor in flat_args
        )
        op = flexsn_triton_training if use_training else flexsn_triton_inference
        results = op(self._triton_handle, flat_args, store_state_seqs)
        outputs = tuple(results[:num_outputs])
        state_results = tuple(results[num_outputs : num_outputs + self.num_states])
        if store_state_seqs:
            state_seqs = state_results
            states = tuple(sequence[-1].clone() for sequence in state_seqs)
        else:
            states = state_results
            state_seqs = None
        return outputs, states, state_seqs

    def _selection_ready(self, device: torch.device, dtype: torch.dtype) -> bool:
        capable = self._triton_capability.get((device, dtype))
        if capable is None:
            return False
        return not capable or (
            self._triton_handle is not None and self._triton_runtime_dtype == dtype
        )

    @torch.compiler.disable
    def _select_implementation(self, device: torch.device, dtype: torch.dtype) -> None:
        from ..._ops.triton_runtime import type_dict

        key = (device, dtype)
        if dtype not in type_dict:
            self._triton_capability[key] = False
            logger.info(
                "FlexSN selection device={} dtype={} implementation=hop "
                "reason=no Triton dtype mapping",
                device,
                dtype,
            )
            return
        if key in self._triton_capability:
            if self._triton_capability[key]:
                # Rebuild after deepcopy, pickling, `.to()` or another dtype.
                self._ensure_triton_runtime(dtype, device)
            return
        try:
            self._ensure_triton_runtime(dtype, device)
        except (
            ImportError,
            OSError,
            NotImplementedError,
            torch.fx.proxy.TraceError,
        ) as error:
            self._triton_capability[key] = False
            logger.info(
                "FlexSN selection device={} dtype={} implementation=hop reason={}",
                device,
                dtype,
                error,
            )
        else:
            self._triton_capability[key] = True
            logger.info(
                "FlexSN selection device={} dtype={} implementation=triton",
                device,
                dtype,
            )

    def _prepare_implementation(self, device: torch.device, dtype: torch.dtype) -> bool:
        if not _select_while_tracing(id(self), device, dtype):
            self._select_implementation(device, dtype)
        return self._triton_capability[(device, dtype)]

    def _multi_step(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[torch.Tensor, ...],
        static_inputs: tuple[torch.Tensor, ...],
        store_state_seqs: bool,
    ):
        reference = self._validate_operands(inputs, states, static_inputs, "m")
        if reference.device.type != "cuda":
            return self._torch_scan(inputs, states, static_inputs, store_state_seqs)
        if self._prepare_implementation(reference.device, reference.dtype):
            return self._triton_scan(
                inputs, states, static_inputs, store_state_seqs, reference
            )
        return self._hop_scan(inputs, states, static_inputs, store_state_seqs)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        *,
        static_inputs: Optional[tuple[torch.Tensor, ...]] = None,
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        r"""
        **API Language** - :ref:`中文 <FlexSN.multi_step_functional_forward-cn>` | :ref:`English <FlexSN.multi_step_functional_forward-en>`

        ----

        .. _FlexSN.multi_step_functional_forward-cn:

        * **中文**

        使用已物化的状态计算整个时间序列，不写入模块或记录轨迹。

        :param inputs: 第 0 维为时间维，长度相同且非空的输入序列。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: 与单步输入元素数、类型、设备一致的状态张量。
        :type states: tuple[object, ...]
        :param static_inputs: 默认为 ``None``，使用已登记的张量。每个张量须与输入的
            dtype 和设备一致，元素数为 1 或与单步输入相同。
        :type static_inputs: Optional[tuple[torch.Tensor, ...]]
        :param kwargs: 保留的关键字参数。
        :type kwargs: object
        :return: 输出元组和末态元组。
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises TypeError: 输入、状态、静态输入或核心函数的返回值含非张量。
        :raises ValueError: 张量个数、元素数、dtype 或设备不匹配，或时间维缺失、为空或长度不一致。

        ----

        .. _FlexSN.multi_step_functional_forward-en:

        * **English**

        Run a full sequence from materialized states without recording traces.

        :param inputs: Sequences with the same nonzero length on axis 0.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: State tensors matching the element count, dtype and device
            of one input step.
        :type states: tuple[object, ...]
        :param static_inputs: Use registered tensors when ``None`` (default). Each tensor must
            match the input dtype and device and contain either one element or
            as many elements as one input step.
        :type static_inputs: Optional[tuple[torch.Tensor, ...]]
        :param kwargs: Reserved keyword arguments.
        :type kwargs: object
        :return: Output tuple and final state tuple.
        :rtype: tuple[tuple[torch.Tensor, ...], tuple[object, ...]]
        :raises TypeError: An input, state, static input or core result is not a tensor.
        :raises ValueError: Tensor counts, element counts, dtypes or devices do not match,
            or a time dimension is missing, empty or differs in length.
        """
        if static_inputs is None:
            static_inputs = self.static_inputs
        outputs, states, _ = self._multi_step(
            inputs, states, tuple(static_inputs), False
        )
        return outputs, states

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        static_inputs = self.static_inputs
        if self.step_mode == "m" and inputs:
            if inputs[0].dim() == 0:
                raise ValueError("FlexSN multi-step inputs must have a time dimension.")
            if inputs[0].shape[0] == 0:
                raise ValueError("FlexSN does not support empty multi-step inputs.")
            if inputs[0].is_cuda:
                # Select before any computation: if torch.compile must break the
                # graph here, it resumes on the inputs, not on intermediate views.
                self._prepare_implementation(inputs[0].device, inputs[0].dtype)
        states = self.materialize_states(inputs, self.states, self.step_mode)
        if self.step_mode == "s":
            outputs, states = self.single_step_functional_forward(
                inputs, states, static_inputs=static_inputs
            )
            self.state_seqs = None
        else:
            outputs, states, self.state_seqs = self._multi_step(
                inputs, states, static_inputs, self.store_state_seqs
            )
        # Dynamo can defer property setters until after explicit memories are restored.
        self._set_states(states)
        return outputs[0] if len(outputs) == 1 else outputs

    def _release_triton_runtime(self) -> None:
        finalizer = self._triton_handle_finalizer
        if finalizer is not None and finalizer.alive:
            finalizer()
        self._triton_handle = None
        self._triton_handle_finalizer = None
        self._triton_runtime_dtype = None

    def _apply(self, fn):
        self._release_triton_runtime()
        self._triton_capability.clear()
        result = super()._apply(fn)
        return result

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for key, value in self.__dict__.items():
            if key in {
                "_triton_handle",
                "_triton_handle_finalizer",
                "_triton_runtime_dtype",
            }:
                continue
            result.__dict__[key] = copy.deepcopy(value, memo)
        result._triton_handle = None
        result._triton_handle_finalizer = None
        result._triton_runtime_dtype = None
        _SELECTION_OWNERS[id(result)] = result
        return result

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_triton_handle"] = None
        state["_triton_handle_finalizer"] = None
        state["_triton_runtime_dtype"] = None
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        _SELECTION_OWNERS[id(self)] = self

    def _replicate_for_data_parallel(self):
        replica = super()._replicate_for_data_parallel()
        _SELECTION_OWNERS[id(replica)] = replica
        return replica

    def extra_repr(self) -> str:
        core_name = getattr(self.core, "__name__", type(self.core).__name__)
        if isinstance(self.core, functools.partial):
            core_name = f"partial({getattr(self.core.func, '__name__', type(self.core.func).__name__)})"
        return (
            f"core={core_name}, num_states={self.num_states}, "
            f"num_static_inputs={len(self._static_input_names)}, "
            f"step_mode={self.step_mode!r}"
        )
