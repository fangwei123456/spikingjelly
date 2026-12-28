import torch
import torch.nn as nn

from .. import base, functional

__all__ = ["STBIFNode"]


def _as_scalar_tensor(value) -> torch.Tensor:
    tensor = value if torch.is_tensor(value) else torch.tensor(value)
    return tensor.detach().clone()


class STBIFNode(base.MemoryModule):
    def __init__(
        self,
        q_threshold,
        level: int,
        sym: bool = False,
        pos_max=None,
        neg_min=None,
        step_mode: str = "s",
    ) -> None:
        r"""
        **API Language** - :ref:`中文 <STBIFNode.__init__-cn>` | :ref:`English <STBIFNode.__init__-en>`

        ----

        .. _STBIFNode.__init__-cn:

        * **中文**

        SpikeZIP QANN-to-SNN 转换使用的 signed ternary BIF 神经元。它从
        QANN quantizer 的尺度 ``q_threshold`` 和量化边界构造状态动力学。
        每步返回 ``-q_threshold``、``0`` 或 ``q_threshold``，因此通常不是二值
        ``0/1`` spike。仅保留 ``q`` 和 ``acc_q`` 两个跨步状态；``reset()``
        清空它们，下一次输入时重新初始化；改变输入形状前须调用 ``reset()``，
        否则抛出 ``ValueError``。``acc_q`` 记录已累计释放的量化整数，
        并被限制在
        ``[neg_min, pos_max]`` 内；``q`` 是量化残差，初始化为 ``0.5`` 以对应
        round-to-nearest 的量化偏置。

        该神经元仅用于推理阶段的 QANN-to-SNN 转换结果执行，不支持训练：
        构造参数会复制并与计算图分离。前向输入、状态或 buffer 需要梯度时会
        抛出异常；Torch、Triton 和原生 CUDA 路径均没有实现 backward。

        :param q_threshold: QANN quantizer scale。
        :type q_threshold: float or torch.Tensor
        :param level: 量化级数。
        :type level: int
        :param sym: 是否使用有符号对称量化边界。
        :type sym: bool
        :param pos_max: 正向累计量化上界。为 ``None`` 时由 ``level`` 和
            ``sym`` 推断。
        :type pos_max: float or torch.Tensor or None
        :param neg_min: 负向累计量化下界。为 ``None`` 时由 ``level`` 和
            ``sym`` 推断。
        :type neg_min: float or torch.Tensor or None
        :param step_mode: 步进模式，``"s"`` 或 ``"m"``。
        :type step_mode: str

        ----

        .. _STBIFNode.__init__-en:

        * **English**

        Signed ternary BIF neuron used by SpikeZIP QANN-to-SNN conversion. It
        builds its state dynamics from the QANN quantizer scale
        ``q_threshold`` and quantization bounds. Each step returns
        ``-q_threshold``, ``0`` or ``q_threshold``, so it is generally not a binary
        ``0/1`` spike. Only ``q`` and ``acc_q`` persist across steps; ``reset()``
        clears both, and the next input initializes them again. Call
        ``reset()`` before changing the input shape; otherwise ``ValueError``
        is raised. ``acc_q`` stores
        the accumulated released quantized integer and
        is clamped by the effective ``[neg_min, pos_max]`` bounds. ``q`` is the
        quantized residual and starts from ``0.5`` to match round-to-nearest
        quantization.

        This neuron is intended only for executing QANN-to-SNN conversion results
        during inference and does not support training. Constructor parameters
        are copied and detached. Forward inputs, states or buffers requiring
        gradients raise an error. Torch, Triton and native CUDA paths do not
        implement backward.

        :param q_threshold: QANN quantizer scale.
        :type q_threshold: float or torch.Tensor
        :param level: Number of quantization levels.
        :type level: int
        :param sym: Whether to use signed symmetric quantization bounds.
        :type sym: bool
        :param pos_max: Positive accumulated quantization bound. If ``None``,
            it is inferred from ``level`` and ``sym``.
        :type pos_max: float or torch.Tensor or None
        :param neg_min: Negative accumulated quantization bound. If ``None``,
            it is inferred from ``level`` and ``sym``.
        :type neg_min: float or torch.Tensor or None
        :param step_mode: Step mode, ``"s"`` or ``"m"``.
        :type step_mode: str
        """
        super().__init__()
        self.level = int(level)
        if isinstance(level, bool) or self.level < 2:
            raise ValueError("SpikeZIP quantizer level must be >= 2.")
        self.sym = bool(sym)
        self.register_buffer("q_threshold", _as_scalar_tensor(q_threshold).float())
        self.register_buffer(
            "pos_max",
            _as_scalar_tensor(
                (self.level // 2 - 1 if self.sym else self.level - 1)
                if pos_max is None
                else pos_max
            ).float(),
        )
        self.register_buffer(
            "neg_min",
            _as_scalar_tensor(
                (-self.level // 2 if self.sym else 0) if neg_min is None else neg_min
            ).float(),
        )
        self.step_mode = step_mode
        self.register_memory("q", None)
        self.register_memory("acc_q", None)

    @classmethod
    def from_quantizer(cls, quantizer: nn.Module) -> "STBIFNode":
        scale = quantizer.s
        sym = bool(quantizer.sym)
        pos_max = quantizer.pos_max
        neg_min = quantizer.neg_min
        default_level = (
            int(_as_scalar_tensor(pos_max).item())
            - int(_as_scalar_tensor(neg_min).item())
            + 1
        )
        level = int(getattr(quantizer, "level", default_level))
        return cls(scale, level=level, sym=sym, pos_max=pos_max, neg_min=neg_min)

    def materialize_states(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        step_mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""
        **API Language** - :ref:`中文 <STBIFNode.materialize_states-cn>` | :ref:`English <STBIFNode.materialize_states-en>`

        ----

        .. _STBIFNode.materialize_states-cn:

        * **中文**

        用单步输入准备两个显式状态，不修改模块。两个状态都为 ``None`` 时，
        将残差 ``q`` 初始化为 0.5，将累计净脉冲数 ``acc_q`` 初始化为 0。

        :param inputs: 单个张量的元组，形状为 ``[N, *]`` 或非空的 ``[T, N, *]``。
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(q, acc_q)``，两个状态都为 ``None`` 或均为与单步输入同形的张量。
        :type states: tuple[object, ...]
        :param step_mode: ``"s"`` 使用单步输入，``"m"`` 使用第一步输入。
        :type step_mode: str
        :return: 与输入 dtype 和设备相同的 ``(q, acc_q)``。
        :rtype: tuple[torch.Tensor, torch.Tensor]
        :raises TypeError: 两个状态既非同时为 ``None``，也非同时为张量。
        :raises ValueError: 状态数量不是两个，或 ``q`` 与单步输入形状不同。

        ----

        .. _STBIFNode.materialize_states-en:

        * **English**

        Prepare both explicit states without changing the module. If both are
        ``None``, initialize the residual ``q`` to 0.5 and the accumulated net
        spike count ``acc_q`` to zero.

        :param inputs: One tensor of shape ``[N, *]`` or nonempty ``[T, N, *]``.
        :type inputs: tuple[torch.Tensor, ...]
        :param states: ``(q, acc_q)``, both ``None`` or two tensors matching
            the shape of a single input step.
        :type states: tuple[object, ...]
        :param step_mode: ``"s"`` uses one step and ``"m"`` uses the first step.
        :type step_mode: str
        :return: ``(q, acc_q)`` on the input device with the input dtype.
        :rtype: tuple[torch.Tensor, torch.Tensor]
        :raises TypeError: The states are neither both ``None`` nor both tensors.
        :raises ValueError: The pair has the wrong length or the shape of ``q``
            differs from a single input step.
        """
        x = inputs[0] if step_mode == "s" else inputs[0][0]
        q, acc_q = states
        if q is None and acc_q is None:
            q = torch.full_like(x, 0.5)
            acc_q = torch.zeros_like(x)
        elif not isinstance(q, torch.Tensor) or not isinstance(acc_q, torch.Tensor):
            raise TypeError("ST-BIF q and acc_q must both be tensors or both be None.")
        elif q.shape != x.shape:
            raise ValueError(
                f"{type(self).__name__} state shape {tuple(q.shape)} does not "
                f"match input {tuple(x.shape)}; call reset_net(node) before "
                "changing input shape, or supply matching explicit states."
            )
        else:
            q = q.to(x)
            acc_q = acc_q.to(x)
        return q, acc_q

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x = inputs[0]
        q, acc_q = states
        out, q, acc_q = functional.stbif_step(
            x,
            q,
            acc_q,
            self.q_threshold,
            self.pos_max,
            self.neg_min,
        )
        return (out,), (q, acc_q)

    def multi_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        x_seq = inputs[0]
        q, acc_q = states
        out_seq, q, acc_q = functional.stbif_multi_step(
            x_seq,
            q,
            acc_q,
            self.q_threshold,
            self.pos_max,
            self.neg_min,
        )
        return (out_seq,), (q, acc_q)

    @property
    def accumulated(self) -> torch.Tensor:
        if self.acc_q is None:
            raise RuntimeError("STBIFNode has no accumulated state before forward.")
        return self.acc_q * self.q_threshold.to(dtype=self.acc_q.dtype)
