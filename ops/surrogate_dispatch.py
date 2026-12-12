import math

import torch

from spikingjelly.activation_based import surrogate
from spikingjelly.logger import logger

from .surrogate import _SURROGATE_IDS

try:
    import triton
    import triton.language as tl
except (ImportError, OSError) as e:
    from . import triton_missing as dummy

    logger.info("Optional Triton dependency unavailable: {}", e)
    triton = dummy.DummyImport()
    tl = dummy.DummyImport()


__all__ = [
    "sg_triton",
    "SG_TRITON_IDS",
    "resolve_sg_triton_id_and_alpha",
]

SG_TRITON_IDS: dict[type[surrogate.SurrogateFunctionBase], int] = {
    getattr(surrogate, name): index for name, index in _SURROGATE_IDS.items()
}


@triton.jit
def sg_triton(h, alpha, sg_triton_id: tl.constexpr):
    """Surrogate gradient g'(h) in Triton JIT.

    **API Language** - :ref:`中文 <sg_triton-cn>` | :ref:`English <sg_triton-en>`

    ----

    .. _sg_triton-cn:

    * **中文**

    sg triton 函数

    All transcendentals upcast to float32 to avoid fp16 precision issues.
    The result is cast back to the input dtype before returning.

    ----

    .. _sg_triton-en:

    * **English**

    Sg Triton function
    """
    alpha = tl.full([1], alpha, tl.float32)  # Runtime Python floats specialize as fp64.
    if sg_triton_id == 0:  # Sigmoid:  alpha * sigmoid(alpha*h) * (1 - sigmoid(alpha*h))
        sg = tl.sigmoid(h.to(tl.float32) * alpha)
        sg = alpha * sg * (1.0 - sg)

    elif sg_triton_id == 1:  # ATan:  alpha / (2 * (1 + (pi/2 * alpha * h)^2))
        sg = 3.141592653589793 * h * alpha / 2.0
        sg = alpha / 2.0 / tl.fma(sg, sg, 1.0)

    elif sg_triton_id == 2:  # PiecewiseQuadratic:  max(0, -alpha^2*|h| + alpha)
        sg = tl.maximum(0.0, alpha - alpha * alpha * tl.abs(h.to(tl.float32)))

    elif sg_triton_id == 3:  # PiecewiseExp:  alpha/2 * exp(-alpha * |h|)
        sg = alpha / 2.0 * tl.exp(-alpha * tl.abs(h.to(tl.float32)))

    elif sg_triton_id == 4:  # SoftSign:  1 / (2 * alpha * (1/alpha + |h|)^2)
        # Only (1/alpha + |h|) is squared; 2*alpha is a linear scale factor.
        # Previous: denom = 2α*(1/α+|h|), sg = 1/denom² → off by factor 2α.
        temp = 1.0 / alpha + tl.abs(h.to(tl.float32))
        sg = 1.0 / (2.0 * alpha * temp * temp)

    elif sg_triton_id == 5:  # SuperSpike:  alpha / (|h| + 1)^2
        denom = tl.abs(h.to(tl.float32)) + 1.0
        sg = alpha / (denom * denom)

    elif sg_triton_id == 6:  # Erf:  alpha/sqrt(pi) * exp(-(alpha*h)^2)
        # 1/sqrt(pi) ≈ 0.5641895835477563; use x*x, ** unsupported on tl tensors
        ha = h.to(tl.float32) * alpha
        sg = 0.5641895835477563 * alpha * tl.exp(-ha * ha)

    else:
        # Unknown id — zero gradient (safe fallback; resolve() catches this earlier)
        sg = tl.zeros_like(h)

    return sg.to(h.dtype)


def resolve_sg_triton_id_and_alpha(surrogate_function) -> tuple[int, float]:
    """Return (sg_triton_id, alpha) for a surrogate function.

    **API Language** - :ref:`中文 <resolve_sg_triton_id_and_alpha-cn>` | :ref:`English <resolve_sg_triton_id_and_alpha-en>`

    ----

    .. _resolve_sg_triton_id_and_alpha-cn:

    * **中文**

    resolve sg triton id and alpha 函数

    Raises NotImplementedError for unsupported surrogate types.

    ----

    .. _resolve_sg_triton_id_and_alpha-en:

    * **English**

    Resolve Sg Triton Id And Alpha function
    """
    sg_type = type(surrogate_function)
    # Exact classes only: a subclass may redefine the gradient of its parent.
    sg_triton_id = SG_TRITON_IDS.get(sg_type)

    if sg_triton_id is None:
        supported_names = tuple(t.__name__ for t in SG_TRITON_IDS)
        raise NotImplementedError(
            f"Triton precision kernels only support surrogate functions "
            f"{supported_names}, but got {sg_type.__name__}. "
            "Use the automatic neuron path for other surrogate functions."
        )

    if not hasattr(surrogate_function, "alpha"):
        raise TypeError(
            "Triton precision kernels require surrogate_function.alpha, but got "
            f"{sg_type.__name__} without 'alpha'."
        )

    alpha = surrogate_function.alpha
    if isinstance(alpha, torch.Tensor):
        if alpha.numel() != 1:
            raise TypeError(
                "surrogate_function.alpha must be a scalar for Triton backend, "
                f"but got tensor with shape={tuple(alpha.shape)}."
            )
        alpha = alpha.item()

    if not isinstance(alpha, (int, float)):
        raise TypeError(
            "surrogate_function.alpha must be a real scalar for Triton backend, "
            f"but got {type(alpha).__name__}."
        )

    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    return sg_triton_id, alpha
