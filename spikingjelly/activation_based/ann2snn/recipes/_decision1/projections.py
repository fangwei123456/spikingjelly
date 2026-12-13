"""Frozen channel-current event encoders and compensated projections."""

import torch
from spikingjelly.activation_based.neuron import STBIFNode
from ..._rotation import hadamard4096

LINEAR_PROJECTIONS = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")


def event_values_equal(actual, expected):
    # A scalar tensor lets related event checks share one host synchronization.
    if actual.shape != expected.shape or actual.device != expected.device:
        return torch.zeros((), device=actual.device, dtype=torch.bool)
    return (actual == expected).all()


class ScaledSTBIFNode(torch.nn.Module):
    """400M channel-snn-32 normalization around the official scalar kernel."""

    def __init__(self, scale, pos_max, neg_min, rounding_phase=0.5):
        super().__init__()
        if not 0 < rounding_phase < 1:
            raise ValueError("Rounding phase must be in(0,1)")
        self.rounding_phase = float(rounding_phase)
        self.register_buffer("q_threshold", scale.detach().clone().float())
        self.unit = STBIFNode(
            1.0, level=pos_max - neg_min + 1, pos_max=pos_max, neg_min=neg_min
        )
        self.cur_output = None

    def forward(self, current):
        normalized = current / self.q_threshold
        if self.rounding_phase != 0.5 and self.unit.q is None:
            normalized = normalized + (self.rounding_phase - 0.5)
        self.cur_output = self.unit.single_step_forward(normalized)
        return self.cur_output * self.q_threshold

    def reset(self):
        self.unit.reset()
        self.cur_output = None

    @property
    def q(self):
        return self.unit.q

    @property
    def acc_q(self):
        return self.unit.acc_q


def quantize(value, scale, low=-16, high=15, rounding_phase=0.5):
    return torch.floor(value.float() / scale + rounding_phase).clamp(low, high) * scale


class QuantizedLinear(torch.nn.Module):
    def __init__(self, linear, scale):
        super().__init__()
        if not isinstance(linear, torch.nn.Linear) or linear.bias is not None:
            raise ValueError("Expected a bias-free native attention Linear")
        scale = torch.as_tensor(scale, device=linear.weight.device, dtype=torch.float32)
        if (
            scale.shape != (linear.in_features,)
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError("Expected positive per-input-channel attention scale")
        self.linear = linear
        self.register_buffer("scale_input", scale.clone())

    def forward(self, current):
        return self.linear(
            quantize(current, self.scale_input).to(self.linear.weight.dtype)
        )


class PulseLinear(QuantizedLinear):
    node_roles = ("input",)
    state_children = ()
    state_names = ("previous_input", "output_accumulator")

    def __init__(self, linear, scale):
        super().__init__(linear, scale)
        self.nodes = torch.nn.ModuleList(
            [ScaledSTBIFNode(self.scale_input, 15, -16)]
        ).to(linear.weight.device)
        self.reset()

    def reset(self):
        for node in self.nodes:
            node.reset()
        for name in self.state_names:
            setattr(self, name, None)

    @torch.no_grad()
    def forward(self, current):
        if self.training or current.ndim != 3:
            raise ValueError("Expected eval [batch,tokens,hidden] attention input")
        dtype = current.dtype
        current = current.float()
        delta = (
            current if self.previous_input is None else current - self.previous_input
        )
        self.previous_input = current
        spikes = self.nodes[0](delta).to(self.linear.weight.dtype)
        projected = self.linear(spikes).float()
        self.output_accumulator = (
            projected
            if self.output_accumulator is None
            else self.output_accumulator + projected
        )
        return self.output_accumulator.to(dtype)


def compensated_linear(original, weight, diagonal):
    if (
        original.bias is not None
        or weight.shape != original.weight.shape
        or weight.dtype != original.weight.dtype
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Frozen compensated weight must match bias-free native Linear")
    d = torch.as_tensor(diagonal, device=weight.device, dtype=torch.float32)
    if (
        d.shape != (original.in_features,)
        or not torch.isfinite(d).all()
        or not (d > 0).all()
    ):
        raise ValueError("Positive frozen input diagonal required")
    linear = torch.nn.Linear(
        original.in_features,
        original.out_features,
        bias=False,
        device="meta",
        dtype=weight.dtype,
    )
    linear.weight = torch.nn.Parameter(weight, requires_grad=False)
    return linear, d


class SmoothQuantLinear(QuantizedLinear):
    def __init__(
        self, original, weight, scale, diagonal, quantized=True, hadamard=False
    ):
        linear, d = compensated_linear(original, weight, diagonal)
        if hadamard and original.in_features != 4096:
            raise ValueError("Hadamard SQ requires4096 input coordinates")
        super().__init__(linear, scale)
        if not (self.scale_input == self.scale_input[0]).all():
            raise ValueError("SQ port requires one scalar threshold")
        self.register_buffer("diagonal", d.clone())
        self.quantized = quantized
        self.hadamard = hadamard

    def forward(self, current):
        scaled = (
            hadamard4096(current) if self.hadamard else current.float()
        ) / self.diagonal
        value = quantize(scaled, self.scale_input) if self.quantized else scaled
        return self.linear(value.to(self.linear.weight.dtype)).to(current.dtype)


class SmoothQuantPulseLinear(PulseLinear):
    def __init__(self, original, weight, scale, diagonal, hadamard=False):
        linear, d = compensated_linear(original, weight, diagonal)
        if hadamard and original.in_features != 4096:
            raise ValueError("Hadamard SQ requires4096 input coordinates")
        super().__init__(linear, scale)
        if not (self.scale_input == self.scale_input[0]).all():
            raise ValueError("SQ pulse port requires one scalar threshold")
        self.register_buffer("diagonal", d.clone())
        self.hadamard = hadamard

    def forward(self, current):
        dtype = current.dtype
        scaled = (
            hadamard4096(current) if self.hadamard else current.float()
        ) / self.diagonal
        return super().forward(scaled).to(dtype)
