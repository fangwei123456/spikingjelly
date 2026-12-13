"""Shared-input DeltaNet events, including prefix memory and gated normalization."""

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5GatedDeltaNet,
    apply_mask_to_padding_states,
    l2norm,
    torch_chunk_gated_delta_rule,
)

from .projections import LINEAR_PROJECTIONS
from ..._rotation import hadamard4096, head_hadamard
from .projections import SmoothQuantLinear, SmoothQuantPulseLinear
from .memory import DeltaEventMemory, _mul_delta
from .projections import ScaledSTBIFNode, event_values_equal, quantize


class DeltaAttentionEvents(torch.nn.Module):
    ablations = (
        "gates",
        "alpha",
        "beta",
        "gates_only",
        "innovation",
        "memory",
        "gated_norm",
        "qk",
        "value_decode",
        "arithmetic",
    )
    ports = ("conv", "silu")
    memory_product_roles = {
        "decay": ("previous_memory", "alpha"),
        "read": ("key", "decay"),
        "innovation": ("residual", "beta"),
        "write": ("key", "innovation"),
        "output": ("query", "memory"),
    }
    node_roles = (
        "input",
        "conv_input",
        "silu_output",
        "query",
        "key",
        "alpha",
        "beta",
        "norm",
        "z",
        "output",
    )
    state_children = ("memory",)
    state_names = tuple("previous_" + role for role in node_roles) + (
        "qkv_current",
        "z_current",
        "b_current",
        "a_current",
        "conv_current",
        "gated_current",
        "output_current",
        "valid",
    )

    def __init__(
        self,
        attention,
        projections,
        scales,
        kind,
        ablation=None,
        qk_basis="native",
        event_groups=None,
    ):
        super().__init__()
        if (
            not isinstance(attention, Qwen3_5GatedDeltaNet)
            or attention.activation != "silu"
        ):
            raise ValueError("Expected the frozen Qwen3.5 SiLU DeltaNet")
        if kind not in ("snn", "snn-ann-control", "static", "ann-control"):
            raise ValueError("Expected a fixed DeltaNet event condition")
        if qk_basis not in ("native", "hadamard"):
            raise ValueError("Expected native or hadamard Delta Q/K basis")
        self.qk_basis = qk_basis
        signs = None
        if qk_basis == "hadamard":
            width = attention.head_k_dim
            if width == 0 or width & (width - 1):
                raise ValueError("Hadamard Delta keys require a power-of-two width")
            signs = torch.as_tensor(
                scales["qk_signs"],
                device=attention.conv1d.weight.device,
                dtype=torch.float32,
            )
            if (
                signs.shape != (attention.num_k_heads, width)
                or not ((signs == -1) | (signs == 1)).all()
            ):
                raise ValueError(
                    "Frozen Delta Q/K signs must match native heads/features"
                )
            signs = signs.clone()
        elif "qk_signs" in scales:
            raise ValueError("Native Delta basis cannot consume rotated scales")
        self.register_buffer("qk_signs", signs)
        if ablation not in (None, *self.ablations) or (
            ablation is not None and kind in ("snn-ann-control", "ann-control")
        ):
            raise ValueError("Expected a registered Delta attribution condition")
        selected = {
            "conv",
            "silu",
            "qk",
            "alpha",
            "beta",
            "memory",
            "innovation",
            "residual_only",
            "innovation_only",
            "norm_z",
            "value_event",
        }
        if event_groups is not None and (
            ablation is not None
            or kind not in ("snn", "static")
            or not isinstance(event_groups, (list, tuple))
            or any(not isinstance(group, str) for group in event_groups)
            or len(set(event_groups)) != len(event_groups)
            or set(event_groups) - selected
            or ("value_event" in event_groups and "silu" not in event_groups)
            or (
                "innovation" in event_groups
                and any(g in event_groups for g in ("residual_only", "innovation_only"))
            )
        ):
            raise ValueError("Invalid selected Delta internal event groups")
        cls = SmoothQuantPulseLinear if kind.startswith("snn") else SmoothQuantLinear
        if set(projections) != set(LINEAR_PROJECTIONS) or not all(
            isinstance(projection, cls) for projection in projections.values()
        ):
            raise ValueError("All five frozen HSQ projection assets required")
        shared = projections["in_proj_qkv"]
        for name in LINEAR_PROJECTIONS[1:-1]:
            projection = projections[name]
            if (
                shared.hadamard != projection.hadamard
                or not torch.equal(shared.diagonal, projection.diagonal)
                or not torch.equal(shared.scale_input, projection.scale_input)
            ):
                raise ValueError("QKV/z/b/a must share one frozen input encoder")
        if not kind.startswith("snn") and not all(
            p.quantized for p in projections.values()
        ):
            raise ValueError(
                "New-port controls retain the frozen HSQ projection quantization"
            )
        conv = attention.conv1d
        if (
            conv.bias is not None
            or conv.groups != conv.in_channels
            or conv.out_channels != conv.in_channels
            or conv.stride != (1,)
            or conv.dilation != (1,)
            or conv.padding != (conv.kernel_size[0] - 1,)
        ):
            raise ValueError("Expected bias-free depthwise causal convolution")
        for name, projection in projections.items():
            setattr(self, name, projection.linear)
        for name in (
            "conv1d",
            "norm",
            "A_log",
            "dt_bias",
            "hidden_size",
            "num_v_heads",
            "num_k_heads",
            "head_k_dim",
            "head_v_dim",
            "key_dim",
            "value_dim",
            "layer_idx",
        ):
            setattr(self, name, getattr(attention, name))
        if self.num_v_heads % self.num_k_heads:
            raise ValueError("Native key heads must divide value heads")
        self.kind, self.ablation = kind, ablation
        self.event_groups = None if event_groups is None else tuple(event_groups)
        if not self.value_is_event:
            self.state_names = self.state_names + ("previous_value",)
        self.product_observer = None
        out = projections["out_proj"]
        self.input_hadamard, self.output_hadamard = shared.hadamard, out.hadamard
        self.register_buffer("input_diagonal", shared.diagonal.clone())
        self.register_buffer("output_diagonal", out.diagonal.clone())
        geometry = {
            "conv_input": (conv.in_channels,),
            "silu_output": (conv.in_channels,),
            "query": (self.num_k_heads, self.head_k_dim),
            "key": (self.num_k_heads, self.head_k_dim),
            "norm": (self.num_v_heads, self.head_v_dim),
            "z": (self.num_v_heads, self.head_v_dim),
        }
        nodes = []
        for role in self.node_roles:
            if role in ("input", "output"):
                scale = shared.scale_input if role == "input" else out.scale_input
            elif role in ("alpha", "beta"):
                scale = torch.tensor(1 / 31, device=conv.weight.device)
            else:
                scale = torch.as_tensor(
                    scales[role], device=conv.weight.device, dtype=torch.float32
                )
                if scale.shape != geometry[role]:
                    raise ValueError(f"Invalid per-coordinate Delta {role} scales")
            if not torch.isfinite(scale).all() or not (scale > 0).all():
                raise ValueError(f"Positive finite frozen scales required for {role}")
            unsigned = role in ("alpha", "beta")
            nodes.append(
                ScaledSTBIFNode(scale, 31 if unsigned else 15, 0 if unsigned else -16)
            )
        self.nodes = torch.nn.ModuleList(nodes).to(conv.weight.device)
        memory_ablation = "arithmetic" if ablation == "gates_only" else ablation
        memory_roles = (
            None
            if self.event_groups is None
            else tuple(
                role
                for group, roles in (
                    ("memory", ("decay", "memory")),
                    ("innovation", ("residual", "innovation")),
                    ("residual_only", ("residual",)),
                    ("innovation_only", ("innovation",)),
                )
                if group in self.event_groups
                for role in roles
            )
        )
        self.memory = DeltaEventMemory(
            torch.as_tensor(scales["memory"], device=conv.weight.device),
            scales["residual"],
            scales["innovation"],
            memory_ablation
            if memory_ablation in ("memory", "innovation", "arithmetic")
            else None,
            encoded_roles=memory_roles,
        ).eval()
        if self.memory.memory_scale.shape != (
            self.num_v_heads,
            self.head_k_dim,
            self.head_v_dim,
        ):
            raise ValueError("Delta memory scales disagree with native head geometry")
        self.reset()

    def reset(self):
        for node in self.nodes:
            node.reset()
        self.memory.reset()
        for name in self.state_names:
            setattr(self, name, None)

    @property
    def active_node_roles(self):
        if self.event_groups is not None:
            groups = {
                "conv_input": "conv",
                "silu_output": "silu",
                "query": "qk",
                "key": "qk",
                "alpha": "alpha",
                "beta": "beta",
                "norm": "norm_z",
                "z": "norm_z",
            }
            return tuple(
                role
                for role in self.node_roles
                if role in ("input", "output") or groups[role] in self.event_groups
            )
        if self.kind in ("snn-ann-control", "ann-control"):
            return ("input", "conv_input", "silu_output", "output")
        removed = {
            "gates": ("alpha", "beta"),
            "alpha": ("alpha",),
            "beta": ("beta",),
            "gates_only": ("query", "key", "norm", "z"),
            "qk": ("query", "key"),
            "gated_norm": ("norm", "z"),
            "arithmetic": ("query", "key", "alpha", "beta", "norm", "z"),
        }.get(self.ablation, ())
        return tuple(role for role in self.node_roles if role not in removed)

    @property
    def value_is_event(self):
        return (
            "value_event" in self.event_groups
            if self.event_groups is not None
            else self.ablation not in ("value_decode", "arithmetic", "gates_only")
        )

    @property
    def memory_event_sides(self):
        if self.kind in ("snn-ann-control", "ann-control"):
            return {}
        return {
            name: tuple(
                role
                if (
                    ("memory" if role == "previous_memory" else role)
                    in self.memory.encoded_roles
                    or role in self.active_node_roles
                )
                else None
                for role in pair
            )
            for name, pair in self.memory_product_roles.items()
        }

    @property
    def gated_norm_is_event_product(self):
        return self.kind not in (
            "snn-ann-control",
            "ann-control",
        ) and (
            ("norm_z" in self.event_groups)
            if self.event_groups is not None
            else self.ablation not in ("gated_norm", "arithmetic", "gates_only")
        )

    def check_product(self, name, left, right, dleft, dright):
        if name != "gated_norm" or not self.gated_norm_is_event_product:
            raise ValueError("Unknown Delta outer event product")
        for value, event, role in ((left, dleft, "norm"), (right, dright, "z")):
            node = self.nodes[self.node_roles.index(role)]
            error = "Delta gated-norm operand differs from its physical port"
            if value.dtype != torch.float32 or event.dtype != torch.float32:
                raise ValueError(error)
            if not (
                event_values_equal(value, node.acc_q * node.q_threshold)
                & event_values_equal(event, node.cur_output * node.q_threshold)
            ):
                raise ValueError(error)

    def check_memory_inputs(self, currents, events):
        groups = self.num_v_heads // self.num_k_heads
        for value, event, role in zip(
            currents, events, ("query", "key", "value", "alpha", "beta"), strict=True
        ):
            node = self.nodes[
                self.node_roles.index("silu_output" if role == "value" else role)
            ]
            if (role == "value" and not self.value_is_event) or (
                role != "value" and role not in self.active_node_roles
            ):
                expected = getattr(self, "previous_" + role)
                if role in ("query", "key"):
                    expected = expected.repeat_interleave(groups, 2)
                if value.dtype != torch.float32 or event.dtype != torch.float32:
                    raise ValueError("Invalid declared continuous Delta parent input")
                if not (
                    torch.isfinite(event).all() & event_values_equal(value, expected)
                ):
                    raise ValueError("Invalid declared continuous Delta parent input")
                continue
            if role == "value":
                scale = node.q_threshold.to(self.conv1d.weight.dtype).float()[
                    2 * self.key_dim :
                ]
                decoded = (node.acc_q[..., 2 * self.key_dim :] * scale).reshape_as(
                    value
                )
                emitted = (node.cur_output[..., 2 * self.key_dim :] * scale).reshape_as(
                    event
                )
            else:
                decoded, emitted = (
                    node.acc_q * node.q_threshold,
                    node.cur_output * node.q_threshold,
                )
                if role in ("query", "key"):
                    decoded, emitted = (
                        decoded.repeat_interleave(groups, 2),
                        emitted.repeat_interleave(groups, 2),
                    )
            error = "Delta memory input differs from its physical parent port"
            if value.dtype != torch.float32 or event.dtype != torch.float32:
                raise ValueError(error)
            if not (
                event_values_equal(value, decoded) & event_values_equal(event, emitted)
            ):
                raise ValueError(error)

    def check_memory_product(self, name, position, left, right, dleft, dright):
        for value, event, role in zip(
            (left, right), (dleft, dright), self.memory_product_roles[name], strict=True
        ):
            if role in ("query", "key", "alpha", "beta"):
                node = self.nodes[self.node_roles.index(role)]
                expected = (
                    node.acc_q[:, position] * node.q_threshold
                    if role in self.active_node_roles
                    else getattr(self, "previous_" + role)[:, position]
                )
                scale = node.q_threshold
                if role in ("query", "key"):
                    expected = expected.repeat_interleave(
                        self.num_v_heads // self.num_k_heads, 1
                    )
                    scale = scale.repeat_interleave(
                        self.num_v_heads // self.num_k_heads, 0
                    )
                    expected = (
                        expected[..., None, :]
                        if name in ("read", "output")
                        else expected[..., :, None]
                    )
                    scale = (
                        scale[None, :, None, :]
                        if name in ("read", "output")
                        else scale[None, :, :, None]
                    )
                elif name == "decay":
                    expected = expected[..., None]
            else:
                memory_role = "memory" if role == "previous_memory" else role
                scale = self.memory.port_scale(memory_role)
                index = position - 1 if role == "previous_memory" else position
                expected = (
                    self.memory.decoded(memory_role, index)
                    if index >= 0
                    else torch.zeros_like(value)
                )
                if name == "write":
                    expected, scale = expected[..., None, :], scale[None, :, None, :]
            error = "Delta memory product operand is not its physical event/state"
            if value.dtype != torch.float32 or event.dtype != torch.float32:
                raise ValueError(error)
            valid = (
                torch.isfinite(value).all()
                & torch.isfinite(event).all()
                & event_values_equal(value, expected)
            )
            if (
                role in self.active_node_roles
                or ("memory" if role == "previous_memory" else role)
                in self.memory.encoded_roles
            ):
                valid = (
                    valid & ((event == 0) | (event == scale) | (event == -scale)).all()
                )
            if not valid:
                raise ValueError(error)

    def _metadata(self, value, mask):
        batch, length = value.shape[:2]
        if batch == 0 or length == 0:
            raise ValueError("Nonempty Delta request required")
        if mask is None:
            valid = torch.ones(batch, length, device=value.device, dtype=torch.bool)
        else:
            if (
                mask.shape != (batch, length)
                or mask.device != value.device
                or not ((mask == 0) | (mask == 1)).all()
            ):
                raise ValueError(
                    "Expected static binary [batch,tokens] padding metadata"
                )
            valid = mask.bool()
        if self.kind.startswith("snn"):
            if self.valid is not None and not torch.equal(self.valid, valid):
                raise ValueError(
                    "Reset Delta event state before changing request geometry or mask"
                )
            if self.valid is None:
                self.valid = valid.clone()
        return valid

    def _encode_target(self, target, role):
        if target.dtype != torch.float32 or not torch.isfinite(target).all():
            raise ValueError(f"Finite FP32 Delta {role} target required")
        previous = getattr(self, "previous_" + role)
        delta = target if previous is None else target - previous
        setattr(self, "previous_" + role, target)
        if role not in self.active_node_roles:
            return target, delta
        node = self.nodes[self.node_roles.index(role)]
        node(delta)
        return node.acc_q * node.q_threshold, node.cur_output * node.q_threshold

    def _static_target(self, target, role):
        if role not in self.active_node_roles:
            return target
        unsigned = role in ("alpha", "beta")
        return quantize(
            target,
            self.nodes[self.node_roles.index(role)].q_threshold,
            0 if unsigned else -16,
            31 if unsigned else 15,
        )

    def _convolution_target(self, mixed):
        dtype = self.conv1d.weight.dtype
        if self.kind.startswith("snn"):
            if self.event_groups is None or "conv" in self.event_groups:
                _, event = self._encode_target(mixed.float(), "conv_input")
                current = self.conv1d(event.to(dtype).transpose(1, 2))[
                    ..., : mixed.shape[1]
                ].float()
                self.conv_current = (
                    current
                    if self.conv_current is None
                    else self.conv_current + current
                )
                current = self.conv_current
            else:
                current = self.conv1d(mixed.transpose(1, 2))[
                    ..., : mixed.shape[1]
                ].float()
            target = F.silu(current.to(dtype)).transpose(1, 2).float()
            if self.event_groups is None or "silu" in self.event_groups:
                self._encode_target(target, "silu_output")
                node = self.nodes[self.node_roles.index("silu_output")]
                # Reuse P1's physical V events; no second V encoder or rounded-state differences.
                scale = node.q_threshold.to(dtype).float()
                decoded, emitted = node.acc_q * scale, node.cur_output * scale
            else:
                decoded, emitted = target.to(dtype).float(), None
        else:
            mixed = self._static_target(mixed.float(), "conv_input").to(dtype)
            current = self.conv1d(mixed.transpose(1, 2))[..., : mixed.shape[1]]
            target = F.silu(current.to(dtype)).transpose(1, 2).float()
            decoded = self._static_target(target, "silu_output")
            if self.event_groups is not None and not self.value_is_event:
                return (
                    decoded.to(dtype),
                    decoded.to(dtype)
                    .float()[..., 2 * self.key_dim :]
                    .reshape(*mixed.shape[:2], self.num_v_heads, self.head_v_dim),
                    None,
                )
            count = (decoded / self.nodes[2].q_threshold).round()
            physical = count * self.nodes[2].q_threshold.to(dtype).float()
            return (
                decoded.to(dtype),
                physical[..., 2 * self.key_dim :].reshape(
                    *mixed.shape[:2], self.num_v_heads, self.head_v_dim
                ),
                None,
            )
        value = decoded[..., 2 * self.key_dim :].reshape(
            *mixed.shape[:2], self.num_v_heads, self.head_v_dim
        )
        event = (
            None
            if emitted is None
            else emitted[..., 2 * self.key_dim :].reshape_as(value)
        )
        return decoded.to(dtype), value, event

    def _raw_targets(self, mixed, b, a):
        batch, length = mixed.shape[:2]
        query, key, value = torch.split(
            mixed, [self.key_dim, self.key_dim, self.value_dim], -1
        )
        query = query.reshape(batch, length, self.num_k_heads, self.head_k_dim)
        key = key.reshape_as(query)
        value = value.reshape(batch, length, self.num_v_heads, self.head_v_dim)
        beta = b.sigmoid().float()[..., None]
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        return query, key, value, beta, g

    def _qk_targets(self, query, key):
        # Normalize shared native heads, then encode before read-only GQA expansion.
        query, key = l2norm(query.float()) / self.head_k_dim**0.5, l2norm(key.float())
        if self.qk_basis == "hadamard":
            query, key = (
                head_hadamard(query, self.qk_signs),
                head_hadamard(key, self.qk_signs),
            )
        return query, key

    def set_factored_qk(self, coding, *, qk_thresholds=None):
        if (
            coding not in ("dense", "signed-digits")
            or self.kind != "snn"
            or self.qk_basis != "native"
            or self.in_proj_qkv.weight.dtype != torch.bfloat16
            or "silu_output" not in self.active_node_roles
            or any(
                role in self.active_node_roles
                for role in ("query", "key", "alpha", "beta")
            )
            or not self.value_is_event
            or self.memory.encoded_roles
            or self.memory.key_ports
        ):
            raise ValueError(
                "Factored Q/K requires native BF16 SiLU events, physical V and continuous internal roles"
            )
        if (
            any(getattr(self, name) is not None for name in self.state_names)
            or any(
                getattr(self.memory, name) is not None
                for name in self.memory.state_names
            )
            or any(
                getattr(node, name) is not None
                for node in self.nodes
                for name in ("q", "acc_q", "cur_output")
            )
        ):
            raise ValueError("Reset Delta state before configuring factored Q/K")
        node = self.nodes[self.node_roles.index("silu_output")]
        next_threshold = node.q_threshold
        if qk_thresholds is not None:
            proposed = torch.as_tensor(
                qk_thresholds, device=node.q_threshold.device, dtype=torch.float32
            )
            if (
                proposed.shape != (2 * self.key_dim,)
                or not torch.isfinite(proposed).all()
                or not ((proposed >= 2.0**-110) & (proposed <= 2.0**110)).all()
                or not torch.equal(proposed.log2(), proposed.log2().round())
            ):
                raise ValueError("Expected normal power-of-two Q/K SiLU thresholds")
            next_threshold = node.q_threshold.clone()
            next_threshold[: 2 * self.key_dim] = proposed
        positions = 5 if qk_thresholds is not None and coding == "signed-digits" else 16
        scales = None
        if coding == "signed-digits":
            theta = next_threshold.to(torch.bfloat16).float()
            theta = theta[: 2 * self.key_dim].reshape(
                2, self.num_k_heads, self.head_k_dim
            )
            if not ((theta >= 2.0**-110) & (theta <= 2.0**110)).all():
                raise ValueError(
                    "SiLU thresholds exceed the proven normal BF16 word domain"
                )
            if positions == 5:
                quantum = theta
            else:
                _, exponent = torch.frexp(theta)
                quantum = torch.ldexp(torch.ones_like(theta), exponent - 8)
            groups = self.num_v_heads // self.num_k_heads
            scales = tuple(v.repeat_interleave(groups, 0) for v in quantum)
        old = self.memory
        memory = DeltaEventMemory(
            old.memory_scale,
            old.residual_scale,
            old.innovation_scale,
            encoded_roles=(),
            memory_execution="current-target",
            qk_factorization=coding,
            qk_word_scales=scales,
            qk_word_positions=positions,
        ).eval()
        if qk_thresholds is not None:
            node.q_threshold = next_threshold
        self.memory = memory

    def _qk_inputs(self, query, key):
        if self.memory.qk_factorization is None:
            query, key = self._qk_targets(query, key)
            return query, key, None
        query, key = query.float(), key.float()
        # Match pinned Qwen l2norm; moving these gains is a separate numerical treatment.
        gq = (
            torch.rsqrt((query * query).sum(-1, keepdim=True) + 1e-6)
            / self.head_k_dim**0.5
        )
        gk = torch.rsqrt((key * key).sum(-1, keepdim=True) + 1e-6)
        return query, key, (gq, gk)

    def _norm_targets(self, output, z):
        dtype = self.out_proj.weight.dtype
        value = output.to(dtype).float()
        normalized = value * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + self.norm.variance_epsilon
        )
        return (self.norm.weight * normalized.to(dtype)).float(), F.silu(z.float())

    def _continuous_output(self, query, key, value, beta, g, z):
        groups = self.num_v_heads // self.num_k_heads
        output, _ = torch_chunk_gated_delta_rule(
            query.repeat_interleave(groups, 2),
            key.repeat_interleave(groups, 2),
            value,
            g=g,
            beta=beta.squeeze(-1).to(value.dtype),
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        return (
            self.norm(
                output.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)
            )
            .reshape_as(output)
            .float()
        )

    def _output_target(self, gated):
        target = gated.reshape(*gated.shape[:2], -1).to(self.out_proj.weight.dtype)
        return (
            hadamard4096(target) if self.output_hadamard else target.float()
        ) / self.output_diagonal

    @torch.no_grad()
    def _parent_tick(self, input_spikes):
        dtype = self.in_proj_qkv.weight.dtype
        for projection, state in (
            (self.in_proj_qkv, "qkv_current"),
            (self.in_proj_z, "z_current"),
            (self.in_proj_b, "b_current"),
            (self.in_proj_a, "a_current"),
        ):
            increment = projection(input_spikes).float()
            previous = getattr(self, state)
            setattr(
                self, state, increment if previous is None else previous + increment
            )
        mixed, value, dv = self._convolution_target(self.qkv_current.to(dtype))
        z = self.z_current.to(dtype).reshape(
            *mixed.shape[:2], self.num_v_heads, self.head_v_dim
        )
        query, key, raw_value, beta, g = self._raw_targets(
            mixed, self.b_current.to(dtype), self.a_current.to(dtype)
        )
        if not self.value_is_event:
            value = raw_value.float()
            previous = self.previous_value
            dv = value if previous is None else value - previous
            self.previous_value = value
        return query, key, raw_value, beta, g, z, value, dv

    def _memory_inputs(self, query, key, value, beta, g, dv):
        query, key, gains = self._qk_inputs(query, key)
        query, dq = self._encode_target(query, "query")
        key, dk = self._encode_target(key, "key")
        alpha, da = self._encode_target(g.exp()[..., None], "alpha")
        beta, db = self._encode_target(beta, "beta")
        groups = self.num_v_heads // self.num_k_heads
        query, key, dq, dk = [
            tensor.repeat_interleave(groups, 2) for tensor in (query, key, dq, dk)
        ]
        gains = (
            None
            if gains is None
            else tuple(gain.repeat_interleave(groups, 2) for gain in gains)
        )
        return (query, key, value, alpha, beta), (dq, dk, dv, da, db), gains

    def _update_gated_current(self, output, z):
        norm, zn = self._norm_targets(output, z)
        if self.gated_norm_is_event_product:
            norm, dn = self._encode_target(norm, "norm")
            zn, dz = self._encode_target(zn, "z")
            if self.product_observer is not None:
                self.product_observer("gated_norm", norm, zn, dn, dz)
            increment = _mul_delta(norm, zn, dn, dz)
            self.gated_current = (
                increment
                if self.gated_current is None
                else self.gated_current + increment
            )
        else:
            self.gated_current = norm * zn

    def _project_output_event(self, event):
        increment = self.out_proj(event.to(self.out_proj.weight.dtype)).float()
        self.output_current = (
            increment
            if self.output_current is None
            else self.output_current + increment
        )
        return self.output_current.to(self.out_proj.weight.dtype)

    def _encode_sequence(self, target, role):
        if target.dtype != torch.float32 or not torch.isfinite(target).all():
            raise ValueError(f"Finite FP32 Delta {role} target required")
        previous = getattr(self, "previous_" + role)
        first = target[:1] if previous is None else target[:1] - previous
        delta = torch.cat((first, target[1:] - target[:-1]))
        setattr(self, "previous_" + role, target[-1].clone())
        if role not in self.active_node_roles:
            return target, delta
        node = self.nodes[self.node_roles.index(role)]
        initial_count = node.acc_q
        codes = node.unit.multi_step_forward(delta / node.q_threshold)
        counts = codes.cumsum(0)
        if initial_count is not None:
            counts = counts + initial_count
        scale = (
            node.q_threshold.to(self.in_proj_qkv.weight.dtype).float()
            if role == "silu_output"
            else node.q_threshold
        )
        return counts * scale, codes * scale

    def _projection_sequence(self, increments, state):
        initial = getattr(self, state)
        if increments.is_cuda:
            from .memory_cuda import projection_prefix

            output = projection_prefix(increments, initial)
        else:
            values = []
            for increment in increments:
                initial = increment if initial is None else initial + increment
                values.append(initial)
            output = torch.stack(values)
        setattr(self, state, output[-1].clone())
        return output

    def step(self, input_spikes, attention_mask=None):
        """Consume only current input events and return current out-projection input events."""
        dtype = self.in_proj_qkv.weight.dtype
        if (
            not self.kind.startswith("snn")
            or self.training
            or input_spikes.ndim != 3
            or input_spikes.shape[-1] != self.hidden_size
            or input_spikes.dtype != dtype
            or input_spikes.device != self.in_proj_qkv.weight.device
        ):
            raise ValueError("Expected one eval Delta input event tick")
        theta = self.nodes[0].q_threshold.to(dtype)
        if not (
            (input_spikes == 0) | (input_spikes == theta) | (input_spikes == -theta)
        ).all():
            raise ValueError(
                "Delta step requires frozen-amplitude ternary input events"
            )
        self._metadata(input_spikes, attention_mask)
        query, key, raw_value, beta, g, z, value, dv = self._parent_tick(input_spikes)
        if self.kind == "snn-ann-control":
            self.gated_current = self._continuous_output(
                query, key, raw_value, beta, g, z
            )
        else:
            currents, events, gains = self._memory_inputs(
                query, key, value, beta, g, dv
            )
            output = (
                self.memory(currents, events)
                if gains is None
                else self.memory(currents, events, qk_gains=gains)
            )
            self._update_gated_current(output, z)
        _, event = self._encode_target(
            self._output_target(self.gated_current), "output"
        )
        return event.to(dtype)

    @torch.no_grad()
    def forward_sequence(self, hidden_states, attention_mask=None):
        """Offline time-major simulation, retaining the exact per-tick projection geometry."""
        dtype = self.in_proj_qkv.weight.dtype
        if (
            self.kind != "snn"
            or self.training
            or hidden_states.ndim != 4
            or hidden_states.shape[0] == 0
            or hidden_states.shape[-1] != self.hidden_size
            or hidden_states.dtype != dtype
            or hidden_states.device != self.in_proj_qkv.weight.device
            or not torch.isfinite(hidden_states).all()
        ):
            raise ValueError(
                "Expected finite eval [ticks,batch,tokens,hidden] SNN inputs"
            )
        if any(
            observer is not None
            for observer in (
                self.product_observer,
                self.memory.event_observer,
                self.memory.current_observer,
                self.memory.product_observer,
            )
        ):
            raise ValueError(
                "Use the step reference for detailed Delta memory observers"
            )
        self._metadata(hidden_states[0], attention_mask)
        targets = []
        for hidden in hidden_states:
            hidden = apply_mask_to_padding_states(hidden, attention_mask)
            targets.append(
                (hadamard4096(hidden) if self.input_hadamard else hidden.float())
                / self.input_diagonal
            )
        _, input_events = self._encode_sequence(torch.stack(targets), "input")
        projected = []
        for projection, state in (
            (self.in_proj_qkv, "qkv_current"),
            (self.in_proj_z, "z_current"),
            (self.in_proj_b, "b_current"),
            (self.in_proj_a, "a_current"),
        ):
            increments = torch.stack(
                [projection(event.to(dtype)).float() for event in input_events]
            )
            projected.append(self._projection_sequence(increments, state).to(dtype))
        qkv, z, b, a = projected
        if self.event_groups is None or "conv" in self.event_groups:
            _, conv_events = self._encode_sequence(qkv.float(), "conv_input")
            increments = torch.stack(
                [
                    self.conv1d(event.to(dtype).transpose(1, 2))[
                        ..., : hidden_states.shape[2]
                    ].float()
                    for event in conv_events
                ]
            )
            conv = self._projection_sequence(increments, "conv_current")
        else:
            conv = torch.stack(
                [
                    self.conv1d(value.transpose(1, 2))[
                        ..., : hidden_states.shape[2]
                    ].float()
                    for value in qkv
                ]
            )
        target = torch.nn.functional.silu(conv.to(dtype)).transpose(-1, -2).float()
        if self.event_groups is None or "silu" in self.event_groups:
            physical, silu_events = self._encode_sequence(target, "silu_output")
        else:
            physical, silu_events = target.to(dtype).float(), None
        mixed = physical.to(dtype)
        zs = z.reshape(*mixed.shape[:3], self.num_v_heads, self.head_v_dim)
        raw = [
            self._raw_targets(m, bt, at) for m, bt, at in zip(mixed, b, a, strict=True)
        ]
        qk = [self._qk_inputs(values[0], values[1]) for values in raw]
        query, dq = self._encode_sequence(
            torch.stack([values[0] for values in qk]), "query"
        )
        key, dk = self._encode_sequence(
            torch.stack([values[1] for values in qk]), "key"
        )
        alpha, da = self._encode_sequence(
            torch.stack([values[4].exp()[..., None] for values in raw]), "alpha"
        )
        beta, db = self._encode_sequence(
            torch.stack([values[3] for values in raw]), "beta"
        )
        value = physical[..., 2 * self.key_dim :].reshape(
            *mixed.shape[:3], self.num_v_heads, self.head_v_dim
        )
        dv = (
            silu_events[..., 2 * self.key_dim :].reshape_as(value)
            if silu_events is not None
            else None
        )
        if not self.value_is_event:
            value = torch.stack([values[2].float() for values in raw])
            first = (
                value[:1]
                if self.previous_value is None
                else value[:1] - self.previous_value
            )
            dv = torch.cat((first, value[1:] - value[:-1]))
            self.previous_value = value[-1].clone()
        groups = self.num_v_heads // self.num_k_heads
        query, key, dq, dk = [
            value.repeat_interleave(groups, 3) for value in (query, key, dq, dk)
        ]
        currents, events = (query, key, value, alpha, beta), (dq, dk, dv, da, db)
        gains = (
            None
            if qk[0][2] is None
            else tuple(
                torch.stack([values[2][i] for values in qk]).repeat_interleave(
                    groups, 3
                )
                for i in range(2)
            )
        )
        memory = (
            self.memory.forward_sequence(currents, events)
            if gains is None
            else self.memory.forward_sequence(currents, events, qk_gains=gains)
        )
        normalized = [
            self._norm_targets(output, z) for output, z in zip(memory, zs, strict=True)
        ]
        norm, zn = (torch.stack([values[i] for values in normalized]) for i in range(2))
        if self.gated_norm_is_event_product:
            norm, dn = self._encode_sequence(norm, "norm")
            zn, dz = self._encode_sequence(zn, "z")
            gated = self._projection_sequence(
                _mul_delta(norm, zn, dn, dz), "gated_current"
            )
        else:
            gated = norm * zn
            self.gated_current = gated[-1].clone()
        _, output_events = self._encode_sequence(
            torch.stack([self._output_target(value) for value in gated]), "output"
        )
        increments = torch.stack(
            [self.out_proj(event.to(dtype)).float() for event in output_events]
        )
        return self._projection_sequence(increments, "output_current").to(dtype)

    @torch.no_grad()
    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        dtype = self.in_proj_qkv.weight.dtype
        if (
            self.training
            or hidden_states.ndim != 3
            or hidden_states.shape[-1] != self.hidden_size
            or hidden_states.dtype != dtype
            or hidden_states.device != self.in_proj_qkv.weight.device
            or not torch.isfinite(hidden_states).all()
        ):
            raise ValueError(
                "Expected one finite eval [batch,tokens,hidden] Delta tick"
            )
        if (
            cache_params is not None
            or kwargs.get("use_cache", False)
            or kwargs.get("cu_seq_lens_q") is not None
        ):
            raise ValueError(
                "Delta events require fresh, unpacked text states per SNN tick"
            )
        self._metadata(hidden_states, attention_mask)
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        target = (
            hadamard4096(hidden_states)
            if self.input_hadamard
            else hidden_states.float()
        ) / self.input_diagonal
        if self.kind.startswith("snn"):
            _, event = self._encode_target(target, "input")
            return self._project_output_event(
                self.step(event.to(dtype), attention_mask)
            )
        encoded = self._static_target(target, "input").to(dtype)
        mixed, value, _ = self._convolution_target(self.in_proj_qkv(encoded))
        z = self.in_proj_z(encoded).reshape(
            *mixed.shape[:2], self.num_v_heads, self.head_v_dim
        )
        query, key, raw_value, beta, g = self._raw_targets(
            mixed, self.in_proj_b(encoded), self.in_proj_a(encoded)
        )
        if not self.value_is_event:
            value = raw_value.float()
        if self.kind == "ann-control":
            gated = self._continuous_output(query, key, raw_value, beta, g, z)
        else:
            query, key = self._qk_targets(query, key)
            groups = self.num_v_heads // self.num_k_heads
            query = self._static_target(query, "query").repeat_interleave(groups, 2)
            key = self._static_target(key, "key").repeat_interleave(groups, 2)
            output = self.memory.quantized(
                (
                    query,
                    key,
                    value,
                    self._static_target(g.exp()[..., None], "alpha"),
                    self._static_target(beta, "beta"),
                )
            )
            norm, zn = self._norm_targets(output, z)
            gated = self._static_target(norm, "norm") * self._static_target(zn, "z")
        encoded = self._static_target(self._output_target(gated), "output").to(dtype)
        return self.out_proj(encoded).to(dtype)
