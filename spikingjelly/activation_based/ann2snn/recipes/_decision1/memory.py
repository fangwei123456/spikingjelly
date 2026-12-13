"""Pulse-step token memory; caller owns Q/K/V and gate encoders."""

import torch
import torch.nn.functional as F
from spikingjelly.activation_based.functional import stbif_step

from .projections import quantize


def _mul_delta(a, b, delta_a, delta_b):
    with torch.autocast(device_type=a.device.type, enabled=False):
        return delta_a * (b - delta_b) + a * delta_b


def _matmul_delta(a, b, delta_a, delta_b):
    with torch.autocast(device_type=a.device.type, enabled=False):
        return delta_a @ (b - delta_b) + a @ delta_b


def _key_sum(value):
    keys = value.shape[-2]
    padded = 1 << (keys - 1).bit_length()
    if padded != keys:
        value = F.pad(value, (0, 0, 0, padded - keys))
    while value.shape[-2] > 1:
        value = value.reshape(
            *value.shape[:-2], value.shape[-2] // 2, 2, value.shape[-1]
        ).sum(-2)
    return value.squeeze(-2)


def _signed_digit_product(count, scale, operand, reduce_keys=True, positions=16):
    remaining = count.abs().to(torch.int32)
    sign = count.sign().to(torch.int32)
    frozen = operand * scale[..., None]
    output = torch.zeros_like(frozen[..., 0, :] if reduce_keys else frozen)
    for bit in range(positions):
        digit = torch.where((remaining & 1) != 0, 2 - (remaining & 3), 0)
        event = digit * sign
        selected = torch.where((event > 0)[..., None], frozen, 0.0) - torch.where(
            (event < 0)[..., None], frozen, 0.0
        )
        output += (_key_sum(selected) if reduce_keys else selected) * (1 << bit)
        remaining = (remaining - digit) >> 1
    return output


def _read_delta(left, right, dleft, dright):
    return (
        _key_sum(dleft.squeeze(-2)[..., None] * (right - dright))
        + _key_sum(left.squeeze(-2)[..., None] * dright)
    ).unsqueeze(-2)


class DeltaEventMemory(torch.nn.Module):
    node_roles = ()
    state_children = ()
    port_roles = ("decay", "memory", "residual", "innovation")
    state_names = (
        "decay_voltage",
        "decay_count",
        "memory_voltage",
        "memory_count",
        "residual_voltage",
        "residual_count",
        "innovation_voltage",
        "innovation_count",
        "output_current",
    )

    def __init__(
        self,
        memory_scale,
        residual_scale,
        innovation_scale,
        ablation=None,
        encoded_roles=None,
        readout=None,
        memory_execution="incremental",
        qk_factorization=None,
        qk_word_scales=None,
        qk_word_positions=16,
    ):
        super().__init__()
        if memory_execution not in ("incremental", "current-target"):
            raise ValueError("Expected incremental or current-target memory execution")
        self.memory_execution = memory_execution
        if qk_factorization not in (None, "dense", "signed-digits"):
            raise ValueError("Expected dense or signed-digits Q/K factorization")
        if qk_factorization is not None and (
            memory_execution != "current-target" or readout is not None
        ):
            raise ValueError(
                "Factored Q/K requires current-target memory without another query encoder"
            )
        self.qk_factorization = qk_factorization
        if type(qk_word_positions) is not int or qk_word_positions not in (5, 16):
            raise ValueError("Expected five or16 signed Q/K word positions")
        if qk_word_positions == 5 and qk_factorization != "signed-digits":
            raise ValueError("Five positions require signed-digit Q/K products")
        self.qk_word_positions = qk_word_positions
        self.readout = readout
        self.register_buffer("key_scale", None)
        self.register_buffer("write_innovation_scale", None)
        self.key_ports = ()
        self.write_key_residual_bits = None
        if ablation not in (None, "memory", "innovation", "arithmetic"):
            raise ValueError("Expected a registered Delta memory withdrawal")
        if encoded_roles is not None and (
            ablation is not None
            or len(set(encoded_roles)) != len(encoded_roles)
            or set(encoded_roles) - set(self.port_roles)
        ):
            raise ValueError("Invalid selected Delta memory event roles")
        self.ablation = ablation
        self.selected_roles = (
            None
            if encoded_roles is None
            else tuple(role for role in self.port_roles if role in encoded_roles)
        )
        if memory_execution == "current-target" and self.encoded_roles:
            raise ValueError(
                "Current-target execution requires continuous internal memory roles"
            )
        if ablation is not None or encoded_roles is not None:
            self.state_names = tuple(
                name
                for role in self.port_roles
                for name in (
                    (role + "_voltage", role + "_count")
                    if role in self.encoded_roles
                    else (role + "_current",)
                )
            ) + ("output_current",)
        memory = torch.as_tensor(memory_scale, dtype=torch.float32)
        if memory.ndim != 3 or any(dimension == 0 for dimension in memory.shape):
            raise ValueError("Expected [value_heads,key_dim,value_dim] memory scale")
        heads, _, values = memory.shape
        for name, value, shape in (
            ("memory_scale", memory, memory.shape),
            ("residual_scale", residual_scale, (heads, values)),
            ("innovation_scale", innovation_scale, (heads, values)),
        ):
            scale = torch.as_tensor(value, device=memory.device, dtype=torch.float32)
            if (
                scale.shape != shape
                or not torch.isfinite(scale).all()
                or not (scale > 0).all()
            ):
                raise ValueError(
                    "Positive finite per-coordinate Delta memory scales required"
                )
            self.register_buffer(name, scale.clone())
        if (qk_word_scales is not None) != (qk_factorization == "signed-digits"):
            raise ValueError("Signed-digit Q/K requires exactly two fixed word scales")
        if qk_word_scales is not None and len(qk_word_scales) != 2:
            raise ValueError("Query and key word scales required")
        for i, name in enumerate(("query_word_scale", "key_word_scale")):
            scale = (
                None
                if qk_word_scales is None
                else torch.as_tensor(
                    qk_word_scales[i], device=memory.device, dtype=torch.float32
                )
            )
            if scale is not None and (
                scale.shape != memory.shape[:2]
                or not torch.isfinite(scale).all()
                or not (scale > 0).all()
                or not torch.equal(scale.log2(), scale.log2().round())
            ):
                raise ValueError(
                    "Fixed power-of-two Q/K word scales must match memory heads and keys"
                )
            self.register_buffer(name, None if scale is None else scale.clone())
        for name, value in (
            ("unit_threshold", 1.0),
            ("pos_max", 15.0),
            ("neg_min", -16.0),
        ):
            self.register_buffer(
                name, torch.tensor(value, device=memory.device, dtype=torch.float32)
            )
        self.nodes = ()
        self.product_observer = None
        self.event_observer = None
        self.current_observer = None
        self.trace_positions = None
        self.reset()

    def set_key_ports(self, scale, ports):
        if self.write_key_residual_bits is not None:
            raise ValueError(
                "Reset and disable the residual writer before changing K ports"
            )
        if self.qk_factorization is not None:
            raise ValueError("Factored Q/K cannot consume another key encoder")
        if tuple(ports) not in (("predict",), ("write",), ("predict", "write")):
            raise ValueError("Expected prediction, write, or both K ports")
        scale = torch.as_tensor(
            scale, device=self.memory_scale.device, dtype=torch.float32
        )
        if (
            scale.shape != self.memory_scale.shape[:2]
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
            or not torch.equal(scale.log2(), scale.log2().round())
        ):
            raise ValueError("Expected positive power-of-two K scales matching memory")
        self.key_scale = scale
        self.key_ports = tuple(ports)
        self.previous_key_code = None

    def decoded_key(self, key):
        return (key / self.key_scale + 0.5).floor().clamp(
            -32768, 32767
        ) * self.key_scale

    def decoded_write_key(self, key, coarse):
        if self.write_key_residual_bits is None:
            return coarse
        bound = 2 ** (self.write_key_residual_bits - 1)
        theta = self.key_scale / bound
        fine = ((key - coarse) / theta + 0.5).floor().clamp(-bound, bound - 1)
        return coarse + fine * theta

    def set_write_key_residual(self, bits):
        if (
            self.port_storage("memory") is not None
            or self.previous_key_code is not None
        ):
            raise ValueError("Reset memory before configuring residual K writes")
        if bits is not None:
            if type(bits) is not int or bits not in (4, 8):
                raise ValueError("Expected four or eight residual K bits")
            if (
                self.memory_execution != "incremental"
                or self.key_ports != ("predict", "write")
                or self.encoded_roles
                or self.write_innovation_scale is not None
            ):
                raise ValueError(
                    "Residual K writes require continuous incremental memory and both coded K ports"
                )
            if (
                not (
                    self.key_scale / 2 ** (bits - 1) >= torch.finfo(torch.float32).tiny
                ).all()
                or not torch.isfinite(self.key_scale * 32769).all()
            ):
                raise ValueError(
                    "Residual K scale must remain normal and finite in FP32"
                )
        self.write_key_residual_bits = bits
        self.previous_write_key_code = None

    def set_write_innovation_scale(self, scale):
        if self.write_key_residual_bits is not None:
            raise ValueError("Residual K writes retain continuous innovations")
        if self.memory_execution == "current-target":
            raise ValueError(
                "Current-target execution does not support write-innovation coding"
            )
        if self.encoded_roles or self.port_storage("memory") is not None:
            raise ValueError(
                "Configure write operands on reset continuous internal memory"
            )
        scale = torch.as_tensor(
            scale, device=self.memory_scale.device, dtype=torch.float32
        )
        if (
            scale.shape != self.innovation_scale.shape
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
            or not torch.equal(scale.log2(), scale.log2().round())
        ):
            raise ValueError(
                "Expected positive power-of-two write scales matching heads and values"
            )
        self.write_innovation_scale = scale.clone()

    def step_keys(self, key, delta):
        if self.key_scale is None:
            return key, delta, key, delta
        decoded = self.decoded_key(key)
        change = (
            decoded
            if self.previous_key_code is None
            else decoded - self.previous_key_code
        )
        self.previous_key_code = decoded
        prediction = (decoded, change) if "predict" in self.key_ports else (key, delta)
        write = (decoded, change) if "write" in self.key_ports else (key, delta)
        if self.write_key_residual_bits is not None:
            written = self.decoded_write_key(key, decoded)
            difference = (
                written
                if self.previous_write_key_code is None
                else written - self.previous_write_key_code
            )
            self.previous_write_key_code = written
            write = written, difference
        return *prediction, *write

    @property
    def encoded_roles(self):
        if self.selected_roles is not None:
            return self.selected_roles
        removed = {
            "memory": ("decay", "memory"),
            "innovation": ("residual", "innovation"),
            "arithmetic": self.port_roles,
        }.get(self.ablation, ())
        return tuple(role for role in self.port_roles if role not in removed)

    def port_storage(self, role):
        return getattr(
            self, role + ("_count" if role in self.encoded_roles else "_current")
        )

    def port_scale(self, role):
        return (
            self.memory_scale
            if role in ("decay", "memory")
            else getattr(self, role + "_scale")
        )

    def decoded(self, role, position):
        value = self.port_storage(role)[position]
        return value * self.port_scale(role) if role in self.encoded_roles else value

    def reset(self):
        self.kernel_info = None
        self.previous_key_code = None
        self.previous_write_key_code = None
        self.write_innovation_count = None
        if self.readout is not None:
            self.readout.reset()
        for name in self.state_names:
            setattr(self, name, None)

    def prefix_state_bytes(self, batch, tokens):
        if self.memory_execution == "current-target":
            return 0
        heads, keys, values = self.memory_scale.shape
        matrices = sum(
            2 if role in self.encoded_roles else 1 for role in ("decay", "memory")
        )
        vectors = 1 + sum(
            2 if role in self.encoded_roles else 1
            for role in ("residual", "innovation")
        )
        return (
            (
                4
                * batch
                * tokens
                * heads
                * keys
                * (1 + int(self.write_key_residual_bits is not None))
                if self.key_ports
                else 0
            )
            + (
                4 * batch * tokens * heads * values
                if self.write_innovation_scale is not None
                else 0
            )
            + (
                4
                * batch
                * tokens
                * (matrices * heads * keys * values + vectors * heads * values)
            )
        )

    def _geometry(self, currents, events=None):
        query, key, value, alpha, beta = currents
        if self.training or query.ndim != 4:
            raise ValueError("Expected eval [batch,tokens,value_heads,key_dim] inputs")
        batch, length, heads, keys = query.shape
        values = self.memory_scale.shape[-1]
        if self.readout is not None:
            if (
                self.readout.scale.shape != (heads, keys)
                or self.readout.scale.device != query.device
            ):
                raise ValueError(
                    "Query readout scales must match memory heads, keys and device"
                )
            if self.product_observer is not None:
                raise ValueError(
                    "Incremental product observers do not describe local readout phases"
                )
        if (
            self.memory_scale.shape != (heads, keys, values)
            or key.shape != query.shape
            or value.shape != (batch, length, heads, values)
            or alpha.shape != (batch, length, heads, 1)
            or beta.shape != alpha.shape
            or length == 0
        ):
            raise ValueError("Delta memory input geometry changed")
        finite = []
        for collection in (currents,) if events is None else (currents, events):
            if len(collection) != 5:
                raise ValueError("Query,key,value,alpha,beta inputs required")
            for actual, expected in zip(collection, currents, strict=True):
                if (
                    actual.shape != expected.shape
                    or actual.dtype != torch.float32
                    or actual.device != self.memory_scale.device
                ):
                    raise ValueError(
                        "Matching finite FP32 Delta memory inputs required"
                    )
                finite.append(torch.isfinite(actual).all())
        if not torch.stack(finite).all():
            raise ValueError("Matching finite FP32 Delta memory inputs required")
        return batch, length, heads, keys, values

    def _materialize(self, geometry):
        batch, length, heads, keys, values = geometry
        matrix = (length, batch, heads, keys, values)
        vector = (length, batch, heads, values)
        if self.port_storage("memory") is not None:
            if self.port_storage("memory").shape != matrix:
                raise ValueError("Reset Delta memory before changing request geometry")
            return
        for role, shape in (
            ("decay", matrix),
            ("memory", matrix),
            ("residual", vector),
            ("innovation", vector),
        ):
            if role not in self.encoded_roles:
                setattr(
                    self,
                    role + "_current",
                    torch.zeros(
                        shape, device=self.memory_scale.device, dtype=torch.float32
                    ),
                )
                continue
            setattr(
                self,
                role + "_voltage",
                torch.full(
                    shape, 0.5, device=self.memory_scale.device, dtype=torch.float32
                ),
            )
            setattr(
                self,
                role + "_count",
                torch.zeros(
                    shape, device=self.memory_scale.device, dtype=torch.float32
                ),
            )
        self.output_current = torch.zeros(
            vector, device=self.memory_scale.device, dtype=torch.float32
        )
        if self.write_innovation_scale is not None:
            self.write_innovation_count = torch.zeros_like(self.output_current)

    def _validate_current_target(self):
        if self.write_key_residual_bits is not None:
            raise ValueError("Residual K writes require incremental memory")
        if self.encoded_roles or self.write_innovation_scale is not None:
            raise ValueError(
                "Current-target execution requires continuous internal memory roles"
            )
        if (
            self.readout is not None
            and getattr(self.readout, "stateful", None) is not False
        ):
            raise ValueError(
                "Current-target execution requires a declared stateless query readout"
            )
        if any(
            observer is not None
            for observer in (
                self.event_observer,
                self.current_observer,
                self.product_observer,
            )
        ):
            raise ValueError(
                "Incremental observers do not describe current-target execution"
            )
        if self.qk_factorization is not None and (
            self.key_ports or self.readout is not None
        ):
            raise ValueError("Factored Q/K cannot consume another key/query encoder")

    def _validate_qk_gains(self, currents, gains):
        if self.qk_factorization is None:
            if gains is not None:
                raise ValueError("Normalization gains require factored Q/K")
            return
        if gains is None or len(gains) != 2:
            raise ValueError(
                "Explicit current query and key normalization gains required"
            )
        query = currents[0]
        checks = []
        for gain in gains:
            if (
                gain.shape != (*query.shape[:-1], 1)
                or gain.dtype != torch.float32
                or gain.device != query.device
            ):
                raise ValueError("Q/K gains must match current FP32 head geometry")
            checks.append((torch.isfinite(gain) & (gain > 0)).all())
        if self.qk_factorization == "signed-digits":
            low, high = (-16, 15) if self.qk_word_positions == 5 else (-4080, 3824)
            for physical, scale in zip(
                currents[:2], (self.query_word_scale, self.key_word_scale), strict=True
            ):
                word = physical / scale
                checks.append(
                    ((word == word.floor()) & (word >= low) & (word <= high)).all()
                )
        if not torch.stack(checks).all():
            raise ValueError(
                "Positive finite gains and exact in-domain physical Q/K words required"
            )

    def _encode(self, role, position, current):
        if role not in self.encoded_roles:
            self.port_storage(role)[position].add_(current)
            if self.current_observer is not None:
                self.current_observer(
                    role, position, current, self.port_storage(role)[position]
                )
            return self.port_storage(role)[position], current
        scale = self.port_scale(role)
        voltage, count = (
            getattr(self, role + "_voltage"),
            getattr(self, role + "_count"),
        )
        _, next_voltage, next_count, event = stbif_step(
            current / scale,
            voltage[position],
            count[position],
            self.unit_threshold,
            self.pos_max,
            self.neg_min,
        )
        voltage[position].copy_(next_voltage)
        count[position].copy_(next_count)
        decoded, physical = next_count * scale, event * scale
        if self.event_observer is not None:
            self.event_observer(role, position, current, scale, physical, decoded)
        return decoded, physical

    @torch.no_grad()
    def forward(self, currents, events, *, qk_gains=None):
        self._validate_qk_gains(currents, qk_gains)
        if self.memory_execution == "current-target":
            geometry = self._geometry(currents, events)
            self._validate_current_target()
            if currents[0].is_cuda and geometry[3] <= 128:
                from .memory_cuda import current

                return current(self, currents, qk_gains=qk_gains)
            return self.quantized(currents, qk_gains=qk_gains)
        if currents[0].is_cuda:
            geometry = self._geometry(currents, events)
            self._materialize(geometry)
            from .memory_cuda import step

            return step(self, currents, events)
        return self.forward_reference(currents, events)

    @torch.no_grad()
    def forward_sequence(self, currents, events, *, qk_gains=None):
        """Simulate [ticks,batch,tokens,heads,features] with the same private state."""
        if len(currents) != 5 or len(events) != 5 or currents[0].ndim != 5:
            raise ValueError("Five time-major Delta memory inputs/events required")
        ticks = currents[0].shape[0]
        if ticks == 0 or any(
            value.ndim != 5 or value.shape[0] != ticks for value in (*currents, *events)
        ):
            raise ValueError("Matching nonempty Delta memory tick axes required")
        geometry = self._geometry(
            tuple(value[0] for value in currents), tuple(value[0] for value in events)
        )
        finite = []
        for current, event in zip(currents, events, strict=True):
            if (
                event.shape != current.shape
                or event.dtype != torch.float32
                or current.dtype != torch.float32
                or event.device != current.device
                or current.device != self.memory_scale.device
            ):
                raise ValueError("Matching finite FP32 Delta memory sequences required")
            finite.extend((torch.isfinite(current).all(), torch.isfinite(event).all()))
        if not torch.stack(finite).all():
            raise ValueError("Matching finite FP32 Delta memory sequences required")
        self._validate_qk_gains(currents, qk_gains)
        if any(
            observer is not None
            for observer in (
                self.event_observer,
                self.current_observer,
                self.product_observer,
            )
        ):
            raise ValueError(
                "Use the step reference for detailed Delta memory observers"
            )
        if self.memory_execution == "current-target":
            self._validate_current_target()
            if currents[0].is_cuda and geometry[3] <= 128:
                from .memory_cuda import current

                return current(self, currents, qk_gains=qk_gains)
            return torch.stack(
                [
                    self(
                        tuple(v[t] for v in currents),
                        tuple(v[t] for v in events),
                        qk_gains=None
                        if qk_gains is None
                        else tuple(g[t] for g in qk_gains),
                    )
                    for t in range(ticks)
                ]
            )
        self._materialize(geometry)
        if self.key_ports or self.write_innovation_scale is not None:
            return torch.stack(
                [
                    self(tuple(v[t] for v in currents), tuple(v[t] for v in events))
                    for t in range(ticks)
                ]
            )
        if currents[0].is_cuda:
            from .memory_cuda import sequence

            return sequence(self, currents, events)
        return torch.stack(
            [
                self.forward_reference(
                    tuple(value[tick] for value in currents),
                    tuple(value[tick] for value in events),
                ).clone()
                for tick in range(ticks)
            ]
        )

    @torch.no_grad()
    def forward_reference(self, currents, events, *, qk_gains=None):
        """Consume read-only parent port states/events; scan positions once for one SNN tick."""
        geometry = self._geometry(currents, events)
        self._validate_qk_gains(currents, qk_gains)
        if self.memory_execution == "current-target":
            self._validate_current_target()
            return self.quantized(currents, qk_gains=qk_gains)
        self._materialize(geometry)
        query, key, value, alpha, beta = currents
        dq, dk, dv, da, db = events
        key, dk, write_key, write_dk = self.step_keys(key, dk)
        batch, length, heads, keys, values = geometry
        previous_memory = torch.zeros(
            batch, heads, keys, values, device=query.device, dtype=torch.float32
        )
        previous_event = torch.zeros_like(previous_memory)
        for position in range(length):
            a, delta_a = alpha[:, position, ..., None], da[:, position, ..., None]
            if self.product_observer is not None:
                self.product_observer(
                    "decay", position, previous_memory, a, previous_event, delta_a
                )
            decay, decay_event = self._encode(
                "decay",
                position,
                _mul_delta(previous_memory, a, previous_event, delta_a),
            )
            k, delta_k = key[:, position, :, None, :], dk[:, position, :, None, :]
            if self.product_observer is not None:
                self.product_observer("read", position, k, decay, delta_k, decay_event)
            residual_current = dv[:, position] - _read_delta(
                k, decay, delta_k, decay_event
            ).squeeze(-2)
            residual, residual_event = self._encode(
                "residual", position, residual_current
            )
            b, delta_b = beta[:, position], db[:, position]
            if self.product_observer is not None:
                self.product_observer(
                    "innovation", position, residual, b, residual_event, delta_b
                )
            innovation, innovation_event = self._encode(
                "innovation", position, _mul_delta(residual, b, residual_event, delta_b)
            )
            if self.write_innovation_scale is not None:
                theta = self.write_innovation_scale
                count = (innovation / theta + 0.5).floor().clamp(-32768, 32767)
                decoded = count * theta
                innovation_event = (
                    decoded - self.write_innovation_count[position] * theta
                )
                innovation = decoded
                self.write_innovation_count[position].copy_(count)
            k, delta_k = (
                write_key[:, position, :, :, None],
                write_dk[:, position, :, :, None],
            )
            u, delta_u = innovation[..., None, :], innovation_event[..., None, :]
            if self.product_observer is not None:
                self.product_observer("write", position, k, u, delta_k, delta_u)
            memory, memory_event = self._encode(
                "memory", position, decay_event + _matmul_delta(k, u, delta_k, delta_u)
            )
            q, delta_q = query[:, position, :, None, :], dq[:, position, :, None, :]
            if self.product_observer is not None:
                self.product_observer(
                    "output", position, q, memory, delta_q, memory_event
                )
            if self.readout is None:
                self.output_current[position].add_(
                    _read_delta(q, memory, delta_q, memory_event).squeeze(-2)
                )
            previous_memory, previous_event = memory, memory_event
        if self.readout is not None:
            # Q coding is independent of the token-prefix memory scan.
            memory = self.decoded("memory", slice(None)).permute(1, 0, 2, 3, 4)
            self.output_current.copy_(self.readout(query, memory).transpose(0, 1))
        return self.output_current.permute(1, 0, 2, 3).clone()

    @torch.no_grad()
    def quantized(self, currents, *, qk_gains=None):
        batch, length, heads, keys, values = self._geometry(currents)
        self._validate_qk_gains(currents, qk_gains)
        if self.qk_factorization is not None:
            self._validate_current_target()
        query, key, value, alpha, beta = currents
        coded = self.decoded_key(key) if self.key_ports else key
        write_key = coded if "write" in self.key_ports else key
        if self.write_key_residual_bits is not None:
            write_key = self.decoded_write_key(key, coded)
        key = coded if "predict" in self.key_ports else key
        state = torch.zeros(
            batch, heads, keys, values, device=query.device, dtype=torch.float32
        )
        outputs = []
        with torch.autocast(device_type=query.device.type, enabled=False):
            for position in range(length):
                decay = self.static_port("decay", state * alpha[:, position, ..., None])
                if self.qk_factorization is not None:
                    q, k = query[:, position], key[:, position]
                    gq, gk = (g[:, position] for g in qk_gains)
                    if self.qk_factorization == "signed-digits":
                        prediction = _signed_digit_product(
                            k / self.key_word_scale,
                            self.key_word_scale,
                            decay,
                            positions=self.qk_word_positions,
                        )
                    else:
                        prediction = _key_sum(k[..., None] * decay)
                    innovation = (value[:, position] - gk * prediction) * beta[
                        :, position
                    ]
                    scaled = gk * innovation
                    write = (
                        _signed_digit_product(
                            k / self.key_word_scale,
                            self.key_word_scale,
                            scaled[..., None, :],
                            False,
                            self.qk_word_positions,
                        )
                        if self.qk_factorization == "signed-digits"
                        else k[..., None] * scaled[..., None, :]
                    )
                    state = decay + write
                    output = (
                        _signed_digit_product(
                            q / self.query_word_scale,
                            self.query_word_scale,
                            state,
                            positions=self.qk_word_positions,
                        )
                        if self.qk_factorization == "signed-digits"
                        else _key_sum(q[..., None] * state)
                    )
                    outputs.append(gq * output)
                    continue
                residual = self.static_port(
                    "residual",
                    value[:, position] - _key_sum(key[:, position, ..., None] * decay),
                )
                innovation = self.static_port(
                    "innovation", residual * beta[:, position]
                )
                if self.write_innovation_scale is not None:
                    theta = self.write_innovation_scale
                    innovation = (innovation / theta + 0.5).floor().clamp(
                        -32768, 32767
                    ) * theta
                state = self.static_port(
                    "memory",
                    decay
                    + write_key[:, position, :, :, None] * innovation[..., None, :],
                )
                outputs.append(
                    _key_sum(query[:, position, ..., None] * state)
                    if self.readout is None
                    else self.readout.quantized(
                        query[:, position], state, position=position
                    )
                )
        return torch.stack(outputs, 1)

    def static_port(self, role, value):
        return (
            quantize(value, self.port_scale(role))
            if role in self.encoded_roles
            else value
        )
