"""Qwen3.5 attention with directly owned QK/AV event stages."""

import torch
from torch import nn
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb


class EventAttention(nn.Module):
    def __init__(self, source, projections, query_scale, value_scale):
        super().__init__()
        for name in (
            "q_norm",
            "k_norm",
            "head_dim",
            "layer_idx",
            "scaling",
            "is_causal",
        ):
            setattr(self, name, getattr(source, name))
        for name, projection in projections.items():
            setattr(self, name, projection)
        for role, scale in (("query", query_scale), ("value", value_scale)):
            scale = torch.as_tensor(
                scale, device=source.q_proj.weight.device, dtype=torch.float32
            )
            if (
                scale.ndim != 2
                or not torch.isfinite(scale).all()
                or not (scale > 0).all()
            ):
                raise ValueError("Expected finite positive head/feature FA scales")
            self.register_buffer(role + "_scale", scale.clone())
        self.calls = 0
        self.eval()

    def reset(self):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(self, name).reset()
        self.calls = 0

    def forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        **kwargs,
    ):
        if self.training or past_key_values is not None:
            raise ValueError("Event FA requires eval mode and fresh token state")
        shape = hidden_states.shape[:-1]
        heads_shape = (*shape, -1, self.head_dim)
        q, gate = (
            self.q_proj(hidden_states).view(*shape, -1, self.head_dim * 2).chunk(2, -1)
        )
        gate = gate.reshape(*shape, -1)
        q = self.q_norm(q.reshape(heads_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(heads_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(heads_shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        output = self._events(q, k, v, attention_mask)
        self.calls += 1
        output = output.reshape(*shape, -1).contiguous() * gate.sigmoid()
        return self.o_proj(output), None

    def _events(self, query, key, value, attention_mask):
        with torch.autocast(device_type=query.device.type, enabled=False):
            sq = self.query_scale[None, :, None, :]
            sv = self.value_scale[None, :, None, :]
            q = (
                ((query.float() / sq + 0.5).floor().clamp(-16, 15) * sq)
                .to(query.dtype)
                .float()
            )
            v = (
                ((value.float() / sv + 0.5).floor().clamp(-16, 15) * sv)
                .to(value.dtype)
                .float()
            )
            k = key.float()
            groups = q.shape[1] // k.shape[1]
            if (
                groups < 1
                or q.shape[1] != groups * k.shape[1]
                or v.shape[1] != k.shape[1]
            ):
                raise ValueError("Invalid GQA head geometry")
            k, v = (x.repeat_interleave(groups, 1) for x in (k, v))
            sv = sv.repeat_interleave(groups, 1)
            nq = q / sq
            scores = torch.zeros(*q.shape[:-1], k.shape[-2], device=q.device)
            frozen_key = k * sq
            for tick in range(32):
                events = (nq > tick).float() - (-nq > tick).float()
                scores += events @ frozen_key.transpose(-2, -1)
            scores *= self.scaling
            if attention_mask is not None:
                mask = attention_mask[..., : k.shape[-2]]
                if mask.dtype == torch.bool:
                    scores.masked_fill_(~mask, -float("inf"))
                else:
                    scores += mask.float()
            elif self.is_causal and q.shape[-2] > 1:
                mask = torch.ones(
                    q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool
                ).tril()
                scores.masked_fill_(~mask, -float("inf"))
            weights = scores.softmax(-1).nan_to_num(0.0)
            nv = v / sv
            output = torch.zeros(*q.shape[:-1], v.shape[-1], device=q.device)
            for tick in range(32):
                events = (nv > tick).float() - (-nv > tick).float()
                output += (weights @ events) * sv
            return output.to(query.dtype).transpose(1, 2).contiguous()
