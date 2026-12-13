"""Two-stage signed pulse CandidateHead with merged and explicit temporal evaluation."""

import math
import torch
import torch.nn.functional as F
from .memory import _signed_digit_product


class PulseHead(torch.nn.Module):
    def __init__(
        self,
        original,
        scales,
        temporal=False,
        *,
        similarity_scale=None,
        spatial_projections=False,
        similarity_coding="binary",
    ):
        super().__init__()
        self.original = original
        self.temporal = temporal
        if type(spatial_projections) is not bool or (spatial_projections and temporal):
            raise ValueError(
                "Choose spatial current-word projections or temporal rate phases"
            )
        if spatial_projections and similarity_scale is None:
            raise ValueError(
                "Spatial R4 head execution requires frozen final-query scales"
            )
        if similarity_coding not in ("binary", "naf") or (
            similarity_coding == "naf" and similarity_scale is None
        ):
            raise ValueError("NAF similarity requires frozen query scales")
        self.spatial_projections = spatial_projections
        self.similarity_coding = similarity_coding
        for name, scale in zip(
            ("candidate_scale", "query_scale", "output_scale"), scales, strict=True
        ):
            assert scale.ndim == 1 and torch.isfinite(scale).all() and (scale > 0).all()
            self.register_buffer(name, scale.detach().float().clone())
        self.calls = 0
        if similarity_scale is not None:
            if (
                similarity_scale.shape != (original.head_dim,)
                or not torch.isfinite(similarity_scale).all()
                or not (similarity_scale > 0).all()
                or not (torch.frexp(similarity_scale)[0] == 0.5).all()
            ):
                raise ValueError(
                    "Similarity scales must be positive power2 values per projected query channel"
                )
            similarity_scale = similarity_scale.detach().float().clone()
        self.register_buffer("similarity_scale", similarity_scale)

    def similarity(self, key, query, *, selected=True):
        if self.similarity_scale is None:
            return (key * query[:, None, :]).sum(-1)
        count = (query / self.similarity_scale + 0.5).floor().clamp(-32768, 32767)
        if not selected:
            return (key * (count * self.similarity_scale)[:, None, :]).sum(-1)
        if self.similarity_coding == "naf":
            return _signed_digit_product(
                count[:, None, :], self.similarity_scale, key[..., None]
            ).squeeze(-1)
        magnitude = count.abs().to(torch.int64)
        sign_key = torch.where(count[:, None, :] < 0, -key, key)
        exponent = torch.frexp(self.similarity_scale)[1] - 1
        result = torch.zeros(key.shape[:-1], device=key.device, dtype=torch.float32)
        # Spatial bit channels read the current key on every macro tick.
        for bit in range(16):
            active = ((magnitude >> bit) & 1).bool()[:, None, :]
            value = torch.ldexp(sign_key, exponent + bit)
            result += torch.where(active, value, 0.0).sum(-1)
        return result

    def normalized(self, candidates, query):
        return self.original.candidate_norm(
            candidates.float()
        ), self.original.query_norm(query.float())

    def scores(self, c, q, factors=(1.0, 1.0, 1.0), temporal=False):
        if self.spatial_projections and temporal:
            raise ValueError(
                "Spatial projection words do not consume a temporal rate window"
            )

        def project(x, layer, scale):
            count = torch.floor(x / scale + 0.5).clamp(-16, 15)
            if not temporal and not self.spatial_projections:
                return F.linear(count * scale, layer.weight, layer.bias)
            weight = layer.weight * scale
            output = torch.zeros(
                *x.shape[:-1], weight.shape[0], device=x.device, dtype=torch.float32
            )
            recovered = torch.zeros_like(count)
            word = count.to(torch.int32) if self.spatial_projections else None
            for t in range(5 if self.spatial_projections else 32):
                if self.spatial_projections:
                    active = ((word.abs() >> t) & 1).bool()
                    positive = (active & (word > 0)).float()
                    negative = (active & (word < 0)).float()
                else:
                    positive = (count > t).float()
                    negative = (-count > t).float()
                assert ((positive + negative) <= 1).all()
                magnitude = 2**t if self.spatial_projections else 1
                recovered += (positive - negative) * magnitude
                contribution = F.linear(positive, weight) - F.linear(negative, weight)
                output += (
                    contribution * magnitude
                    if self.spatial_projections
                    else contribution
                )
            assert torch.equal(recovered, count)
            if layer.bias is not None:
                output += layer.bias
            return output

        cs, qs, os = (
            scale * factor
            for scale, factor in zip(
                (self.candidate_scale, self.query_scale, self.output_scale),
                factors,
                strict=True,
            )
        )
        key = project(c, self.original.key, cs)
        query = project(q, self.original.query, qs)
        bilinear = self.similarity(key, query) / math.sqrt(self.original.head_dim)
        hidden = F.gelu(
            project(c, self.original.candidate_mlp, cs)
            + project(q, self.original.query_mlp, qs)[:, None, :]
        )
        return bilinear + project(hidden, self.original.scalar, os).squeeze(-1)

    def forward(self, candidates, query):
        with torch.autocast(device_type=candidates.device.type, enabled=False):
            self.calls += 1
            c, q = self.normalized(candidates, query)
            return self.scores(c, q, temporal=self.temporal)
