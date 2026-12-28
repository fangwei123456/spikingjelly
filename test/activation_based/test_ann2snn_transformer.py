import copy
from collections import namedtuple

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton  # noqa: F401

    _TRITON_AVAILABLE = True
except (ImportError, OSError):
    _TRITON_AVAILABLE = False

from spikingjelly.activation_based import base, functional, neuron, surrogate
from spikingjelly.activation_based.ann2snn import (
    Converter,
    ModuleConverter,
    SpikeZIPTFQANNRecipe,
    STATransformerRecipe,
    TransformerTDEquivalentRecipe,
)
from spikingjelly.activation_based.ann2snn.operators import (
    TDGELU,
    SNNMatrixOperator,
    TDConv2d,
    TDLayerNorm,
    TDLinear,
    TDMultiheadAttention,
    TDRMSNorm,
    TDScaledDotProductAttention,
    TDSiLU,
    TDSoftmax,
)
from spikingjelly.activation_based.ann2snn.recipes.spikezip_qann import (
    SpikeZIPConv2d,
    SpikeZIPEmbedding,
    SpikeZIPLayerNorm,
    SpikeZIPLinear,
    SpikeZIPRobertaSelfAttention,
    SpikeZIPSoftmax,
    SpikeZIPViTSelfAttention,
)
from spikingjelly.activation_based.ann2snn.recipes.sta_transformer import (
    _STATIC_TENSOR_KWARGS,
    _STAConstant,
    _STASpikeEncoder,
)
from spikingjelly.activation_based.neuron import STBIFNode

TinyModelOutput = namedtuple("TinyModelOutput", ["logits", "hidden"])


def _first_real_then_zero_sequence(x: torch.Tensor, time_steps: int) -> torch.Tensor:
    steps = [x]
    steps.extend(torch.zeros_like(x) for _ in range(time_steps - 1))
    return torch.stack(steps, dim=0)


def _sequence_value(value, time_steps: int, preserve_tensor: bool = False):
    if torch.is_tensor(value):
        if not preserve_tensor and not value.is_floating_point():
            raise TypeError("Test helper only sequences floating data tensors.")
        return (
            value
            if preserve_tensor
            else _first_real_then_zero_sequence(value, time_steps)
        )
    if isinstance(value, tuple):
        items = [_sequence_value(x, time_steps, preserve_tensor) for x in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_sequence_value(x, time_steps, preserve_tensor) for x in value]
    if isinstance(value, dict):
        return {
            key: _sequence_value(
                x,
                time_steps,
                preserve_tensor=preserve_tensor or key in _STATIC_TENSOR_KWARGS,
            )
            for key, x in value.items()
        }
    return value


def _sequence_inputs(converted: nn.Module, *args, **kwargs):
    time_steps = converted.time_steps
    return (
        tuple(_sequence_value(arg, time_steps) for arg in args),
        _sequence_value(kwargs, time_steps),
    )


def _slice_step_value(value, step: int, preserve_tensor: bool = False):
    if torch.is_tensor(value):
        return value if preserve_tensor else value[step]
    if isinstance(value, tuple):
        items = [_slice_step_value(x, step, preserve_tensor) for x in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_slice_step_value(x, step, preserve_tensor) for x in value]
    if isinstance(value, dict):
        return {
            key: _slice_step_value(x, step, preserve_tensor) for key, x in value.items()
        }
    return value


def _run_converted_step_loop(converted: nn.Module, *args, **kwargs):
    functional.set_step_mode(converted, "s")
    functional.reset_net(converted)
    seq_args, seq_kwargs = _sequence_inputs(converted, *args, **kwargs)
    outputs = []
    for step in range(converted.time_steps):
        step_args = tuple(_slice_step_value(arg, step) for arg in seq_args)
        step_kwargs = {
            key: _slice_step_value(
                value,
                step,
                preserve_tensor=key in _STATIC_TENSOR_KWARGS,
            )
            for key, value in seq_kwargs.items()
        }
        outputs.append(converted(*step_args, **step_kwargs))
    return torch.stack(outputs, dim=0)


def _run_converted_multistep(converted: nn.Module, *args, **kwargs):
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    seq_args, seq_kwargs = _sequence_inputs(converted, *args, **kwargs)
    return converted(*seq_args, **seq_kwargs)


def _sum_time_value(value):
    if torch.is_tensor(value):
        return value.sum(dim=0)
    if isinstance(value, tuple):
        items = [_sum_time_value(x) for x in value]
        return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
    if isinstance(value, list):
        return [_sum_time_value(x) for x in value]
    if isinstance(value, dict):
        return {key: _sum_time_value(x) for key, x in value.items()}
    if value is None:
        return None
    raise TypeError("Test helper can only sum tensor outputs.")


def _run_converted_readout(converted: nn.Module, *args, **kwargs):
    return _sum_time_value(_run_converted_multistep(converted, *args, **kwargs))


def _sequence_kwargs_first_real_then_zero(converted: nn.Module, **kwargs):
    seq_kwargs = {}
    for key, value in kwargs.items():
        if torch.is_tensor(value) and value.is_floating_point():
            seq_kwargs[key] = _first_real_then_zero_sequence(
                value,
                converted.time_steps,
            )
        else:
            seq_kwargs[key] = value
    return seq_kwargs


def _run_transformer_td_equivalent_static_mask_step_loop(
    converted: nn.Module,
    embedding_output: torch.Tensor,
    extended_attention_mask: torch.Tensor,
) -> torch.Tensor:
    functional.set_step_mode(converted, "s")
    functional.reset_net(converted)
    embedding_seq = _first_real_then_zero_sequence(
        embedding_output,
        converted.time_steps,
    )
    return torch.stack(
        [
            converted(embedding_t, extended_attention_mask)
            for embedding_t in embedding_seq
        ],
        dim=0,
    )


def _assert_converted_readout_matches_ann(
    converted: nn.Module,
    model: nn.Module,
    *args,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    **kwargs,
) -> None:
    assert torch.allclose(
        _run_converted_readout(converted, *args, **kwargs),
        model(*args, **kwargs),
        atol=atol,
        rtol=rtol,
    )


class _TinyBertSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 8, num_heads: int = 2) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.softmax = nn.Softmax(dim=-1)
        self.out = nn.Linear(hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        extended_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        query = self._transpose_for_scores(self.query(hidden_states))
        key = self._transpose_for_scores(self.key(hidden_states))
        value = self._transpose_for_scores(self.value(hidden_states))
        scores = torch.matmul(query, key.transpose(-1, -2))
        scores = scores / (self.head_dim**0.5)
        scores = scores + extended_attention_mask
        probs = self.softmax(scores)
        context = torch.matmul(probs, value)
        context = context.permute(0, 2, 1, 3).reshape(
            hidden_states.shape[0],
            hidden_states.shape[1],
            self.hidden_size,
        )
        return self.norm(F.gelu(self.out(context)) + hidden_states)


class _TinyBertSST2FromEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _TinyBertSelfAttention()
        self.pooler = nn.Sequential(nn.Linear(8, 8), nn.Tanh())
        self.classifier = nn.Linear(8, 2)

    def forward(
        self,
        embedding_output: torch.Tensor,
        extended_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.attention(embedding_output, extended_attention_mask)
        pooled = self.pooler(hidden[:, 0])
        return self.classifier(pooled)


class _TinyPositiveDimSoftmax(nn.Module):
    def __init__(self, dim: int = 1) -> None:
        super().__init__()
        self.softmax = nn.Softmax(dim=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax(x)


class _TinyFunctionalSoftmax(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(x, dim=1)


class _TinyKeywordFunctionalSoftmax(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(input=x, dim=1)


class _TinyTensorSoftmax(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.softmax(dim=1)


class _TinyFunctionalTanh(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)


class _TinyKeywordFunctionalTanh(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(input=x)


class _TinyNegativeDimSoftmax(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax(x)


class _TinyUnsupportedBertBranch(nn.Module):
    def forward(self, embedding_output: torch.Tensor) -> torch.Tensor:
        return embedding_output.masked_fill(embedding_output < 0, 0.0)


def test_transformer_td_equivalent_recipe_converts_tiny_bert_like_block():
    torch.manual_seed(251)
    model = _TinyBertSST2FromEmbeddings().eval()
    embedding_output = torch.randn(3, 5, 8)
    attention_mask = torch.tensor(
        [[1, 1, 1, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]],
        dtype=torch.float32,
    )
    extended_attention_mask = (1.0 - attention_mask[:, None, None, :]) * -10000.0

    converted = (
        Converter(
            recipe=TransformerTDEquivalentRecipe(time_steps=4),
            device="cpu",
        )
        .convert(model)
        .eval()
    )

    assert converted.time_steps == 4
    assert converted.ann2snn_recipe == "transformer_td_equivalent"
    assert any(isinstance(module, TDLinear) for module in converted.modules())
    assert any(isinstance(module, TDLayerNorm) for module in converted.modules())
    assert any(isinstance(module, TDGELU) for module in converted.modules())
    assert any(isinstance(module, TDSoftmax) for module in converted.modules())
    assert any(isinstance(module, SNNMatrixOperator) for module in converted.modules())

    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    embedding_seq = _first_real_then_zero_sequence(
        embedding_output,
        converted.time_steps,
    )
    y_seq = converted(embedding_seq, extended_attention_mask)
    assert torch.allclose(
        y_seq.sum(dim=0),
        model(embedding_output, extended_attention_mask),
        atol=1e-5,
        rtol=1e-5,
    )

    y_loop = _run_transformer_td_equivalent_static_mask_step_loop(
        converted,
        embedding_output,
        extended_attention_mask,
    )
    assert torch.allclose(y_loop, y_seq, atol=1e-5, rtol=1e-5)


def test_transformer_td_equivalent_recipe_accepts_static_attention_mask_contract():
    torch.manual_seed(252)
    model = _TinyBertSST2FromEmbeddings().eval()
    embedding_output = torch.randn(2, 4, 8)
    masks = (
        torch.zeros(2, 1, 1, 4),
        torch.tensor(
            [[[[0.0, 0.0, -10000.0, -10000.0]]], [[[0.0, 0.0, 0.0, -10000.0]]]]
        ),
    )
    converted = (
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=4))
        .convert(model)
        .eval()
    )

    for extended_attention_mask in masks:
        embedding_seq = _first_real_then_zero_sequence(
            embedding_output,
            converted.time_steps,
        )
        functional.set_step_mode(converted, "m")
        functional.reset_net(converted)
        y_seq = converted(embedding_seq, extended_attention_mask)
        assert torch.allclose(
            y_seq.sum(dim=0),
            model(embedding_output, extended_attention_mask),
            atol=1e-5,
            rtol=1e-5,
        )

        y_loop = _run_transformer_td_equivalent_static_mask_step_loop(
            converted,
            embedding_output,
            extended_attention_mask,
        )
        assert torch.allclose(y_loop, y_seq, atol=1e-5, rtol=1e-5)


def test_transformer_td_equivalent_recipe_reset_repeats_outputs():
    torch.manual_seed(252)
    model = _TinyBertSST2FromEmbeddings().eval()
    converted = (
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=3))
        .convert(model)
        .eval()
    )
    embedding_output = torch.randn(2, 4, 8)
    extended_attention_mask = torch.zeros(2, 1, 1, 4)
    kwargs = _sequence_kwargs_first_real_then_zero(
        converted,
        embedding_output=embedding_output,
        extended_attention_mask=extended_attention_mask,
    )

    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    first = converted(**kwargs)
    functional.reset_net(converted)
    second = converted(**kwargs)

    assert torch.allclose(first, second, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "model",
    [
        _TinyPositiveDimSoftmax(),
        _TinyFunctionalSoftmax(),
        _TinyKeywordFunctionalSoftmax(),
        _TinyTensorSoftmax(),
    ],
)
def test_transformer_td_equivalent_softmax_shifts_positive_dim(model):
    x = torch.randn(3, 5)
    converted = (
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=4))
        .convert(model.eval())
        .eval()
    )

    td_softmax = next(
        module for module in converted.modules() if isinstance(module, TDSoftmax)
    )
    assert td_softmax.dim == 2

    x_seq = _first_real_then_zero_sequence(x, converted.time_steps)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_seq = converted(x_seq)

    assert torch.allclose(
        y_seq.sum(dim=0),
        model(x),
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "model",
    [
        _TinyFunctionalTanh(),
        _TinyKeywordFunctionalTanh(),
    ],
)
def test_transformer_td_equivalent_functional_tanh_matches_ann(model):
    x = torch.randn(3, 5)
    converted = (
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=4))
        .convert(model.eval())
        .eval()
    )

    assert any(module.__class__.__name__ == "_TDTanh" for module in converted.modules())

    x_seq = _first_real_then_zero_sequence(x, converted.time_steps)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_seq = converted(x_seq)

    assert torch.allclose(
        y_seq.sum(dim=0),
        model(x),
        atol=1e-6,
        rtol=1e-6,
    )


def test_transformer_td_equivalent_softmax_preserves_negative_dim():
    model = _TinyNegativeDimSoftmax().eval()
    x = torch.randn(3, 5)
    converted = (
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=4))
        .convert(model)
        .eval()
    )

    td_softmax = next(
        module for module in converted.modules() if isinstance(module, TDSoftmax)
    )
    assert td_softmax.dim == -1

    x_seq = _first_real_then_zero_sequence(x, converted.time_steps)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_seq = converted(x_seq)

    assert torch.allclose(
        y_seq.sum(dim=0),
        model(x),
        atol=1e-6,
        rtol=1e-6,
    )


def test_transformer_td_equivalent_recipe_rejects_invalid_options():
    with pytest.raises(ValueError, match="time_steps"):
        TransformerTDEquivalentRecipe(time_steps=0).validate(None)
    with pytest.raises(ValueError, match="time_steps"):
        TransformerTDEquivalentRecipe(time_steps=-1).validate(None)
    with pytest.raises(ValueError, match="time_steps"):
        TransformerTDEquivalentRecipe(time_steps=True).validate(None)


def test_transformer_td_equivalent_recipe_rejects_unsupported_tensor_branch():
    model = _TinyUnsupportedBertBranch().eval()
    with pytest.raises(ValueError, match="unsupported|does not support"):
        Converter(recipe=TransformerTDEquivalentRecipe(time_steps=2)).convert(model)


class _TinySpikeZIPQuantizer(nn.Module):
    def __init__(
        self,
        level: int = 8,
        sym: bool = True,
        scale: float = 0.25,
    ) -> None:
        super().__init__()
        self.level = level
        self.sym = sym
        self.s = nn.Parameter(torch.tensor(float(scale)))
        if sym:
            self.pos_max = torch.tensor(level // 2 - 1)
            self.neg_min = torch.tensor(-level // 2)
        else:
            self.pos_max = torch.tensor(level - 1)
            self.neg_min = torch.tensor(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = torch.floor(x / self.s + 0.5)
        q = torch.clamp(q, min=float(self.neg_min), max=float(self.pos_max))
        return q * self.s


class _TinyQRobertaSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 8, num_heads: int = 2, level: int = 8):
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.query_quan = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.key_quan = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.value_quan = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.attn_quan = _TinySpikeZIPQuantizer(level=level, sym=False, scale=0.125)
        self.after_attn_quan = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.dropout = nn.Dropout(0.0)
        self.position_embedding_type = "absolute"
        self.is_decoder = False

    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return x.view(shape).permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        head_mask: torch.Tensor | None = None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions: bool = False,
    ):
        del encoder_hidden_states, encoder_attention_mask, past_key_value
        query_layer = self.transpose_for_scores(
            self.query_quan(self.query(hidden_states))
        )
        key_layer = self.transpose_for_scores(self.key_quan(self.key(hidden_states)))
        value_layer = self.transpose_for_scores(
            self.value_quan(self.value(hidden_states))
        )
        scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        scores = scores / (self.attention_head_size**0.5)
        if attention_mask is not None:
            scores = scores + attention_mask
        attention_probs = F.softmax(scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        attention_probs = self.attn_quan(attention_probs)
        if head_mask is not None:
            attention_probs = attention_probs * head_mask
        context = torch.matmul(attention_probs, value_layer)
        context = self.after_attn_quan(context)
        context = context.permute(0, 2, 1, 3).contiguous()
        context = context.view(context.size()[:-2] + (self.all_head_size,))
        return (context, attention_probs) if output_attentions else (context,)


class _TinyQViTSelfAttention(nn.Module):
    def __init__(self, hidden_size: int = 8, num_heads: int = 2, level: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.level = level
        self.is_softmax = True
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.quan_q = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.quan_k = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.quan_v = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.quan_proj = _TinySpikeZIPQuantizer(level=level, sym=True)
        self.proj_drop = nn.Dropout(0.0)
        self.attn_quan = _TinySpikeZIPQuantizer(
            level=level,
            sym=False,
            scale=0.125,
        )
        self.after_attn_quan = _TinySpikeZIPQuantizer(level=level, sym=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch_size,
            seq_len,
            3,
            self.num_heads,
            self.head_dim,
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        query = self.quan_q(query)
        key = self.quan_k(key)
        value = self.quan_v(value)
        attention = (query * self.scale) @ key.transpose(-2, -1)
        attention = attention.softmax(dim=-1)
        attention = self.attn_quan(attention)
        attention = self.attn_drop(attention)
        x = attention @ value
        x = self.after_attn_quan(x)
        x = x.transpose(1, 2).reshape(batch_size, seq_len, channels)
        x = self.proj(x)
        x = self.proj_drop(x)
        return self.quan_proj(x)


class _TinySpikeZIPQANNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.attention = _TinyQRobertaSelfAttention()
        self.norm = nn.LayerNorm(8)
        self.classifier = nn.Linear(8, 2)

    def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor | None = None):
        hidden = self.embedding(tokens)
        hidden = self.attention(hidden, attention_mask=attention_mask)[0]
        hidden = self.norm(hidden)
        return self.classifier(hidden[:, 0])


class _TinySpikeZIPNestedLinearQANNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.attention = _TinyQRobertaSelfAttention(level=8)
        self.norm = nn.LayerNorm(8)
        self.head = nn.Sequential(nn.Linear(8, 2))

    def forward(self, tokens: torch.Tensor, attention_mask: torch.Tensor | None = None):
        hidden = self.embedding(tokens)
        hidden = self.attention(hidden, attention_mask=attention_mask)[0]
        hidden = self.norm(hidden)
        return self.head(hidden[:, 0])


class _TinySpikeZIPViTQANNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, 8))
        self.attn = _TinyQViTSelfAttention()
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(hidden.shape[0], -1, -1)
        hidden = torch.cat((cls, hidden), dim=1)
        hidden = hidden + self.pos_embed
        hidden = hidden + self.attn(self.norm(hidden))
        return self.head(self.norm(hidden)[:, 0])


class _TinySpikeZIPViTBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(8)
        self.attn = _TinyQViTSelfAttention()
        self.norm2 = nn.LayerNorm(8)
        self.mlp = nn.Sequential(
            nn.Linear(8, 16),
            _TinySpikeZIPQuantizer(level=8, sym=False, scale=0.25),
            nn.ReLU(),
            nn.Linear(16, 8),
            _TinySpikeZIPQuantizer(level=8, sym=True, scale=0.25),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _TinySpikeZIPViTBlocksQANNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, 8))
        self.pos_drop = nn.Identity()
        self.blocks = nn.Sequential(_TinySpikeZIPViTBlock())
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.patch_embed(x)
        if hidden.dim() == 4:
            hidden = hidden.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(hidden.shape[0], -1, -1)
        hidden = torch.cat((cls, hidden), dim=1)
        hidden = self.pos_drop(hidden + self.pos_embed)
        hidden = self.blocks(hidden)
        hidden = self.norm(hidden)
        return self.head(hidden[:, 0])


class _TinyPatchEmbedWithNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.norm = nn.LayerNorm(8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).flatten(2).transpose(1, 2)
        return self.norm(x)


class _TinyIncompleteSpikeZIPViTQANNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.pos_embed = nn.Parameter(torch.zeros(1, 5, 8))
        self.head = nn.Linear(8, 3)


def test_spikezip_stbif_matches_quantizer_accumulation():
    quantizer = _TinySpikeZIPQuantizer(level=8, sym=True, scale=0.25)
    neuron = STBIFNode.from_quantizer(quantizer)
    x = torch.tensor([[-0.75, -0.2, 0.3, 0.9]])
    expected = quantizer(x)
    accumulated = None
    for step in range(16):
        delta = x if step == 0 else torch.zeros_like(x)
        out = neuron(delta)
        assert set(torch.unique(out).tolist()).issubset({-0.25, 0.0, 0.25})
        accumulated = out if accumulated is None else accumulated + out
    assert torch.allclose(accumulated, expected)


def test_spikezip_stbif_state_follows_module_dtype():
    quantizer = _TinySpikeZIPQuantizer(level=8, sym=True, scale=0.25)
    neuron = STBIFNode.from_quantizer(quantizer)
    x = torch.randn(2, 3, dtype=torch.float32)
    neuron(x)

    neuron.to(torch.float64)
    y = neuron(x.to(torch.float64))

    assert y.dtype == torch.float64
    assert neuron.q.dtype == torch.float64
    assert neuron.acc_q.dtype == torch.float64


def test_spikezip_stbif_explicit_state_and_reset():
    neuron = STBIFNode(1.0, level=8, sym=True)
    x = torch.tensor([0.75])
    (out,), states = neuron.functional_forward((x,), (None, None))
    q, acc_q = states
    torch.testing.assert_close(out, torch.tensor([1.0]))
    torch.testing.assert_close(q, torch.tensor([0.25]))
    torch.testing.assert_close(acc_q, torch.tensor([1.0]))
    (correction,), _ = neuron.functional_forward((torch.tensor([-0.5]),), states)
    torch.testing.assert_close(correction, torch.tensor([-1.0]))

    torch.testing.assert_close(neuron(x), out)
    neuron.reset()
    torch.testing.assert_close(neuron(x), out)


@pytest.mark.parametrize("sym", [False, True])
@pytest.mark.parametrize(
    "x",
    [
        torch.randn(3, 5) * 0.2,
        torch.tensor([[2.0, -2.0, 0.5, -0.5, 0.0]]).repeat(3, 1),
    ],
)
def test_spikezip_stbif_optimized_torch_matches_single_step_reference(sym, x):
    quantizer = _TinySpikeZIPQuantizer(level=8, sym=sym, scale=0.25)
    time_steps = 16
    x_seq = _first_real_then_zero_sequence(x, time_steps=time_steps)
    if not sym:
        x_seq = x_seq.clamp(min=0.0)

    reference = STBIFNode.from_quantizer(quantizer)
    loop_seq = torch.stack([reference.single_step_forward(x_t) for x_t in x_seq], dim=0)
    loop_q = reference.q.clone()
    loop_acc_q = reference.acc_q.clone()

    neuron = STBIFNode.from_quantizer(quantizer)
    functional.set_step_mode(neuron, "m")
    y_seq = neuron(x_seq)

    assert torch.allclose(y_seq, loop_seq, atol=1e-6, rtol=1e-6)
    assert torch.allclose(neuron.q, loop_q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(neuron.acc_q, loop_acc_q, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        neuron.accumulated, reference.accumulated, atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("level", [0, True])
def test_spikezip_stbif_rejects_invalid_level(level):
    with pytest.raises(ValueError, match="level must be >= 2"):
        STBIFNode(0.25, level=level, sym=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("time_steps", [8, 64])
def test_spikezip_stbif_cuda_matches_torch(dtype, time_steps):
    quantizer = _TinySpikeZIPQuantizer(level=8, sym=True, scale=0.25)
    x = (torch.randn(7, 13, device="cuda", dtype=dtype) * 0.2).contiguous()
    x_seq = _first_real_then_zero_sequence(x, time_steps=time_steps)

    torch_neuron = STBIFNode.from_quantizer(quantizer)
    functional.set_step_mode(torch_neuron, "m")
    torch_seq = torch_neuron(x_seq.cpu())

    cuda_neuron = STBIFNode.from_quantizer(quantizer).cuda()
    functional.set_step_mode(cuda_neuron, "m")
    cuda_seq = cuda_neuron(x_seq)

    assert torch.allclose(cuda_seq.cpu(), torch_seq, atol=1e-3, rtol=1e-3)
    assert torch.allclose(cuda_neuron.q.cpu(), torch_neuron.q, atol=1e-3, rtol=1e-3)
    assert torch.equal(cuda_neuron.acc_q.cpu(), torch_neuron.acc_q)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_spikezip_stbif_cuda_avoids_device_scalar_read():
    from spikingjelly.activation_based.functional import neuron_implementation

    if (
        neuron_implementation("stbif", torch.device("cuda"))["implementation"]
        != "triton"
    ):
        pytest.skip("selected CUDA implementation is not Triton")
    neuron = STBIFNode(0.25, level=8, sym=True, step_mode="m").cuda()
    x_seq = torch.randn(8, 7, 13, device="cuda")

    neuron(x_seq)
    neuron.reset()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        neuron(x_seq)

    operation_names = {event.key for event in profile.key_averages()}
    assert "aten::item" not in operation_names
    assert "aten::_local_scalar_dense" not in operation_names


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_spikezip_stbif_single_step_cuda_matches_torch(dtype):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support bfloat16")
    quantizer = _TinySpikeZIPQuantizer(level=8, sym=True, scale=0.25)
    normalized_levels = torch.tensor(
        [-0.75, -0.25, 0.25, 0.75],
        device="cuda",
        dtype=dtype,
    )
    level_indices = torch.arange(8 * 7 * 13, device="cuda").reshape(8, 7, 13)
    x_seq = normalized_levels[level_indices % normalized_levels.numel()] * 0.25
    torch_neuron = STBIFNode.from_quantizer(quantizer)
    cuda_neuron = STBIFNode.from_quantizer(quantizer).cuda()

    torch_out = torch.stack([torch_neuron(x) for x in x_seq.cpu()])
    cuda_out = torch.stack([cuda_neuron(x) for x in x_seq])

    assert torch.allclose(cuda_out.cpu(), torch_out, atol=1e-3, rtol=1e-3)
    state_tol = {
        torch.float32: 1e-6,
        torch.float16: 5e-3,
        torch.bfloat16: 2e-2,
    }[dtype]
    assert torch.allclose(
        cuda_neuron.q.cpu(), torch_neuron.q, atol=state_tol, rtol=state_tol
    )
    assert torch.equal(cuda_neuron.acc_q.cpu(), torch_neuron.acc_q)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_spikezip_stbif_rounds_initial_count_half_to_even(device):
    x = torch.zeros(4, 6, device=device)
    q = torch.full_like(x[0], 0.5)
    acc_q = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], device=device)
    parameters = tuple(torch.tensor(v, device=device) for v in (0.1, 10.0, -10.0))

    out, q_next, acc_next = functional.stbif_multi_step(x, q, acc_q, *parameters)

    torch.testing.assert_close(out, torch.zeros_like(x))
    torch.testing.assert_close(q_next, q)
    torch.testing.assert_close(
        acc_next, torch.tensor([0.0, 2.0, 2.0, 0.0, -2.0, -2.0], device=device)
    )
    torch.testing.assert_close(
        acc_q, torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], device=device)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_step_stbif_rejects_non_scalar_parameters():
    for parameter in ("q_threshold", "pos_max", "neg_min"):
        inputs = {
            "q_threshold": torch.tensor(0.1, device="cuda"),
            "pos_max": torch.tensor(10.0, device="cuda"),
            "neg_min": torch.tensor(-10.0, device="cuda"),
        }
        inputs[parameter] = torch.ones(2, device="cuda")

        with pytest.raises(ValueError, match="must be scalar tensors"):
            functional.stbif_multi_step(
                torch.zeros(1, 2, device="cuda"),
                torch.zeros(2, device="cuda"),
                torch.zeros(2, device="cuda"),
                **inputs,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_step_stbif_rejects_mismatched_state():
    for state_name in ("q", "acc_q"):
        for invalid_state in (
            torch.zeros(1, 2, device="cuda"),
            torch.zeros(2, dtype=torch.float64, device="cuda"),
        ):
            states = {
                "q": torch.zeros(2, device="cuda"),
                "acc_q": torch.zeros(2, device="cuda"),
            }
            states[state_name] = invalid_state

            with pytest.raises(ValueError, match="shape, dtype, and device"):
                functional.stbif_multi_step(
                    torch.zeros(1, 2, device="cuda"),
                    **states,
                    q_threshold=torch.tensor(0.1, device="cuda"),
                    pos_max=torch.tensor(10.0, device="cuda"),
                    neg_min=torch.tensor(-10.0, device="cuda"),
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_step_stbif_rejects_mismatched_state_device():
    for state_name in ("q", "acc_q"):
        states = {"q": torch.zeros(2), "acc_q": torch.zeros(2)}
        states[state_name] = states[state_name].cuda()

        with pytest.raises(ValueError, match="shape, dtype, and device"):
            functional.stbif_multi_step(
                torch.zeros(1, 2),
                **states,
                q_threshold=torch.tensor(0.1),
                pos_max=torch.tensor(10.0),
                neg_min=torch.tensor(-10.0),
            )


def test_spikezip_linear_is_tdlinear_with_distributed_bias():
    torch.manual_seed(276)
    source = nn.Linear(4, 3).eval()
    spike = SpikeZIPLinear(source, level=4, bias_steps=4).eval()
    td = TDLinear(4, 3, bias=False).eval()
    with torch.no_grad():
        td.weight.copy_(source.weight)
    x = torch.randn(2, 4) * 0.2
    x_seq = _first_real_then_zero_sequence(x, time_steps=6)

    functional.set_step_mode(spike, "m")
    spike_seq = spike(x_seq)
    td_seq = td(x_seq)
    expected_bias = source.bias.view(1, 1, -1) / 4
    expected_seq = td_seq.clone()
    expected_seq[:4] = expected_seq[:4] + expected_bias

    assert torch.allclose(spike_seq, expected_seq, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        spike_seq.cumsum(dim=0)[3],
        source(x),
        atol=1e-6,
        rtol=1e-6,
    )
    functional.set_step_mode(spike, "s")
    spike.reset()
    loop_seq = torch.stack([spike(step) for step in x_seq], dim=0)
    assert torch.allclose(spike_seq, loop_seq, atol=1e-6, rtol=1e-6)


def test_spikezip_linear_casts_single_step_bias_to_output_dtype():
    source = nn.Linear(4, 3).eval()
    spike = SpikeZIPLinear(source, level=4, bias_steps=4).eval()
    spike.spikezip_bias.data = spike.spikezip_bias.data.to(torch.float64)
    x = torch.randn(2, 4, dtype=torch.float32) * 0.2

    y = spike(x)

    assert y.dtype == x.dtype


def test_spikezip_rejects_invalid_counter_and_partial_neuron_state():
    embedding = SpikeZIPEmbedding(nn.Embedding(4, 2))
    with pytest.raises(TypeError, match="counter"):
        embedding.functional_forward((torch.tensor([1]),), (None,))
    node = STBIFNode(1.0, level=8, sym=True)
    x = torch.ones(2, 3)
    for bad in ((x, None), (None, x)):
        with pytest.raises(TypeError, match="acc_q"):
            node.functional_forward((x,), bad)


def test_spikezip_embedding_multi_step_matches_single_step_loop():
    torch.manual_seed(281)
    source = nn.Embedding(12, 5).eval()
    x = torch.tensor([[1, 2, 3], [4, 5, 6]])
    x_seq = torch.zeros(4, *x.shape, dtype=x.dtype)
    x_seq[0] = x

    multi = SpikeZIPEmbedding(copy.deepcopy(source)).eval()
    functional.set_step_mode(multi, "m")
    y_seq = multi(x_seq)

    single = SpikeZIPEmbedding(copy.deepcopy(source)).eval()
    loop_seq = torch.stack([single(step) for step in x_seq], dim=0)

    assert torch.allclose(y_seq, loop_seq)
    assert torch.allclose(y_seq[0], source(x))
    assert torch.count_nonzero(y_seq[1:]) == 0
    assert torch.count_nonzero(multi(x_seq)) == 0


def test_spikezip_embedding_single_step_zero_shape_tracks_current_input():
    source = nn.Embedding(12, 5).eval()
    spike = SpikeZIPEmbedding(copy.deepcopy(source)).eval()
    spike(torch.tensor([[1, 2, 3], [4, 5, 6]]))

    y = spike(torch.tensor([[7, 8]]))

    assert y.shape == (1, 2, 5)
    assert torch.count_nonzero(y) == 0
    assert spike.t == 1


def test_spikezip_recipe_infers_attention_level_from_quantizer_bounds():
    attention = _TinyQRobertaSelfAttention(level=8).eval()
    delattr(attention.query_quan, "level")
    delattr(attention.key_quan, "level")
    delattr(attention.value_quan, "level")

    assert SpikeZIPTFQANNRecipe._level_from_qann(attention) == 8


def test_spikezip_conv2d_is_tdconv2d_with_distributed_bias():
    torch.manual_seed(277)
    source = nn.Conv2d(3, 5, kernel_size=3, padding=1).eval()
    spike = SpikeZIPConv2d(source, level=4, bias_steps=4).eval()
    td = TDConv2d(3, 5, kernel_size=3, padding=1, bias=False).eval()
    with torch.no_grad():
        td.weight.copy_(source.weight)
    x = torch.randn(2, 3, 6, 6) * 0.2
    x_seq = _first_real_then_zero_sequence(x, time_steps=6)

    functional.set_step_mode(spike, "m")
    spike_seq = spike(x_seq)
    td_seq = td(x_seq)
    expected_bias = source.bias.view(1, 1, -1, 1, 1) / 4
    expected_seq = td_seq.clone()
    expected_seq[:4] = expected_seq[:4] + expected_bias

    assert torch.allclose(spike_seq, expected_seq, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        spike_seq.cumsum(dim=0)[3],
        source(x),
        atol=1e-6,
        rtol=1e-6,
    )
    functional.set_step_mode(spike, "s")
    spike.reset()
    loop_seq = torch.stack([spike(step) for step in x_seq], dim=0)
    assert torch.allclose(spike_seq, loop_seq, atol=1e-6, rtol=1e-6)


def test_spikezip_softmax_and_layernorm_match_qann_ops():
    torch.manual_seed(270)
    x = torch.randn(2, 4, 8)
    x_steps = [x] + [torch.zeros_like(x) for _ in range(15)]
    softmax = SpikeZIPSoftmax(dim=-1)
    softmax_acc = sum(softmax(step) for step in x_steps)
    assert torch.allclose(softmax_acc, F.softmax(x, dim=-1), atol=1e-6, rtol=1e-6)

    source_ln = nn.LayerNorm(8).eval()
    spike_ln = SpikeZIPLayerNorm(source_ln)
    ln_acc = sum(spike_ln(step) for step in x_steps)
    assert torch.allclose(ln_acc, source_ln(x), atol=1e-6, rtol=1e-6)


def test_spikezip_softmax_layernorm_single_step_matches_multi_step_td():
    torch.manual_seed(278)
    x_seq = torch.randn(5, 2, 4, 8) * 0.2
    source_ln = nn.LayerNorm(8).eval()
    spike_ln = SpikeZIPLayerNorm(source_ln).eval()
    td_ln = TDLayerNorm(8).eval()
    with torch.no_grad():
        td_ln.weight.copy_(source_ln.weight)
        td_ln.bias.copy_(source_ln.bias)

    functional.set_step_mode(spike_ln, "m")
    spike_ln_seq = spike_ln(x_seq)
    functional.set_step_mode(spike_ln, "s")
    spike_ln.reset()
    spike_ln_loop = torch.stack([spike_ln(x) for x in x_seq], dim=0)
    assert torch.allclose(spike_ln_seq, spike_ln_loop, atol=1e-6, rtol=1e-6)
    assert torch.allclose(spike_ln_seq, td_ln(x_seq), atol=1e-6, rtol=1e-6)

    spike_softmax = SpikeZIPSoftmax(dim=-1).eval()
    td_softmax = TDSoftmax(dim=-1).eval()
    functional.set_step_mode(spike_softmax, "m")
    spike_softmax_seq = spike_softmax(x_seq)
    functional.set_step_mode(spike_softmax, "s")
    spike_softmax.reset()
    spike_softmax_loop = torch.stack([spike_softmax(x) for x in x_seq], dim=0)
    assert torch.allclose(
        spike_softmax_seq,
        spike_softmax_loop,
        atol=1e-6,
        rtol=1e-6,
    )
    assert torch.allclose(
        spike_softmax_seq,
        td_softmax(x_seq),
        atol=1e-6,
        rtol=1e-6,
    )


@torch.inference_mode()
@pytest.mark.parametrize("family", ["roberta", "vit"])
def test_spikezip_attention_explicit_replay(family):
    torch.manual_seed(277)
    if family == "roberta":
        op = SpikeZIPRobertaSelfAttention(_TinyQRobertaSelfAttention(), 8)
        kwargs = {"attention_mask": torch.randn(2, 1, 1, 5), "output_attentions": True}
    else:
        op = SpikeZIPViTSelfAttention(_TinyQViTSelfAttention(), 8)
        kwargs = {}
    op.eval()
    run = op.functional_forward
    x = torch.randn(2, 5, 8) * 0.2
    initial = tuple(base.extract_memories(op))
    with pytest.raises(ValueError, match="set_step_mode"):
        op(x.unsqueeze(0), **kwargs)
    assert tuple(base.extract_memories(op)) == initial
    expected = op(x, **kwargs)
    saved = tuple(base.extract_memories(op))
    invalid = (
        [(1, [saved[1]]), (20, 0.5), (0, torch.tensor(1)), (3, None), (11, None)]
        if family == "roberta"
        else [(0, [saved[0]]), (18, 1), (2, False), (5, 1.5), (6, None)]
    )
    for i, value in invalid:
        malformed = list(saved)
        malformed[i] = value
        with pytest.raises(TypeError):
            run((x,), tuple(malformed), **kwargs)
    for _ in range(2):
        outputs, updated = run((x,), initial, **kwargs)
        torch.testing.assert_close(
            outputs, expected if isinstance(expected, tuple) else (expected,)
        )
        torch.testing.assert_close(updated, saved)
        assert all(a is b for a, b in zip(saved, base.memories(op)))
    op.reset()
    if family == "roberta":
        assert op.t == 0 and op.query.x_cum is not None
    else:
        assert op.qkv.x_cum is not None
    functional.reset_net(op)
    assert tuple(base.extract_memories(op)) == initial


@torch.inference_mode()
def test_spikezip_roberta_attention_matches_qann_accumulated_output():
    torch.manual_seed(271)
    qann = _TinyQRobertaSelfAttention().eval()
    snn = SpikeZIPRobertaSelfAttention(qann, level=8).eval()
    x = torch.randn(2, 5, 8) * 0.2
    attention_mask = torch.zeros(2, 1, 1, 5)
    qann_out = qann(x, attention_mask=attention_mask)[0]

    functional.reset_net(snn)
    accumulated = None
    for step in range(32):
        delta = x if step == 0 else torch.zeros_like(x)
        out = snn(delta, attention_mask=attention_mask)[0]
        accumulated = out if accumulated is None else accumulated + out
    assert torch.allclose(accumulated, qann_out, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_spikezip_roberta_attention_single_step_matches_multi_step():
    torch.manual_seed(279)
    qann = _TinyQRobertaSelfAttention().eval()
    snn = SpikeZIPRobertaSelfAttention(qann, level=8).eval()
    x_seq = _first_real_then_zero_sequence(torch.randn(2, 5, 8) * 0.2, 16)
    attention_mask = torch.zeros(2, 1, 1, 5)

    functional.set_step_mode(snn, "m")
    multi_seq = snn(x_seq, attention_mask=attention_mask)[0]
    functional.set_step_mode(snn, "s")
    functional.reset_net(snn)
    loop_seq = torch.stack(
        [snn(x, attention_mask=attention_mask)[0] for x in x_seq],
        dim=0,
    )

    assert torch.allclose(multi_seq, loop_seq, atol=1e-6, rtol=1e-6)


@torch.inference_mode()
def test_spikezip_roberta_attention_matches_qann_with_finite_mask():
    torch.manual_seed(273)
    qann = _TinyQRobertaSelfAttention().eval()
    snn = SpikeZIPRobertaSelfAttention(qann, level=8).eval()
    x = torch.randn(2, 5, 8) * 0.2
    attention_mask = torch.randn(2, 1, 1, 5) * 0.1
    qann_out = qann(x, attention_mask=attention_mask)[0]

    functional.reset_net(snn)
    accumulated = None
    for step in range(32):
        delta = x if step == 0 else torch.zeros_like(x)
        out = snn(delta, attention_mask=attention_mask)[0]
        accumulated = out if accumulated is None else accumulated + out
    assert torch.allclose(accumulated, qann_out, atol=1e-5, rtol=1e-5)


def test_spikezip_roberta_attention_rejects_head_mask():
    qann = _TinyQRobertaSelfAttention().eval()
    snn = SpikeZIPRobertaSelfAttention(qann, level=8).eval()
    x = torch.randn(2, 5, 8) * 0.2

    with pytest.raises(ValueError, match="head_mask"):
        snn(x, head_mask=torch.ones(1, 2, 1, 1))


@torch.inference_mode()
def test_spikezip_vit_attention_matches_qann_accumulated_output():
    torch.manual_seed(274)
    qann = _TinyQViTSelfAttention().eval()
    snn = SpikeZIPViTSelfAttention(qann, level=8).eval()
    x = torch.randn(2, 5, 8) * 0.2
    qann_out = qann(x)

    functional.reset_net(snn)
    accumulated = None
    for step in range(32):
        delta = x if step == 0 else torch.zeros_like(x)
        out = snn(delta)
        accumulated = out if accumulated is None else accumulated + out
    assert torch.allclose(accumulated, qann_out, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_spikezip_vit_attention_single_step_matches_multi_step():
    torch.manual_seed(280)
    qann = _TinyQViTSelfAttention().eval()
    snn = SpikeZIPViTSelfAttention(qann, level=8).eval()
    x_seq = _first_real_then_zero_sequence(torch.randn(2, 5, 8) * 0.2, 16)

    functional.set_step_mode(snn, "m")
    multi_seq = snn(x_seq)
    functional.set_step_mode(snn, "s")
    functional.reset_net(snn)
    loop_seq = torch.stack([snn(x) for x in x_seq], dim=0)

    assert torch.allclose(multi_seq, loop_seq, atol=1e-6, rtol=1e-6)


@torch.inference_mode()
def test_spikezip_qann_recipe_converts_tiny_roberta_classifier():
    torch.manual_seed(272)
    qann = _TinySpikeZIPQANNClassifier().eval()
    tokens = torch.randint(0, 16, (3, 5))
    attention_mask = torch.zeros(3, 1, 1, 5)
    expected = qann(tokens, attention_mask)
    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="roberta")
    ).convert(qann)

    assert converted.time_steps == 32
    assert converted.ann2snn_recipe == "spikezip_tf_qann"
    functional.set_step_mode(converted, "s")
    functional.reset_net(converted)
    sequence = torch.stack(
        [
            converted(tokens, attention_mask=attention_mask)
            for _ in range(converted.time_steps)
        ],
        dim=0,
    )
    actual = sequence.sum(dim=0)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_spikezip_qann_recipe_uses_global_level_for_nested_linear_bias():
    qann = _TinySpikeZIPNestedLinearQANNClassifier().eval()

    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="roberta")
    ).convert(qann)

    assert isinstance(converted.head[0], SpikeZIPLinear)
    assert converted.head[0].bias_steps == 8


def test_spikezip_qann_recipe_does_not_reuse_level_between_conversions():
    recipe = SpikeZIPTFQANNRecipe(time_steps=32, model_family="roberta")
    converter = ModuleConverter(recipe=recipe)

    quantized = converter.convert(_TinySpikeZIPNestedLinearQANNClassifier().eval())
    unquantized = converter.convert(nn.Sequential(nn.Linear(4, 3)).eval())

    assert quantized.head[0].bias_steps == 8
    assert isinstance(unquantized[0], SpikeZIPLinear)
    assert unquantized[0].bias_steps == 32


@torch.inference_mode()
def test_spikezip_qann_recipe_converts_tiny_vit_classifier():
    torch.manual_seed(275)
    qann = _TinySpikeZIPViTQANNClassifier().eval()
    images = torch.randn(2, 3, 4, 4) * 0.2
    expected = qann(images)
    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit")
    ).convert(qann)

    assert converted.time_steps == 32
    assert converted.model_family == "vit"
    assert converted.patch_embed.bias_steps == 8
    assert converted.head.bias_steps == 8
    assert converted.attn.qkv.bias_steps == 1
    assert converted.attn.proj.bias_steps == 1
    x_seq = _first_real_then_zero_sequence(images, converted.time_steps)
    functional.set_step_mode(converted, "m")
    sequence = converted(x_seq)
    actual = sequence.sum(dim=0)
    assert sequence.shape[0] == 32
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_spikezip_vit_replays_tokens_and_resumes_across_chunks():
    torch.manual_seed(277)
    qann = _TinySpikeZIPViTQANNClassifier().eval()
    qann.cls_token.normal_(0.0, 0.1)
    qann.pos_embed.normal_(0.0, 0.1)
    net = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=16, model_family="vit")
    ).convert(qann)
    x = _first_real_then_zero_sequence(torch.randn(2, 3, 4, 4) * 0.2, 16)
    run = base.to_functional_forward(net)
    initial = tuple(base.extract_memories(net))
    tokens = net._spikezip_tokens
    with pytest.raises(ValueError, match="non-empty"):
        tokens.multi_step_functional_forward(
            (x.new_empty(0, 2, 4, 8), net.cls_token, net.pos_embed), (0,)
        )
    out, state = run((x[0],), initial)
    replay, replay_state = run((x[0],), initial)
    torch.testing.assert_close((replay, replay_state), (out, state))
    functional.set_step_mode(net, "m")
    (tail,), _ = run((x[1:],), state)
    assert tuple(base.extract_memories(net)) == initial
    torch.testing.assert_close(torch.cat((out[0].unsqueeze(0), tail)), net(x))


@torch.inference_mode()
@pytest.mark.parametrize("family", ["roberta", "vit", "vit-no-softmax"])
def test_spikezip_attention_resumes_product_history(family):
    torch.manual_seed(277)
    if family == "roberta":
        op = SpikeZIPRobertaSelfAttention(_TinyQRobertaSelfAttention(), 8)
    else:
        qann = _TinyQViTSelfAttention()
        qann.is_softmax = family == "vit"
        op = SpikeZIPViTSelfAttention(qann, 8)
    op.eval()
    functional.set_step_mode(op, "m")
    x = torch.randn(8, 2, 5, 8) * 0.25
    kwargs = (
        {"attention_mask": torch.randn(2, 1, 1, 5) * 0.3} if family == "roberta" else {}
    )
    run = op.functional_forward
    initial = tuple(base.extract_memories(op))
    (expected,), final = run((x,), initial, **kwargs)
    (head,), state = run((x[:3],), initial, **kwargs)
    (tail,), chunked = run((x[3:],), state, **kwargs)
    torch.testing.assert_close(torch.cat((head, tail)), expected)
    torch.testing.assert_close(chunked, final)

    # Keep the quantization boundary stable when changing reduction order.
    op.double()
    x = x.double()
    if family == "roberta":
        kwargs["attention_mask"] = kwargs["attention_mask"].double()
    op.step_mode = "s"
    (first,), state = run((x[0],), initial, **kwargs)
    op.step_mode = "m"
    if family == "roberta":
        (middle,), state = run(
            (x[1:-1],), state, attention_mask=torch.ones_like(kwargs["attention_mask"])
        )
    else:
        (middle,), state = run((x[1:-1],), state)
    op.step_mode = "s"
    (last,), state = run((x[-1],), state, **kwargs)
    op.step_mode = "m"
    (whole,), end = run((x,), initial, **kwargs)
    torch.testing.assert_close(torch.cat((first[None], middle, last[None])), whole)
    torch.testing.assert_close(state, end)
    assert tuple(base.extract_memories(op)) == initial


@torch.inference_mode()
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_spikezip_resumes_with_stbif_states_from_another_dtype_or_device(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(277)
    op = SpikeZIPViTSelfAttention(_TinyQViTSelfAttention(), 8).eval().to(device)
    op.step_mode = "m"
    x = torch.randn(5, 2, 5, 8, device=device)
    _, states = op.functional_forward((x[:2],), tuple(base.extract_memories(op)))
    expected = op.functional_forward((x[2:],), states)
    saved = tuple(
        value.to(device="cpu", dtype=torch.float64)
        if name.endswith((".q", ".acc_q"))
        else value
        for (name, _), value in zip(base.named_memories(op), states, strict=True)
    )
    torch.testing.assert_close(op.functional_forward((x[2:],), saved), expected)


@torch.inference_mode()
def test_spikezip_qann_vit_single_step_matches_multi_step():
    torch.manual_seed(282)
    qann = _TinySpikeZIPViTQANNClassifier().eval()
    qann.cls_token.data.normal_(0.0, 0.1)
    qann.pos_embed.data.normal_(0.0, 0.1)
    images = torch.randn(2, 3, 4, 4) * 0.2
    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit")
    ).convert(qann)

    x_seq = _first_real_then_zero_sequence(images, converted.time_steps)
    functional.set_step_mode(converted, "m")
    sequence = converted(x_seq)
    multi = sequence.sum(dim=0)

    functional.set_step_mode(converted, "s")
    functional.reset_net(converted)
    loop_outputs = [converted(step) for step in x_seq]
    loop = torch.stack(loop_outputs, dim=0).sum(dim=0)

    assert torch.allclose(multi, loop, atol=1e-6, rtol=1e-6)
    assert torch.allclose(sequence.sum(dim=0), loop, atol=1e-6, rtol=1e-6)


@torch.inference_mode()
def test_spikezip_qann_vit_preserves_patch_embed_norm():
    torch.manual_seed(285)
    qann = _TinySpikeZIPViTBlocksQANNClassifier().eval()
    qann.patch_embed = _TinyPatchEmbedWithNorm()
    images = torch.randn(2, 3, 4, 4) * 0.2
    expected = qann(images)

    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit")
    ).convert(qann)
    x_seq = _first_real_then_zero_sequence(images, converted.time_steps)
    functional.set_step_mode(converted, "m")
    actual = converted(x_seq).sum(dim=0)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_spikezip_qann_vit_blocks_single_step_matches_multi_step():
    torch.manual_seed(283)
    qann = _TinySpikeZIPViTBlocksQANNClassifier().eval()
    images = torch.randn(2, 3, 4, 4) * 0.2
    expected = qann(images)
    converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit")
    ).convert(qann)

    assert not hasattr(converted, "model")
    assert hasattr(converted, "blocks")
    x_seq = _first_real_then_zero_sequence(images, converted.time_steps)
    functional.set_step_mode(converted, "m")
    sequence = converted(x_seq)
    multi = sequence.sum(dim=0)

    functional.set_step_mode(converted, "s")
    functional.reset_net(converted)
    loop_outputs = [converted(step) for step in x_seq]
    loop = torch.stack(loop_outputs, dim=0).sum(dim=0)

    assert torch.allclose(multi, expected, atol=1e-5, rtol=1e-5)
    assert torch.allclose(multi, loop, atol=1e-6, rtol=1e-6)
    assert torch.allclose(sequence.sum(dim=0), loop, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_spikezip_qann_vit_multistep_cuda_matches_torch():
    torch.manual_seed(284)
    qann = _TinySpikeZIPViTQANNClassifier().eval().cuda()
    images = (torch.randn(2, 3, 4, 4, device="cuda") * 0.2).contiguous()
    torch_converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit"),
        device="cuda",
    ).convert(qann)
    cuda_converted = ModuleConverter(
        recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit"),
        device="cuda",
    ).convert(qann)
    functional.set_step_mode(torch_converted, "m")
    functional.set_step_mode(cuda_converted, "m")

    x_seq = _first_real_then_zero_sequence(images, torch_converted.time_steps)
    with torch.inference_mode():
        torch_logits = torch_converted(x_seq).sum(dim=0)
        cuda_logits = cuda_converted(x_seq).sum(dim=0)

    assert torch.allclose(cuda_logits, torch_logits, atol=1e-5, rtol=1e-5)


def test_spikezip_qann_vit_rejects_incomplete_top_level_contract():
    qann = _TinyIncompleteSpikeZIPViTQANNClassifier().eval()
    with pytest.raises(ValueError, match="top-level norm"):
        ModuleConverter(
            recipe=SpikeZIPTFQANNRecipe(time_steps=32, model_family="vit")
        ).convert(qann)


def test_spikezip_qann_recipe_rejects_unsupported_options():
    with pytest.raises(ValueError, match="time_steps"):
        SpikeZIPTFQANNRecipe(time_steps=0).validate(None)
    with pytest.raises(ValueError, match="model_family"):
        SpikeZIPTFQANNRecipe(model_family="bert").validate(None)


def test_sta_sequence_spike_encoder_clamps_zero_threshold():
    encoder = _STASpikeEncoder(torch.zeros(3), channel_dim=-1, step_mode="m")
    x_seq = torch.zeros(4, 2, 3)

    y_seq = encoder(x_seq)

    assert torch.isfinite(y_seq).all()
    assert torch.count_nonzero(y_seq) == 0


def test_sta_sequence_spike_encoder_converts_state_dtype_instead_of_resetting():
    encoder = _STASpikeEncoder(torch.full((3,), 0.25), step_mode="s")
    encoder(torch.full((2, 3), 0.1))
    mem = encoder.mem.clone()

    encoder(torch.zeros(2, 3, dtype=torch.float64))

    assert encoder.mem.dtype == torch.float64
    assert torch.allclose(encoder.mem, mem.double())


class TinyUnsupportedSequenceOpClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(1, 0, 2)


class TinyUnsafeReshapeClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0] * 2, -1)


class TinyBatchCatClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x, x), dim=-3)


class TinyUnsafeGetItemClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[0]


class TinyDynamicGetItemClassifier(nn.Module):
    def forward(self, x: torch.Tensor, index: int) -> torch.Tensor:
        return x[:, index]


class TinyEllipsisGetItemClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., :2]


class TinySizeClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(0), x.size(1), x.size(-1))


class TinyKeywordSizeClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.size(dim=0), x.size(dim=1), x.size(dim=-1))


class TinyGeneralViewClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], x.shape[2])


class TinyTorchReshapeClassifier(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.reshape(x, (x.shape[0], x.shape[1], x.shape[2]))


def _activation_aware_calibration_channel_last(
    activation: torch.Tensor,
    threshold_std_scale: float = 3.0,
    eps: float = 1e-6,
):
    reduce_dims = tuple(range(activation.dim() - 1))
    offset = activation.mean(dim=reduce_dims)
    threshold = activation.std(dim=reduce_dims, unbiased=False) * threshold_std_scale
    threshold = torch.clamp(threshold, min=eps)
    return threshold.detach(), offset.detach()


class TinyTDTransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = TDLayerNorm(embed_dim)
        self.q_proj = TDLinear(embed_dim, embed_dim)
        self.k_proj = TDLinear(embed_dim, embed_dim)
        self.v_proj = TDLinear(embed_dim, embed_dim)
        self.attn = TDScaledDotProductAttention()
        self.out_proj = TDLinear(embed_dim, embed_dim)
        self.norm2 = TDLayerNorm(embed_dim)
        self.fc1 = TDLinear(embed_dim, mlp_dim)
        self.act = TDGELU()
        self.fc2 = TDLinear(mlp_dim, embed_dim)

    def _split_heads(self, x_seq: torch.Tensor) -> torch.Tensor:
        t, batch_size, seq_len, _ = x_seq.shape
        x_seq = x_seq.reshape(t, batch_size, seq_len, self.num_heads, self.head_dim)
        return x_seq.transpose(2, 3)

    def _merge_heads(self, x_seq: torch.Tensor) -> torch.Tensor:
        t, batch_size, _, seq_len, _ = x_seq.shape
        x_seq = x_seq.transpose(2, 3).contiguous()
        return x_seq.reshape(t, batch_size, seq_len, self.embed_dim)

    @staticmethod
    def _ann_linear(module: TDLinear, x_cum: torch.Tensor) -> torch.Tensor:
        return F.linear(x_cum, module.weight, module.bias)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        norm_seq = self.norm1(x_seq)
        q_seq = self._split_heads(self.q_proj(norm_seq))
        k_seq = self._split_heads(self.k_proj(norm_seq))
        v_seq = self._split_heads(self.v_proj(norm_seq))
        attn_seq = self._merge_heads(self.attn(q_seq, k_seq, v_seq))
        x_seq = x_seq + self.out_proj(attn_seq)

        mlp_seq = self.fc1(self.norm2(x_seq))
        mlp_seq = self.act(mlp_seq)
        mlp_seq = self.fc2(mlp_seq)
        return x_seq + mlp_seq

    def ann_reference(self, x_cum: torch.Tensor) -> torch.Tensor:
        norm_cum = F.layer_norm(
            x_cum,
            self.norm1.normalized_shape,
            self.norm1.weight,
            self.norm1.bias,
            self.norm1.eps,
        )
        q_cum = self._split_heads(self._ann_linear(self.q_proj, norm_cum))
        k_cum = self._split_heads(self._ann_linear(self.k_proj, norm_cum))
        v_cum = self._split_heads(self._ann_linear(self.v_proj, norm_cum))
        attn_cum = F.scaled_dot_product_attention(
            q_cum,
            k_cum,
            v_cum,
            dropout_p=0.0,
        )
        x_cum = x_cum + self._ann_linear(self.out_proj, self._merge_heads(attn_cum))

        mlp_cum = F.layer_norm(
            x_cum,
            self.norm2.normalized_shape,
            self.norm2.weight,
            self.norm2.bias,
            self.norm2.eps,
        )
        mlp_cum = self._ann_linear(self.fc1, mlp_cum)
        mlp_cum = F.gelu(mlp_cum, approximate=self.act.approximate)
        mlp_cum = self._ann_linear(self.fc2, mlp_cum)
        return x_cum + mlp_cum


class TinyActivationAwareTDTransformerBlock(TinyTDTransformerBlock):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        v_threshold: torch.Tensor,
        v_offset: torch.Tensor,
        surrogate_function: surrogate.SurrogateFunctionBase,
    ) -> None:
        super().__init__(embed_dim, num_heads, mlp_dim)
        self.activation_neuron = neuron.ActivationAwareIFNode(
            v_threshold=v_threshold,
            v_offset=v_offset,
            channel_dim=-1,
            surrogate_function=surrogate_function,
            step_mode="m",
        )
        self.hidden_spike_seq = None

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        norm_seq = self.norm1(x_seq)
        q_seq = self._split_heads(self.q_proj(norm_seq))
        k_seq = self._split_heads(self.k_proj(norm_seq))
        v_seq = self._split_heads(self.v_proj(norm_seq))
        attn_seq = self._merge_heads(self.attn(q_seq, k_seq, v_seq))
        x_seq = x_seq + self.out_proj(attn_seq)

        mlp_seq = self.fc1(self.norm2(x_seq))
        mlp_seq = self.act(mlp_seq)
        mlp_seq = self.activation_neuron(mlp_seq)
        self.hidden_spike_seq = mlp_seq
        mlp_seq = self.fc2(mlp_seq)
        return x_seq + mlp_seq


class TinyANNFunctionalSDPATransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.norm1 = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, embed_dim)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)

    @staticmethod
    def _merge_heads(x: torch.Tensor) -> torch.Tensor:
        return x.transpose(-3, -2).flatten(-2)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = self.norm1(x)
        q = self._split_heads(self.q_proj(norm))
        k = self._split_heads(self.k_proj(norm))
        v = self._split_heads(self.v_proj(norm))
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
        )
        x = x + self.out_proj(self._merge_heads(attn))
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class TinyANNMHATransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_dim: int,
        **mha_kwargs,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            dropout=0.0,
            batch_first=True,
            **mha_kwargs,
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, mlp_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_dim, embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = self.norm1(x)
        attn, _ = self.attn(
            norm,
            norm,
            norm,
            attn_mask=attn_mask,
            need_weights=False,
        )
        x = x + attn
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class TinyANNIndexedMHATransformerBlock(TinyANNMHATransformerBlock):
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = self.norm1(x)
        attn = self.attn(
            norm,
            norm,
            norm,
            attn_mask=attn_mask,
            need_weights=False,
        )[0]
        x = x + attn
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class TinyANNRepeatedIndexedMHATransformerBlock(TinyANNIndexedMHATransformerBlock):
    def __init__(self, *args, shared: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.shared = shared

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = self.norm1(x)
        attn = self.attn(
            norm,
            norm,
            norm,
            attn_mask=attn_mask,
            need_weights=False,
        )
        if self.shared:
            y = attn[0]
            x = x + y + y
        else:
            x = x + attn[0] + attn[0]
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class TinyANNSharedMHATwiceBlock(TinyANNMHATransformerBlock):
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm = self.norm1(x)
        first, _ = self.attn(norm, norm, norm, attn_mask=attn_mask, need_weights=False)
        second, _ = self.attn(norm, norm, norm, attn_mask=attn_mask, need_weights=False)
        x = x + first + second
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class TinyANNSharedLayerNormTwiceBlock(TinyANNMHATransformerBlock):
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.norm1(self.norm1(x)))))


class TinyANNSharedGELUTwiceBlock(TinyANNMHATransformerBlock):
    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.fc2(self.act(self.act(self.fc1(x))))


class TinySharedDropoutTwiceBlock(nn.Module):
    def __init__(self, embed_dim: int = 8) -> None:
        super().__init__()
        self.drop = nn.Dropout(0.0)
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x) + self.drop(x))


class TinySharedLinearTwiceBlock(nn.Module):
    def __init__(self, embed_dim: int = 8) -> None:
        super().__init__()
        self.lin = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x) + self.lin(x)


class TinySharedConvTwiceBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x.unsqueeze(1))
        return torch.flatten(y + self.conv(x.unsqueeze(1)), 1)


class TinyANNFFNBlock(nn.Module):
    def __init__(self, embed_dim: int = 16, mlp_dim: int = 32, depth: int = 2) -> None:
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.extend(
                [
                    nn.LayerNorm(embed_dim),
                    nn.Linear(embed_dim, mlp_dim),
                    nn.GELU(),
                    nn.Linear(mlp_dim, embed_dim),
                ]
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyImageTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(8)
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        return x.mean(dim=1)


class TinyFunctionalViewTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.norm = nn.LayerNorm(8)
        self.fc1 = nn.Linear(8, 16)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(16, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.transpose(torch.flatten(self.patch(x), start_dim=2), 1, 2)
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        return x.mean(dim=1)


class TinyTorchvisionViTStyleClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.class_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.pos_embedding = nn.Parameter(torch.zeros(1, 17, 8))
        self.dropout = nn.Dropout(p=0.0)
        self.norm = nn.LayerNorm(8)
        self.fc = nn.Linear(8, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _c, h, w = x.shape
        torch._assert(h == 16, "Wrong image height")
        torch._assert(w == 16, "Wrong image width")
        x = self.patch(x)
        x = x.reshape(n, 8, (h // 4) * (w // 4))
        x = x.permute(0, 2, 1)
        cls = self.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)
        torch._assert(x.dim() == 3, "Expected tokens")
        x = self.dropout(x + self.pos_embedding)
        x = self.norm(x)
        return self.fc(x[:, 0])


class TinyTensorOpAdapterModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = x.transpose(2, 3)
        x = torch.flatten(x, start_dim=2)
        return x.mean(dim=1)


class TinyFunctionalTensorOpAdapterModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.unsqueeze(x, dim=1)
        x = torch.transpose(x, 2, dim1=3)
        x = torch.flatten(input=x, start_dim=2)
        return torch.mean(input=x, dim=1)


class TinyPassthroughArithmeticModel(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sub(-(x - 1.0), torch.neg(x))


class TinyConstantTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias_token = nn.Parameter(torch.randn(1, 1, 8))
        self.norm = nn.LayerNorm(8)
        self.fc = nn.Linear(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.bias_token
        return self.fc(self.norm(x)).mean(dim=1)


class TinyMaskBufferTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("attention_mask", torch.tensor([[True, False]]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.masked_fill(self.attention_mask.unsqueeze(-1), 0.0).mean(dim=1)


class TinyFloatMaskBufferTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("padding_mask", torch.zeros(1, 1, 2, 2))
        self.padding_mask[..., 1] = -10000.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.scaled_dot_product_attention(
            x.unsqueeze(1),
            x.unsqueeze(1),
            x.unsqueeze(1),
            attn_mask=self.padding_mask,
            dropout_p=0.0,
        ).squeeze(1)
        return x.mean(dim=1)


class TinyPositionalSDPAMaskTransformerClassifier(nn.Module):
    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = F.scaled_dot_product_attention(
            x.unsqueeze(1),
            x.unsqueeze(1),
            x.unsqueeze(1),
            attn_mask,
            0.0,
        ).squeeze(1)
        return x.mean(dim=1)


class TinyKeywordTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 3)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(pixel_values)).mean(dim=1)


class TinyNamedTupleOutputTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 3)

    def forward(self, x: torch.Tensor) -> TinyModelOutput:
        hidden = self.norm(x)
        logits = self.fc(hidden).mean(dim=1)
        return TinyModelOutput(logits=logits, hidden=hidden)


class TinyKeywordDictOutputTransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 3)

    def forward(self, pixel_values: torch.Tensor) -> dict:
        logits = self.fc(self.norm(pixel_values)).mean(dim=1)
        return {"logits": logits}


class TinyConvPaddingClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(
            3,
            4,
            kernel_size=3,
            padding="same",
            padding_mode="reflect",
        )
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x).mean(dim=(2, 3))
        return self.fc(x)


class TinyHeadClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.body = nn.Linear(4, 4)
        self.head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.norm(x))).mean(dim=1)


class TinyMHAWeightsBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            8,
            2,
            dropout=0.0,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.attn(
            x,
            x,
            x,
            attn_mask=attn_mask,
            need_weights=True,
        )


class TinyMHADefaultWeightsBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            8,
            2,
            dropout=0.0,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.attn(x, x, x)
        return output.mean(dim=1)


class TinyMHAIndexedOutputBlock(nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            8,
            2,
            dropout=0.0,
            batch_first=True,
        )
        self.index = index

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x, x, x)[self.index].mean(dim=1)


class TinyPositionalMHAMaskBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            8,
            2,
            dropout=0.0,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output, _ = self.attn(
            x,
            x,
            x,
            key_padding_mask,
            False,
            attn_mask,
        )
        return output.mean(dim=1)


class TinyFunctionalLinearClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 4))
        self.bias = nn.Parameter(torch.randn(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias).mean(dim=1)


class TinyFunctionalLinearKwargClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 4))
        self.bias = nn.Parameter(torch.randn(3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight=self.weight, bias=self.bias).mean(dim=1)


class TinyTwoInputClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc = nn.Linear(4, 2)

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x0 + x1)).mean(dim=1)


class TinyFiveInputClassifier(nn.Module):
    def forward(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        x4: torch.Tensor,
    ) -> torch.Tensor:
        return (x0 + x1 + x2 + x3 + x4).mean(dim=1)


def _apply_ann_to_cumulative(
    block: nn.Module,
    x_seq: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    x_cum = x_seq.cumsum(dim=0)
    return torch.stack([block(x_cum[t], **kwargs) for t in range(x_seq.shape[0])])


def test_tiny_transformer_block_matches_ann_reference_on_cumulative_input():
    block = TinyTDTransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    x_seq = torch.randn(5, 2, 4, 8)

    y_seq = block(x_seq)
    expected = block.ann_reference(x_seq.cumsum(dim=0))

    assert torch.allclose(y_seq.cumsum(dim=0), expected, atol=1e-5, rtol=1e-5)


def test_tiny_transformer_block_autograd_smoke():
    block = TinyTDTransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    x_seq = torch.randn(3, 2, 4, 8, requires_grad=True)

    y_seq = block(x_seq)
    y_seq.square().sum().backward()

    assert x_seq.grad is not None
    assert torch.isfinite(x_seq.grad).all()
    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert block.q_proj.bias.grad is not None
    assert torch.isfinite(block.q_proj.bias.grad).all()


def test_activation_aware_calibration_for_tiny_transformer_hidden_activation():
    torch.manual_seed(0)
    probe_block = TinyTDTransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    x_seq = torch.randn(5, 2, 4, 8)
    hidden_seq = probe_block.act(probe_block.fc1(probe_block.norm2(x_seq)))

    threshold, offset = _activation_aware_calibration_channel_last(hidden_seq)

    assert threshold.shape == (16,)
    assert offset.shape == (16,)
    assert torch.isfinite(threshold).all()
    assert torch.isfinite(offset).all()
    assert (threshold > 0).all()


def test_activation_aware_tiny_transformer_block_forward_and_spike_sanity():
    torch.manual_seed(1)
    probe_block = TinyTDTransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    x_seq = torch.linspace(-1.0, 1.0, steps=5 * 2 * 4 * 8).view(5, 2, 4, 8)
    hidden_seq = probe_block.act(probe_block.fc1(probe_block.norm2(x_seq)))
    threshold, offset = _activation_aware_calibration_channel_last(hidden_seq)
    block = TinyActivationAwareTDTransformerBlock(
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        v_threshold=threshold,
        v_offset=offset,
        surrogate_function=surrogate.DeterministicPass(),
    )

    y_seq = block(x_seq)

    assert y_seq.shape == x_seq.shape
    assert torch.isfinite(y_seq).all()
    assert torch.isfinite(y_seq.cumsum(dim=0)).all()
    assert block.activation_neuron.v_threshold.shape == (16,)
    assert block.activation_neuron.v_offset.shape == (16,)
    assert block.hidden_spike_seq is not None
    assert torch.isfinite(block.hidden_spike_seq).all()
    assert block.hidden_spike_seq.sum() > 0

    functional.reset_net(block)
    y_seq_after_reset = block(x_seq)
    assert torch.allclose(y_seq, y_seq_after_reset)


def test_activation_aware_tiny_transformer_block_autograd_smoke():
    torch.manual_seed(2)
    probe_block = TinyTDTransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    calibration_seq = torch.randn(4, 2, 3, 8)
    hidden_seq = probe_block.act(probe_block.fc1(probe_block.norm2(calibration_seq)))
    threshold, offset = _activation_aware_calibration_channel_last(hidden_seq)
    block = TinyActivationAwareTDTransformerBlock(
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        v_threshold=threshold,
        v_offset=offset,
        surrogate_function=surrogate.Sigmoid(),
    )
    x_seq = torch.randn(4, 2, 3, 8, requires_grad=True)

    y_seq = block(x_seq)
    y_seq.square().mean().backward()

    assert x_seq.grad is not None
    assert torch.isfinite(x_seq.grad).all()
    for parameter in block.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_converter_functional_sdpa_transformer_block_matches_ann_reference():
    block = TinyANNFunctionalSDPATransformerBlock(
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
    )
    block.eval()
    converted = Converter(recipe=TransformerTDEquivalentRecipe()).convert(block)
    modules = dict(converted.named_modules())
    x_seq = torch.randn(5, 2, 4, 8)
    attn_mask = torch.tensor(
        [
            [0.0, 0.0, float("-inf"), float("-inf")],
            [0.0, 0.0, 0.0, float("-inf")],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    y_seq = converted(x_seq, attn_mask)
    expected = block(x_seq.cumsum(dim=0), attn_mask=attn_mask)

    assert isinstance(modules["norm1"], TDLayerNorm)
    assert isinstance(modules["q_proj"], TDLinear)
    assert isinstance(modules["act"], TDGELU)
    assert any(
        isinstance(module, TDScaledDotProductAttention) for module in modules.values()
    )
    assert not any(
        node.op == "call_function" and node.target is F.scaled_dot_product_attention
        for node in converted.graph.nodes
    )
    assert torch.allclose(y_seq.cumsum(dim=0), expected, atol=1e-5, rtol=1e-5)


def test_converter_mha_transformer_block_matches_ann_reference():
    block = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    block.eval()
    converted = Converter(recipe=TransformerTDEquivalentRecipe()).convert(block)
    modules = dict(converted.named_modules())
    x_seq = torch.randn(4, 2, 5, 8)
    attn_mask = torch.zeros(5, 5)
    attn_mask[:, -1] = float("-inf")

    y_seq = converted(x_seq, attn_mask)
    expected = _apply_ann_to_cumulative(block, x_seq, attn_mask=attn_mask)

    assert isinstance(modules["norm1"], TDLayerNorm)
    assert isinstance(modules["attn"], TDMultiheadAttention)
    assert isinstance(modules["fc1"], TDLinear)
    assert isinstance(modules["act"], TDGELU)
    assert torch.allclose(y_seq.cumsum(dim=0), expected, atol=1e-5, rtol=1e-5)


def test_converter_transformer_block_autograd_smoke():
    block = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16)
    converted = Converter(recipe=TransformerTDEquivalentRecipe()).convert(block)
    x_seq = torch.randn(3, 2, 4, 8, requires_grad=True)

    y_seq = converted(x_seq)
    y_seq.square().sum().backward()

    assert x_seq.grad is not None
    assert torch.isfinite(x_seq.grad).all()
    for parameter in converted.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_transformer_td_recipe_converts_rms_norm_and_silu_paths():
    class RMSNormSiLUBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(8, eps=1e-6)
            self.act = nn.SiLU()

        def forward(self, x):
            return F.silu(self.act(self.norm(x)))

    block = RMSNormSiLUBlock().eval()
    converted = Converter(recipe=TransformerTDEquivalentRecipe()).convert(block)
    modules = dict(converted.named_modules())
    x_seq = torch.randn(4, 2, 3, 8)

    y_seq = converted(x_seq)
    expected = block(x_seq.cumsum(dim=0))

    assert isinstance(modules["norm"], TDRMSNorm)
    assert isinstance(modules["act"], TDSiLU)
    assert sum(isinstance(module, TDSiLU) for module in modules.values()) == 2
    assert torch.allclose(y_seq.cumsum(dim=0), expected, atol=1e-5, rtol=1e-5)


def test_rms_norm_and_silu_conversion_preserves_module_properties():
    class RMSNormSiLUBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(6, eps=2e-6, dtype=torch.float64)
            self.act = nn.SiLU()

        def forward(self, x):
            return F.silu(self.act(self.norm(x)))

    block = RMSNormSiLUBlock().train()
    block.norm.weight.requires_grad_(False)
    converted = Converter(recipe=TransformerTDEquivalentRecipe()).convert(block)
    modules = dict(converted.named_modules())

    assert converted.training
    assert modules["norm"].training
    assert modules["act"].training
    assert modules["norm"].weight.dtype == torch.float64
    assert modules["norm"].weight.device.type == "cpu"
    assert modules["norm"].weight.requires_grad is False
    assert modules["norm"].eps == 2e-6
    functional_silu = [
        module for name, module in modules.items() if name.startswith("td_silu")
    ]
    assert len(functional_silu) == 1
    assert functional_silu[0].training


def test_sta_transformer_recipe_converts_affine_layers_and_runs_inner_steps():
    torch.manual_seed(3)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16), torch.zeros(2, dtype=torch.long))]
    recipe = STATransformerRecipe(
        dataloader=calibration,
        time_steps=4,
        threshold_mode="mse",
    )

    converted = Converter(recipe=recipe).convert(model)
    modules = dict(converted.named_modules())
    x = torch.randn(2, 3, 16, 16)
    y_seq = _run_converted_multistep(converted, x)
    y = y_seq.sum(dim=0)

    assert converted.time_steps == 4
    assert not hasattr(modules["patch"], "v_threshold")
    assert not hasattr(modules["fc1"], "v_threshold")
    assert not hasattr(modules["fc2"], "v_threshold")
    assert y_seq.shape == (4, 2, 5)
    assert y.shape == (2, 5)
    assert torch.isfinite(y).all()


def test_sta_transformer_recipe_converted_model_is_plain_module():
    converted = Converter(recipe=STATransformerRecipe(time_steps=4)).convert(
        TinyANNFFNBlock(embed_dim=8, mlp_dim=16).eval()
    )

    assert isinstance(converted, nn.Module)
    assert not isinstance(converted, base.StepModule)
    assert not isinstance(converted, base.MemoryModule)
    assert not hasattr(converted, "step_mode")
    assert not hasattr(converted, "encode_inputs")
    assert not hasattr(converted, "sum_time")
    assert not hasattr(converted, "add_outputs")


def test_sta_transformer_test_sequence_helper_rejects_nonfloating_data():
    with pytest.raises(TypeError, match="floating data tensors"):
        _sequence_value(torch.ones(2, 4, dtype=torch.long), time_steps=4)


def test_sta_transformer_recipe_set_step_mode_reaches_inner_modules():
    converted = Converter(recipe=STATransformerRecipe(time_steps=4)).convert(
        TinyTensorOpAdapterModel().eval()
    )
    step_modules = [m for m in converted.modules() if isinstance(m, base.StepModule)]

    assert len(step_modules) > 0

    functional.set_step_mode(converted, "s")
    for module in step_modules:
        assert module.step_mode == "s"
    functional.set_step_mode(converted, "m")
    for module in step_modules:
        assert module.step_mode == "m"


def test_sta_transformer_recipe_tensor_ops_single_loop_match_multistep():
    torch.manual_seed(91)
    converted = Converter(recipe=STATransformerRecipe(time_steps=4)).convert(
        TinyTensorOpAdapterModel().eval()
    )
    x = torch.randn(2, 3, 4)

    assert torch.allclose(
        _run_converted_multistep(converted, x),
        _run_converted_step_loop(converted, x),
        atol=1e-6,
        rtol=1e-6,
    )


def test_sta_transformer_recipe_functional_tensor_ops_match_multistep():
    torch.manual_seed(92)
    converted = Converter(recipe=STATransformerRecipe(time_steps=4)).convert(
        TinyFunctionalTensorOpAdapterModel().eval()
    )
    x = torch.randn(2, 3, 4)

    assert torch.allclose(
        _run_converted_multistep(converted, x),
        _run_converted_step_loop(converted, x),
        atol=1e-6,
        rtol=1e-6,
    )


def test_sta_transformer_recipe_passthrough_arithmetic_matches_multistep():
    torch.manual_seed(93)
    converted = Converter(recipe=STATransformerRecipe(time_steps=4)).convert(
        TinyPassthroughArithmeticModel().eval()
    )
    x = torch.randn(2, 3, 4)

    assert torch.allclose(
        _run_converted_multistep(converted, x),
        _run_converted_step_loop(converted, x),
        atol=1e-6,
        rtol=1e-6,
    )


def test_sta_transformer_recipe_mha_single_loop_matches_multistep():
    torch.manual_seed(75)
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=5,
            mode="equivalent",
        )
    ).convert(model)
    x = torch.randn(2, 4, 8)

    single_seq = _run_converted_step_loop(converted, x)
    multi_seq = _run_converted_multistep(converted, x)

    assert torch.allclose(multi_seq, single_seq, atol=1e-5, rtol=1e-5)


def test_sta_transformer_recipe_mha_preserves_source_dtype():
    model = (
        TinyANNMHATransformerBlock(
            embed_dim=8,
            num_heads=2,
            mlp_dim=16,
        )
        .eval()
        .double()
    )
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    attn = dict(converted.named_modules())["attn"]

    assert isinstance(attn, TDMultiheadAttention)
    assert attn.q_proj.weight.dtype == torch.float64
    assert attn.k_proj.weight.dtype == torch.float64
    assert attn.v_proj.weight.dtype == torch.float64
    assert attn.out_proj.weight.dtype == torch.float64


def test_sta_transformer_recipe_spiking_encoder_single_loop_matches_multistep():
    torch.manual_seed(76)
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=5,
            mode="spiking_encoder",
        )
    ).convert(model)
    x = torch.randn(2, 4, 8)

    single_seq = _run_converted_step_loop(converted, x)
    multi_seq = _run_converted_multistep(converted, x)

    assert torch.allclose(multi_seq, single_seq, atol=1e-5, rtol=1e-5)


def test_sta_transformer_recipe_vit_shaped_classifier_single_loop_matches_multistep():
    torch.manual_seed(77)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)

    single_seq = _run_converted_step_loop(converted, x)
    multi_seq = _run_converted_multistep(converted, x)

    assert torch.allclose(multi_seq, single_seq, atol=1e-5, rtol=1e-5)


def test_sta_transformer_recipe_torchvision_vit_style_ops_match_multistep():
    torch.manual_seed(770)
    model = TinyTorchvisionViTStyleClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)

    single_seq = _run_converted_step_loop(converted, x)
    multi_seq = _run_converted_multistep(converted, x)

    assert torch.allclose(multi_seq, single_seq, atol=1e-5, rtol=1e-5)


def test_sta_transformer_recipe_replaces_conv2d_with_td_conv2d():
    model = TinyImageTransformerClassifier().eval()

    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=[(torch.randn(2, 3, 16, 16),)],
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)

    assert isinstance(dict(converted.named_modules())["patch"], TDConv2d)


def test_sta_transformer_recipe_functional_view_single_loop_matches_multistep():
    torch.manual_seed(78)
    model = TinyFunctionalViewTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)

    assert torch.allclose(
        _run_converted_multistep(converted, x),
        _run_converted_step_loop(converted, x),
        atol=1e-5,
        rtol=1e-5,
    )


def test_sta_transformer_recipe_rejects_spiking_affine():
    model = TinyImageTransformerClassifier().eval()

    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=[(torch.randn(2, 3, 16, 16),)],
                time_steps=4,
                mode="spiking_affine",
            )
        ).convert(model)


def test_sta_transformer_recipe_rejects_unsupported_method():
    model = TinyUnsupportedSequenceOpClassifier().eval()

    with pytest.raises(ValueError, match="preserve the original batch"):
        Converter(
            recipe=STATransformerRecipe(
                time_steps=4,
                mode="equivalent",
            )
        ).convert(model)


def test_sta_transformer_recipe_rejects_unsafe_reshape_multistep():
    model = TinyUnsafeReshapeClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)

    with pytest.raises(ValueError, match="preserve the original batch"):
        converted(_first_real_then_zero_sequence(torch.randn(2, 4, 4), 4))


def test_sta_transformer_recipe_rejects_batch_cat_multistep():
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(TinyBatchCatClassifier().eval())
    functional.set_step_mode(converted, "m")

    with pytest.raises(ValueError, match="batch dimension"):
        converted(_first_real_then_zero_sequence(torch.randn(2, 4, 4), 4))


def test_sta_transformer_recipe_rejects_unsafe_tensor_integer_getitem():
    model = TinyUnsafeGetItemClassifier().eval()

    with pytest.raises(ValueError, match="integer tensor getitem"):
        Converter(recipe=STATransformerRecipe(time_steps=4, mode="equivalent")).convert(
            model
        )


def test_sta_transformer_recipe_rejects_dynamic_tensor_getitem():
    model = TinyDynamicGetItemClassifier().eval()

    with pytest.raises(ValueError, match="static literals"):
        Converter(recipe=STATransformerRecipe(time_steps=4, mode="equivalent")).convert(
            model
        )


def test_sta_transformer_recipe_accepts_ellipsis_tensor_getitem():
    model = TinyEllipsisGetItemClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    x = torch.randn(2, 3, 4)

    y_single = _run_converted_step_loop(converted, x).sum(dim=0)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_multi = converted(_first_real_then_zero_sequence(x, 4)).sum(dim=0)

    assert torch.allclose(y_single, y_multi)


def test_sta_transformer_recipe_size_matches_step_modes():
    model = TinySizeClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    x = torch.randn(2, 3, 4)

    y_single = _run_converted_step_loop(converted, x).sum(dim=0)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_multi = converted(_first_real_then_zero_sequence(x, 4)).sum(dim=0)

    assert torch.allclose(y_single, y_multi)


def test_sta_transformer_recipe_keyword_size_matches_step_modes():
    model = TinyKeywordSizeClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    x = torch.randn(2, 3, 4)

    y_single = _run_converted_step_loop(converted, x).sum(dim=0)
    functional.set_step_mode(converted, "m")
    functional.reset_net(converted)
    y_multi = converted(_first_real_then_zero_sequence(x, 4)).sum(dim=0)

    assert torch.allclose(y_single, y_multi)


def test_sta_transformer_recipe_general_view_matches_step_modes():
    model = TinyGeneralViewClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    x = torch.randn(2, 3, 4)

    y_single = _run_converted_step_loop(converted, x).sum(dim=0)
    y_multi = _run_converted_multistep(converted, x).sum(dim=0)

    assert torch.allclose(y_single, y_multi)


def test_sta_transformer_recipe_torch_reshape_matches_step_modes():
    model = TinyTorchReshapeClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)
    x = torch.randn(2, 3, 4)

    y_single = _run_converted_step_loop(converted, x).sum(dim=0)
    y_multi = _run_converted_multistep(converted, x).sum(dim=0)

    assert torch.allclose(y_single, y_multi)


def test_sta_transformer_constant_multistep_continues_state():
    constant = _STAConstant(torch.tensor([1.0, 2.0]), time_steps=3, step_mode="m")

    first = constant()
    second = constant()

    assert torch.equal(
        first,
        torch.tensor([[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
    )
    assert torch.equal(second, torch.zeros(3, 2))
    assert constant.t == 6
    (replayed,), states = base.to_functional_forward(constant)((), (0,))
    torch.testing.assert_close(replayed, first)
    assert states == (3,) and constant.t == 6


def test_sta_transformer_recipe_mha_default_need_weights_runs():
    torch.manual_seed(79)
    model = TinyMHADefaultWeightsBlock().eval()
    x = torch.randn(2, 4, 8)
    converted = Converter(
        recipe=STATransformerRecipe(
            time_steps=4,
            mode="equivalent",
        )
    ).convert(model)

    assert torch.allclose(
        _run_converted_multistep(converted, x).sum(dim=0),
        _run_converted_step_loop(converted, x).sum(dim=0),
        atol=1e-5,
        rtol=1e-5,
    )


def test_sta_transformer_recipe_rejects_mha_attention_weights():
    model = TinyMHAWeightsBlock().eval()

    with pytest.raises(ValueError, match="need_weights=False|attention weights"):
        Converter(
            recipe=STATransformerRecipe(
                time_steps=4,
                mode="equivalent",
            )
        ).convert(model)


@pytest.mark.parametrize("index", [1, -1])
def test_sta_transformer_recipe_rejects_default_mha_weight_indices(index):
    model = TinyMHAIndexedOutputBlock(index).eval()

    with pytest.raises(ValueError, match="need_weights=False|attention weights"):
        Converter(
            recipe=STATransformerRecipe(
                time_steps=4,
                mode="equivalent",
            )
        ).convert(model)


def test_sta_transformer_recipe_equivalent_replaces_mha_with_td_mha():
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()

    converted = Converter(
        recipe=STATransformerRecipe(
            time_steps=4,
            mode="equivalent",
        )
    ).convert(model)

    assert isinstance(dict(converted.named_modules())["attn"], TDMultiheadAttention)


def test_sta_transformer_recipe_spiking_encoder_stacks_mha_encoder():
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()

    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=[(torch.randn(2, 4, 8),)],
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    modules = dict(converted.named_modules())

    assert isinstance(modules["attn"], TDMultiheadAttention)
    assert hasattr(modules["getitem_sta_encoder"], "v_threshold")


@pytest.mark.parametrize(
    "make_recipe",
    [
        lambda: TransformerTDEquivalentRecipe(time_steps=4),
        lambda: STATransformerRecipe(time_steps=4, mode="equivalent"),
        lambda: STATransformerRecipe(
            dataloader=[(torch.randn(2, 4, 8),)],
            time_steps=4,
            mode="spiking_encoder",
        ),
    ],
    ids=["td_equivalent", "sta_equivalent", "sta_spiking_encoder"],
)
def test_indexed_mha_output_converts_like_unpacked_output(make_recipe):
    torch.manual_seed(46)
    unpacked = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    indexed = TinyANNIndexedMHATransformerBlock(
        embed_dim=8, num_heads=2, mlp_dim=16
    ).eval()
    indexed.load_state_dict(unpacked.state_dict())
    x = torch.randn(2, 4, 8)

    torch.manual_seed(0)
    converted_unpacked = Converter(recipe=make_recipe()).convert(unpacked)
    torch.manual_seed(0)
    converted_indexed = Converter(recipe=make_recipe()).convert(indexed)

    assert isinstance(
        dict(converted_indexed.named_modules())["attn"], TDMultiheadAttention
    )
    torch.testing.assert_close(
        _run_converted_multistep(converted_indexed, x),
        _run_converted_multistep(converted_unpacked, x),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "make_recipe",
    [
        lambda: TransformerTDEquivalentRecipe(time_steps=4),
        lambda: STATransformerRecipe(time_steps=4, mode="equivalent"),
    ],
    ids=["td_equivalent", "sta_equivalent"],
)
def test_indexed_mha_output_readout_matches_ann(make_recipe):
    torch.manual_seed(47)
    model = TinyANNIndexedMHATransformerBlock(
        embed_dim=8, num_heads=2, mlp_dim=16
    ).eval()
    converted = Converter(recipe=make_recipe()).convert(model)
    x = torch.randn(2, 4, 8)

    _assert_converted_readout_matches_ann(converted, model, x)


def test_sta_spiking_encoder_shares_one_encoding_for_repeated_attention_reads():
    torch.manual_seed(48)
    repeated = TinyANNRepeatedIndexedMHATransformerBlock(
        embed_dim=8, num_heads=2, mlp_dim=16, shared=False
    ).eval()
    shared = TinyANNRepeatedIndexedMHATransformerBlock(
        embed_dim=8, num_heads=2, mlp_dim=16, shared=True
    ).eval()
    shared.load_state_dict(repeated.state_dict())
    calibration = torch.randn(2, 4, 8)
    x = torch.randn(2, 4, 8)

    def convert(model):
        return Converter(
            recipe=STATransformerRecipe(
                dataloader=[(calibration.clone(),)],
                time_steps=4,
                mode="spiking_encoder",
            )
        ).convert(model)

    torch.testing.assert_close(
        _run_converted_multistep(convert(repeated), x),
        _run_converted_multistep(convert(shared), x),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "make_recipe",
    [
        lambda: STATransformerRecipe(time_steps=4, mode="equivalent"),
        lambda: STATransformerRecipe(
            dataloader=[(torch.randn(2, 4, 8),)],
            time_steps=4,
            mode="spiking_encoder",
        ),
    ],
    ids=["equivalent", "spiking_encoder"],
)
@pytest.mark.parametrize(
    "make_model",
    [
        lambda: TinyANNSharedMHATwiceBlock(embed_dim=8, num_heads=2, mlp_dim=16),
        lambda: TinyANNSharedLayerNormTwiceBlock(embed_dim=8, num_heads=2, mlp_dim=16),
        lambda: TinyANNSharedGELUTwiceBlock(embed_dim=8, num_heads=2, mlp_dim=16),
        lambda: TinySharedLinearTwiceBlock(embed_dim=8),
        lambda: TinySharedConvTwiceBlock(),
    ],
    ids=["multihead_attention", "layer_norm", "gelu", "linear", "conv2d"],
)
def test_sta_transformer_recipe_rejects_multi_call_module(make_recipe, make_model):
    model = make_model().eval()

    with pytest.raises(ValueError, match="called more than once"):
        Converter(recipe=make_recipe()).convert(model)


def test_sta_transformer_recipe_accepts_repeated_stateless_module():
    model = TinySharedDropoutTwiceBlock(embed_dim=8).eval()
    converted = Converter(
        recipe=STATransformerRecipe(time_steps=4, mode="equivalent")
    ).convert(model)

    assert _run_converted_multistep(converted, torch.randn(2, 4, 8)) is not None


def test_sta_transformer_recipe_rejects_mha_add_bias_kv():
    model = TinyANNMHATransformerBlock(
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        add_bias_kv=True,
    ).eval()

    with pytest.raises(ValueError, match="add_bias_kv"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=[(torch.randn(2, 4, 8),)],
                time_steps=4,
                mode="spiking_encoder",
            )
        ).convert(model)


def test_sta_transformer_recipe_rejects_mha_add_zero_attn():
    model = TinyANNMHATransformerBlock(
        embed_dim=8,
        num_heads=2,
        mlp_dim=16,
        add_zero_attn=True,
    ).eval()

    with pytest.raises(ValueError, match="add_zero_attn"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=[(torch.randn(2, 4, 8),)],
                time_steps=4,
                mode="spiking_encoder",
            )
        ).convert(model)


def test_sta_transformer_recipe_rejects_key_padding_mask():
    model = TinyPositionalMHAMaskBlock().eval()

    with pytest.raises(ValueError, match="key_padding_mask"):
        Converter(
            recipe=STATransformerRecipe(
                time_steps=4,
                mode="equivalent",
            )
        ).convert(model)


def test_sta_transformer_recipe_forward_does_not_auto_reset_state():
    torch.manual_seed(31)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)

    y0_seq = _run_converted_multistep(converted, x)
    seq_args, seq_kwargs = _sequence_inputs(converted, x)
    y1_seq_without_reset = converted(*seq_args, **seq_kwargs)
    functional.reset_net(converted)
    y1_seq_after_reset = converted(*seq_args, **seq_kwargs)

    assert not torch.allclose(y0_seq, y1_seq_without_reset)
    assert torch.allclose(y0_seq, y1_seq_after_reset, atol=1e-6, rtol=1e-6)


def test_sta_transformer_recipe_reset_net_resets_inner_memory_modules():
    torch.manual_seed(310)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)
    functional.set_step_mode(converted, "m")
    seq_args, seq_kwargs = _sequence_inputs(converted, x)

    y0_seq = converted(*seq_args, **seq_kwargs)
    functional.reset_net(converted)
    y1_seq = converted(*seq_args, **seq_kwargs)

    assert torch.allclose(y0_seq, y1_seq, atol=1e-6, rtol=1e-6)


def test_sta_transformer_recipe_preserves_final_wrapper_training_flag():
    model = TinyImageTransformerClassifier().train()
    calibration = [(torch.randn(2, 3, 16, 16),)]

    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)

    assert converted.training is False
    assert model.training is True


def test_sta_transformer_recipe_equivalent_mode_skips_calibration_loop():
    class CountingCalibration:
        def __iter__(self):
            raise AssertionError("equivalent mode should not iterate calibration")

    model = TinyImageTransformerClassifier().eval()

    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=CountingCalibration(),
            time_steps=4,
            mode="equivalent",
        )
    ).convert(model)

    assert torch.isfinite(
        _run_converted_readout(converted, torch.randn(2, 3, 16, 16))
    ).all()


def test_sta_transformer_recipe_preserves_nonzero_conv_padding_mode():
    torch.manual_seed(39)
    model = TinyConvPaddingClassifier().eval()
    calibration = [(torch.randn(2, 3, 8, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 3, 8, 8)

    _assert_converted_readout_matches_ann(converted, model, x)


def test_sta_transformer_recipe_equivalent_mha_matches_ann():
    torch.manual_seed(32)
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    modules = dict(converted.named_modules())
    x = torch.randn(2, 4, 8)

    _assert_converted_readout_matches_ann(converted, model, x)
    assert isinstance(modules["attn"], TDMultiheadAttention)
    assert modules["attn"].batch_first is True


def test_sta_transformer_recipe_preserves_static_attention_mask_kwargs():
    torch.manual_seed(40)
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 4, 8)
    attn_mask = torch.zeros(4, 4)
    attn_mask[:, -1] = float("-inf")

    assert torch.allclose(
        _run_converted_readout(converted, x, attn_mask=attn_mask),
        model(x, attn_mask=attn_mask),
        atol=1e-5,
        rtol=1e-5,
    )


def test_sta_transformer_recipe_returns_attention_weight_deltas():
    model = TinyMHAWeightsBlock().eval()

    with pytest.raises(ValueError, match="attention weights|need_weights"):
        Converter(recipe=STATransformerRecipe(time_steps=4)).convert(model)


def test_sta_transformer_recipe_rejects_functional_linear():
    torch.manual_seed(42)
    model = TinyFunctionalLinearClassifier().eval()

    with pytest.raises(ValueError, match="function node.*linear"):
        Converter(recipe=STATransformerRecipe(time_steps=4)).convert(model)


def test_sta_transformer_recipe_rejects_functional_keyword_linear():
    torch.manual_seed(13)
    model = TinyFunctionalLinearKwargClassifier().eval()

    with pytest.raises(ValueError, match="function node.*linear"):
        Converter(recipe=STATransformerRecipe(time_steps=4)).convert(model)


def test_sta_transformer_recipe_calibrates_explicit_multi_input_batch():
    torch.manual_seed(43)
    model = TinyTwoInputClassifier().eval()
    x0 = torch.randn(2, 4, 4)
    x1 = torch.randn(2, 4, 4)
    calibration = [((x0, x1), torch.zeros(2, dtype=torch.long))]

    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)

    assert torch.isfinite(_run_converted_readout(converted, x0, x1)).all()


def test_sta_transformer_recipe_state_buffers_rebuild_after_dtype_change():
    torch.manual_seed(44)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    act = dict(converted.named_modules())["act"]

    act(torch.randn(2, 4, 16))
    act.double()
    y = act(torch.randn(2, 4, 16, dtype=torch.float64))

    assert y.dtype == torch.float64
    assert torch.isfinite(y).all()


def test_sta_transformer_recipe_spiking_encoder_mode_encodes_nonlinear_outputs():
    torch.manual_seed(8)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]

    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
            threshold_mode="mse",
        )
    ).convert(model)
    modules = dict(converted.named_modules())
    y = _run_converted_readout(converted, torch.randn(2, 3, 16, 16))

    assert not hasattr(modules["fc1"], "v_threshold")
    assert not hasattr(modules["fc2"], "v_threshold")
    assert hasattr(modules["norm_sta_encoder"], "v_threshold")
    assert hasattr(modules["act_sta_encoder"], "v_threshold")
    assert y.shape == (2, 5)
    assert torch.isfinite(y).all()


def test_sta_transformer_recipe_spiking_encoder_mode_encodes_mha_output():
    torch.manual_seed(33)
    model = TinyANNMHATransformerBlock(embed_dim=8, num_heads=2, mlp_dim=16).eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
        )
    ).convert(model)
    modules = dict(converted.named_modules())
    y = _run_converted_readout(converted, torch.randn(2, 4, 8))

    assert hasattr(modules["getitem_sta_encoder"], "v_threshold")
    assert torch.isfinite(y).all()


def test_sta_transformer_recipe_rejects_spiking_affine_threshold_mode_max_path():
    torch.manual_seed(34)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]

    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=calibration,
                time_steps=4,
                mode="spiking_affine",
                threshold_mode="max",
            )
        ).convert(model)


def test_sta_transformer_recipe_raises_when_observer_never_calibrated():
    model = TinyImageTransformerClassifier().eval()

    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=[],
                time_steps=4,
                mode="spiking_affine",
            )
        ).convert(model)


def test_sta_transformer_recipe_time_steps_affects_mse_thresholds():
    torch.manual_seed(4)
    model_t2 = TinyImageTransformerClassifier().eval()
    model_t8 = TinyImageTransformerClassifier().eval()
    model_t8.load_state_dict(model_t2.state_dict())
    calibration = [(torch.randn(2, 3, 16, 16),)]

    converted_t2 = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=2,
            mode="spiking_encoder",
            threshold_mode="mse",
        )
    ).convert(model_t2)
    converted_t8 = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=8,
            mode="spiking_encoder",
            threshold_mode="mse",
        )
    ).convert(model_t8)

    threshold_t2 = dict(converted_t2.named_modules())["norm_sta_encoder"].v_threshold
    threshold_t8 = dict(converted_t8.named_modules())["norm_sta_encoder"].v_threshold

    assert not torch.allclose(threshold_t2, threshold_t8)


def test_sta_transformer_recipe_threshold_scale_rescales_thresholds():
    torch.manual_seed(5)
    model_base = TinyImageTransformerClassifier().eval()
    model_scaled = TinyImageTransformerClassifier().eval()
    model_scaled.load_state_dict(model_base.state_dict())
    calibration = [(torch.randn(2, 3, 16, 16),)]

    converted_base = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
            threshold_mode="mse",
        )
    ).convert(model_base)
    converted_scaled = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            mode="spiking_encoder",
            threshold_mode="mse",
            threshold_scale=0.5,
        )
    ).convert(model_scaled)

    threshold_base = dict(converted_base.named_modules())[
        "norm_sta_encoder"
    ].v_threshold
    threshold_scaled = dict(converted_scaled.named_modules())[
        "norm_sta_encoder"
    ].v_threshold

    assert torch.allclose(threshold_scaled, threshold_base * 0.5)


def test_sta_transformer_recipe_preserves_source_requires_grad_flags():
    model = TinyImageTransformerClassifier().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    calibration = [(torch.randn(2, 3, 16, 16),)]

    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)

    assert not any(parameter.requires_grad for parameter in converted.parameters())


def test_sta_transformer_recipe_equivalent_mode_does_not_require_dataloader():
    model = TinyImageTransformerClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=None, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 3, 16, 16)

    _assert_converted_readout_matches_ann(converted, model, x)


def test_sta_transformer_recipe_num_calibration_batches_limits_observer_updates():
    torch.manual_seed(35)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),) for _ in range(3)]
    recipe = STATransformerRecipe(
        dataloader=calibration,
        time_steps=4,
        mode="spiking_encoder",
        num_calibration_batches=1,
    )

    Converter(recipe=recipe).convert(model)

    assert recipe._observers
    assert all(
        observer.num_batches_tracked == 1 for observer in recipe._observers.values()
    )


def test_sta_transformer_recipe_dict_batch_and_dict_output_are_supported():
    torch.manual_seed(36)
    model = TinyKeywordDictOutputTransformerClassifier().eval()
    calibration = [{"pixel_values": torch.randn(2, 4, 4)}]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)

    x = torch.randn(2, 4, 4)
    output = _run_converted_readout(converted, pixel_values=x)

    assert set(output.keys()) == {"logits"}
    assert torch.allclose(
        output["logits"],
        model(pixel_values=x)["logits"],
        atol=1e-5,
        rtol=1e-5,
    )


def test_sta_transformer_recipe_preserves_namedtuple_outputs():
    model = TinyNamedTupleOutputTransformerClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=None, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 4, 4)
    output = _run_converted_readout(converted, x)
    expected = model(x)

    assert isinstance(output, TinyModelOutput)
    assert torch.allclose(output.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(output.hidden, expected.hidden, atol=1e-5, rtol=1e-5)


def test_sta_transformer_recipe_kwargs_calibration_path():
    torch.manual_seed(37)
    model = TinyKeywordTransformerClassifier().eval()
    calibration = [{"pixel_values": torch.randn(2, 4, 4)}]
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    x = torch.randn(2, 4, 4)

    assert torch.allclose(
        _run_converted_readout(converted, pixel_values=x),
        model(x),
        atol=1e-5,
        rtol=1e-5,
    )


def test_sta_transformer_recipe_rejects_spike_classifier_affine_path():
    torch.manual_seed(38)
    model_default = TinyHeadClassifier().eval()
    model_with_head = TinyHeadClassifier().eval()
    model_with_head.load_state_dict(model_default.state_dict())
    calibration = [(torch.randn(2, 4, 4),)]

    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=calibration,
                time_steps=4,
                mode="spiking_affine",
            )
        ).convert(model_default)
    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=calibration,
                time_steps=4,
                mode="spiking_affine",
                spike_classifier=True,
            )
        ).convert(model_with_head)


def test_sta_transformer_recipe_rejects_spike_conv2d_explicitly():
    torch.manual_seed(6)
    model = TinyImageTransformerClassifier().eval()
    calibration = [(torch.randn(2, 3, 16, 16),)]

    with pytest.raises(ValueError, match="spiking affine"):
        Converter(
            recipe=STATransformerRecipe(
                dataloader=calibration,
                time_steps=4,
                mode="spiking_affine",
                threshold_mode="mse",
                spike_conv2d=True,
            )
        ).convert(model)


def test_sta_transformer_recipe_wraps_tensor_constants_as_first_step_inputs():
    torch.manual_seed(7)
    model = TinyConstantTransformerClassifier().eval()
    calibration = [(torch.randn(2, 4, 8),)]
    converted = Converter(
        recipe=STATransformerRecipe(
            dataloader=calibration,
            time_steps=4,
            threshold_mode="mse",
        )
    ).convert(model)
    x = torch.randn(2, 4, 8)
    tensor_get_attrs = [
        node
        for node in converted.graph.nodes
        if node.op == "get_attr"
        and torch.is_tensor(
            STATransformerRecipe._get_attr_value(converted, node.target)
        )
    ]

    assert tensor_get_attrs == []
    _assert_converted_readout_matches_ann(converted, model, x)


def test_sta_transformer_recipe_does_not_wrap_nonfloating_tensor_constants():
    model = TinyMaskBufferTransformerClassifier().eval()
    calibration = [(torch.randn(2, 2, 4),)]

    converted = Converter(
        recipe=STATransformerRecipe(dataloader=calibration, time_steps=4)
    ).convert(model)
    tensor_get_attr_values = [
        STATransformerRecipe._get_attr_value(converted, node.target)
        for node in converted.graph.nodes
        if node.op == "get_attr"
        and torch.is_tensor(
            STATransformerRecipe._get_attr_value(converted, node.target)
        )
    ]

    assert any(value.dtype == torch.bool for value in tensor_get_attr_values)
    assert not any(
        name.startswith("sta_time_constant")
        for name, _module in converted.named_modules()
    )


def test_sta_transformer_recipe_rejects_functional_sdpa_with_static_control_constant():
    model = TinyFloatMaskBufferTransformerClassifier().eval()

    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        Converter(recipe=STATransformerRecipe(time_steps=4)).convert(model)


def test_sta_transformer_recipe_rejects_functional_sdpa_positional_attention_masks():
    model = TinyPositionalSDPAMaskTransformerClassifier().eval()

    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        Converter(recipe=STATransformerRecipe(time_steps=4)).convert(model)


def test_sta_transformer_recipe_does_not_preserve_ordinary_fourth_positional_input():
    model = TinyFiveInputClassifier().eval()
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=None, time_steps=4)
    ).convert(model)
    inputs = tuple(torch.randn(2, 4) for _ in range(5))

    _assert_converted_readout_matches_ann(converted, model, *inputs)


def test_sta_transformer_recipe_static_mask_tensor_helper_keeps_static_kwargs():
    converted = Converter(
        recipe=STATransformerRecipe(dataloader=None, time_steps=2)
    ).convert(nn.Identity())
    mask = torch.tensor([[True, False]])
    nested = {"attention_mask": (mask, [mask])}

    encoded = _sequence_inputs(converted, **nested)[1]

    assert encoded["attention_mask"][0] is mask
    assert encoded["attention_mask"][1][0] is mask


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"dataloader": None, "mode": "spiking_encoder"}, "dataloader"),
        ({"time_steps": 0}, "time_steps"),
        ({"mode": "missing"}, "mode"),
        ({"threshold_mode": "missing"}, "threshold_mode"),
        ({"threshold_scale": 0.0}, "threshold_scale"),
        ({"spike_linear": 1}, "spike_linear"),
        ({"spike_conv2d": 1}, "spike_conv2d"),
        ({"spike_classifier": 1}, "spike_classifier"),
        ({"momentum": 1.5}, "momentum"),
        ({"num_calibration_batches": 0}, "num_calibration_batches"),
        ({"show_progress": 1}, "show_progress"),
        ({"eps": 0.0}, "eps"),
    ],
)
def test_sta_transformer_recipe_validate_errors(kwargs, match):
    model = TinyImageTransformerClassifier().eval()
    dataloader = kwargs.pop("dataloader", [(torch.randn(2, 3, 16, 16),)])
    recipe = STATransformerRecipe(
        dataloader=dataloader,
        **kwargs,
    )

    with pytest.raises(ValueError, match=match):
        Converter(recipe=recipe).convert(model)
