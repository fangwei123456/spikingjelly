import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from spikingjelly.activation_based import neuron, op_counter
from _op_counter_test_utils import TinySNN


def test_scalar_rules_preserve_fractions_and_large_integers():
    fraction = op_counter.BaseCounter()
    fraction.rules[torch.relu] = lambda args, kwargs, out: 0.75
    integer = op_counter.BaseCounter()
    integer.rules[torch.relu] = lambda args, kwargs, out: 2**60 + 1
    x = torch.ones(1)
    with op_counter.FunctionCounterMode([fraction, integer], strict=True):
        torch.relu(x)
        torch.relu(x)

    assert fraction.get_total() == 1.5
    assert integer.get_total() == 2**61 + 2
    assert isinstance(integer.get_total(), int)


def test_float_extra_rule_preserves_builtin_counts():
    relu = torch.ops.aten.relu.default
    counter = op_counter.FlopCounter(extra_rules={relu: lambda *args: 0.25})
    x = torch.ones(2)
    with op_counter.DispatchCounterMode([counter], strict=True):
        torch.relu(x + x)
    assert counter.get_total() == 2.25
    assert counter.get_counts()["Global"][relu] == 0.25


def test_named_metrics_accumulate_by_scope_and_operator():
    class Activity(op_counter.BaseCounter):
        metric_names = ("events", "energy_pj")

    counter = Activity()
    relu, sigmoid = torch.ops.aten.relu.default, torch.ops.aten.sigmoid.default
    counter.rules[relu] = lambda args, kwargs, out: {"events": out.numel()}
    counter.rules[sigmoid] = lambda args, kwargs, out: {"energy_pj": 0.75}
    model = nn.Sequential(nn.ReLU(), nn.Sigmoid())
    x = torch.ones(3)
    assert counter.get_total() == {"events": 0, "energy_pj": 0}
    with op_counter.DispatchCounterMode([counter], strict=True):
        model(x)
        model(x)

    counts = counter.get_counts()
    expected = {
        relu: {"events": 6, "energy_pj": 0},
        sigmoid: {"events": 0, "energy_pj": 1.5},
    }
    assert counts["Global"] == counts["Sequential"] == expected
    assert counts["Sequential.0"] == {relu: counts["Global"][relu]}
    counts["Global"][relu]["events"] = -1
    assert counter.get_total() == {"events": 6, "energy_pj": 1.5}
    counter.reset()
    assert counter.get_total() == {"events": 0, "energy_pj": 0}
    assert counter.get_counts() == {}


def test_module_rules_distinguish_scalar_and_single_named_metric():
    class Energy(op_counter.ModuleCounter):
        metric_names = ("energy_pj",)

    model = nn.ReLU()
    key = ("forward", nn.Module)
    energy, scalar = Energy(), op_counter.ModuleCounter()
    energy.rules[key] = lambda *args: {"energy_pj": 0.25}
    scalar.rules[key] = lambda *args: 0.25
    with op_counter.ModuleCounterMode([energy, scalar], model=model, strict=True):
        model(torch.ones(1))

    assert scalar.get_total() == 0.25
    assert energy.get_total() == {"energy_pj": 0.25}
    assert energy.get_counts()["Global"] == {key: {"energy_pj": 0.25}}


@pytest.mark.parametrize(
    "names, error",
    [
        ("ac", TypeError),
        (("ac", 1), TypeError),
        (("",), ValueError),
        (("ac", "ac"), ValueError),
    ],
)
def test_invalid_metric_names(names, error):
    class Custom(op_counter.BaseCounter):
        metric_names = names

    with pytest.raises(error, match="metric_names"):
        Custom()


@pytest.mark.parametrize(
    "names, value, error",
    [
        ((), torch.tensor(0.5), TypeError),
        ((), {"ac": 1}, TypeError),
        (("ac",), 1, TypeError),
        (("ac",), {"ac": 1, "typo": 2}, KeyError),
        (("ac", "mac"), {"ac": 1, "mac": "2"}, TypeError),
    ],
)
def test_invalid_rule_result_leaves_no_partial_counts(names, value, error):
    class Custom(op_counter.BaseCounter):
        metric_names = names

    counter = Custom()
    counter.rules[torch.ops.aten.relu.default] = lambda *args: value
    x = torch.ones(1)
    with op_counter.DispatchCounterMode([counter]), pytest.raises(error):
        torch.relu(x)
    assert counter.get_counts() == {}


def test_dispatch_counter_basic():
    net = TinySNN()
    x = torch.randn(2, 2, 3, 8, 8)

    counter1 = op_counter.FlopCounter()
    counter2 = op_counter.MemoryAccessCounter()

    with op_counter.DispatchCounterMode([counter1, counter2], strict=True):
        y = net(x)
        l = y.sum()
        l.backward()

    records1 = counter1.get_counts()
    records2 = counter2.get_counts()

    assert "Global" in records1
    assert any("sn" in k for k in records1.keys())
    assert any("fc" in k for k in records1.keys())
    assert "Global" in records2
    assert any("sn" in k for k in records2.keys())
    assert any("fc" in k for k in records2.keys())

    total1 = counter1.get_total()
    assert total1 > 0
    total2 = counter2.get_total()
    assert total2 > 0


def test_dispatch_counter_ignore():
    net = TinySNN()
    x = torch.randn(2, 2, 3, 8, 8)

    counter1 = op_counter.FlopCounter(extra_ignore_modules=(neuron.LIFNode,))
    counter2 = op_counter.MemoryAccessCounter(extra_ignore_modules=(neuron.LIFNode,))

    with op_counter.DispatchCounterMode([counter1, counter2], strict=True):
        y = net(x)
        l = y.sum()
        l.backward()

    records1 = counter1.get_counts()
    records2 = counter2.get_counts()

    assert "Global" in records1
    assert any("conv" in k for k in records1.keys())
    assert any("fc" in k for k in records1.keys())
    assert "Global" in records2
    assert any("conv" in k for k in records2.keys())
    assert any("fc" in k for k in records2.keys())

    total1 = counter1.get_total()
    assert total1 > 0
    total2 = counter2.get_total()
    assert total2 > 0


def test_bmm_uses_gpu_roofline_flop_convention_and_ideal_memory_bytes():
    x = torch.randn(2, 3, 4)
    y = torch.randn(2, 4, 5)
    flop_counter = op_counter.FlopCounter()
    memory_counter = op_counter.MemoryAccessCounter()

    with op_counter.DispatchCounterMode([flop_counter, memory_counter]):
        out = torch.bmm(x, y)

    assert flop_counter.get_total() == 2 * 2 * 3 * 4 * 5
    assert memory_counter.get_total() == (
        x.numel() * x.element_size()
        + y.numel() * y.element_size()
        + out.numel() * out.element_size()
    )


def test_dispatch_counter_reports_unsupported_ops_per_counter():
    counter = op_counter.FlopCounter()
    x = torch.ones(4)

    with op_counter.DispatchCounterMode([counter]) as mode:
        torch.sin(x)

    assert mode.get_unsupported(counter) == {"aten.sin.default": 1}


def test_scaled_dot_product_attention_uses_ideal_tensor_formulas():
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    flop_counter = op_counter.FlopCounter()
    memory_counter = op_counter.MemoryAccessCounter()

    with op_counter.DispatchCounterMode([flop_counter, memory_counter]):
        out = F.scaled_dot_product_attention(q, k, v)

    assert flop_counter.get_total() == 2 * 2 * 4 * 8 * 8 * 16 * 2
    assert memory_counter.get_total() == sum(
        tensor.numel() * tensor.element_size() for tensor in (q, k, v, out)
    )


def test_scaled_dot_product_attention_counts_mask_and_backward_bias_traffic():
    q = torch.randn(1, 2, 4, 8)
    mask = torch.randn(4, 4)
    counter = op_counter.MemoryAccessCounter()
    with op_counter.DispatchCounterMode([counter]):
        out = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
    expected_forward_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in (q, q, q, mask, out)
    )
    assert counter.get_total() == expected_forward_bytes

    grad_out = torch.randn_like(out)
    logsumexp = torch.randn(1, 2, 4)
    grad_q, grad_k, grad_v = (torch.randn_like(q) for _ in range(3))
    grad_bias = torch.randn_like(mask)
    try:
        forward_func = torch.ops.aten._scaled_dot_product_efficient_attention.default
        func = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default
    except AttributeError:
        pytest.skip("efficient attention is unavailable")

    value = counter.count(
        forward_func, (q, q, q), {"attn_bias": mask}, (out, logsumexp)
    )
    assert value == expected_forward_bytes

    args = (grad_out, q, q, q, mask, out, logsumexp)
    value = counter.count(func, args, {}, (grad_q, grad_k, grad_v, grad_bias))
    expected_backward_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensor in (grad_out, q, q, q, mask, grad_q, grad_k, grad_v, grad_bias)
    )
    assert value == expected_backward_bytes

    value = counter.count(
        func,
        (grad_out, q, q, q),
        {"attn_bias": mask},
        (grad_q, grad_k, grad_v, grad_bias),
    )
    assert value == expected_backward_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_cuda_eager_bmm_and_sdpa_forward_backward(dtype):
    x = torch.randn(2, 3, 4, device="cuda", dtype=dtype)
    y = torch.randn(2, 4, 5, device="cuda", dtype=dtype)
    flop_counter = op_counter.FlopCounter()
    memory_counter = op_counter.MemoryAccessCounter()
    with op_counter.DispatchCounterMode([flop_counter, memory_counter]):
        bmm_out = torch.bmm(x, y)

    assert flop_counter.get_total() == 2 * 2 * 3 * 4 * 5
    assert memory_counter.get_total() == sum(
        tensor.numel() * tensor.element_size() for tensor in (x, y, bmm_out)
    )

    q = torch.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(1, 2, 8, 16, device="cuda", dtype=dtype, requires_grad=True)
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            reference = F.scaled_dot_product_attention(q, k, v)
            reference.sum().backward()
            reference_grads = (q.grad.clone(), k.grad.clone(), v.grad.clone())
            for tensor in (q, k, v):
                tensor.grad = None

            flop_counter = op_counter.FlopCounter()
            with op_counter.DispatchCounterMode([flop_counter]):
                actual = F.scaled_dot_product_attention(q, k, v)
                actual.sum().backward()

            mask = torch.randn(8, 8, device="cuda", dtype=dtype)
            memory_counter = op_counter.MemoryAccessCounter()
            with op_counter.DispatchCounterMode([memory_counter]):
                masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    except RuntimeError as exc:
        pytest.skip(f"efficient attention is unavailable: {exc}")

    assert flop_counter.get_total() == 2 * 1 * 2 * 8 * 8 * 16 * 7 + actual.numel() - 1
    assert torch.allclose(actual, reference, rtol=1e-3, atol=1e-3)
    assert all(
        torch.allclose(tensor.grad, expected, rtol=1e-3, atol=1e-3)
        for tensor, expected in zip((q, k, v), reference_grads, strict=True)
    )

    expanded_mask = mask.expand(q.shape[0], q.shape[1], q.shape[2], k.shape[2])
    assert memory_counter.get_total() == sum(
        tensor.numel() * tensor.element_size()
        for tensor in (q, k, v, expanded_mask, masked)
    )


class _LinearModuleCounter(op_counter.ModuleCounter):
    def __init__(self, *, ignore_modules=None):
        super().__init__()
        self.ignore_modules.extend(ignore_modules or [])
        self.rules = {
            ("forward", nn.Linear): lambda module, args, kwargs, out: out.numel(),
            ("backward", nn.Linear): (lambda module, args, kwargs, out: out[0].numel()),
        }


def test_module_counter_mode_counts_forward_backward_and_parent_scopes():
    model = nn.Module()
    model.block = nn.Sequential(nn.Linear(4, 3, bias=False))
    x = torch.randn(2, 4, requires_grad=True)
    counter = _LinearModuleCounter()

    with op_counter.ModuleCounterMode([counter], model=model, strict=True):
        model.block(x).sum().backward()

    counts = counter.get_counts()
    forward_key = ("forward", nn.Linear)
    backward_key = ("backward", nn.Linear)
    assert counts["Global"][forward_key] == 6
    assert counts["Global"][backward_key] == 6
    assert counts["Module.block"][forward_key] == 6
    assert counts["Module.block.0"][backward_key] == 6


def test_module_counter_mode_uses_most_specific_rule_and_forward_kwargs():
    class KeywordLinear(nn.Linear):
        def forward(self, input, *, scale=1.0):
            return super().forward(input) * scale

    counter = op_counter.ModuleCounter()
    counter.rules = {
        ("forward", nn.Linear): lambda module, args, kwargs, out: 1,
        ("forward", KeywordLinear): lambda module, args, kwargs, out: int(
            kwargs["scale"]
        ),
    }
    model = KeywordLinear(4, 3, bias=False)

    with op_counter.ModuleCounterMode([counter], model=model, strict=True):
        model(torch.randn(2, 4), scale=3.0)

    assert counter.get_total() == 3
    assert counter.get_counts()["Global"] == {("forward", KeywordLinear): 3}


def test_module_counter_mode_ignore_subtree_and_strict_diagnostics():
    model = nn.Module()
    model.block = nn.Sequential(nn.Linear(4, 3, bias=False))
    ignored = _LinearModuleCounter(ignore_modules=[nn.Sequential])

    with op_counter.ModuleCounterMode([ignored], model=model, strict=True):
        model.block(torch.randn(2, 4))
    assert ignored.get_counts() == {}

    forward_only = op_counter.ModuleCounter()
    forward_only.rules = {("forward", nn.Linear): lambda *args: 1}
    backward_only = op_counter.ModuleCounter()
    backward_only.rules = {("backward", nn.Linear): lambda *args: 1}
    mode = op_counter.ModuleCounterMode(
        [forward_only, backward_only], model=model, strict=True
    )
    with pytest.raises(
        NotImplementedError, match="forward:torch.nn.modules.linear.Linear"
    ):
        with mode:
            model.block(torch.randn(2, 4))
    assert mode.get_unsupported(backward_only) == {
        "forward:torch.nn.modules.linear.Linear": 1
    }


def test_module_counter_mode_cleans_hooks_and_does_not_implicitly_reset():
    model = nn.Linear(4, 3, bias=False)
    counter = _LinearModuleCounter()
    mode = op_counter.ModuleCounterMode([counter], model=model)

    for _ in range(2):
        with mode:
            model(torch.randn(2, 4))
        model(torch.randn(2, 4)).sum().backward()
    assert counter.get_total() == 12

    with pytest.raises(RuntimeError, match="boom"):
        with mode:
            raise RuntimeError("boom")
    model(torch.randn(2, 4)).sum().backward()
    assert counter.get_total() == 12


def test_backward_hook_expires_with_the_forward_context():
    model = nn.Linear(4, 3)
    counter = _LinearModuleCounter()
    mode = op_counter.ModuleCounterMode([counter], model=model)
    with mode:
        result = model(torch.randn(2, 4, requires_grad=True))
    result.sum().backward(retain_graph=True)
    with mode:
        result.sum().backward()
    assert counter.get_counts()["Global"] == {("forward", nn.Linear): 6}


def test_module_counter_mode_cleans_partial_enter(monkeypatch):
    model = nn.Sequential(
        nn.Linear(4, 4, bias=False),
        nn.Linear(4, 3, bias=False),
    )
    counter = _LinearModuleCounter()

    def raising_register(*args, **kwargs):
        raise RuntimeError("register failed")

    monkeypatch.setattr(model[1], "register_forward_hook", raising_register)
    mode = op_counter.ModuleCounterMode([counter], model=model)
    with pytest.raises(RuntimeError, match="register failed"):
        mode.__enter__()
    model(torch.randn(2, 4)).sum().backward()
    assert counter.get_total() == 0


@pytest.mark.parametrize(("train", "expected_flops"), [(True, 960), (False, 192)])
def test_batch_norm_backward_without_affine_parameters(train, expected_flops):
    bn = nn.BatchNorm2d(3, affine=False).train(train)
    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    loss = bn(x).sum()
    counter = op_counter.FlopCounter()
    with op_counter.DispatchCounterMode([counter]):
        loss.backward()
    backward = torch.ops.aten.native_batch_norm_backward.default
    assert counter.records["Global"][backward] == expected_flops


def test_memory_access_counter_counts_logical_not_as_unary():
    x = torch.rand(4) > 0.5
    counter = op_counter.MemoryAccessCounter()
    with op_counter.DispatchCounterMode([counter], strict=True):
        out = torch.logical_not(x)
    assert counter.get_total() == (
        x.numel() * x.element_size() + out.numel() * out.element_size()
    )


def test_max_pool2d_backward_memory_reads_indices():
    x = torch.randn(2, 3, 4, 4, requires_grad=True)
    y, indices = F.max_pool2d(x, 2, return_indices=True)
    loss = y.sum()
    counter = op_counter.MemoryAccessCounter()
    with op_counter.DispatchCounterMode([counter]):
        loss.backward()
    records = counter.records["Global"]
    rule = records[torch.ops.aten.max_pool2d_with_indices_backward.default]
    # grad_output and int64 indices are read, grad_input is written.
    grad_output_bytes = y.numel() * y.element_size()
    assert rule == (
        grad_output_bytes
        + indices.numel() * indices.element_size()
        + x.numel() * x.element_size()
    )


def test_reentrant_scope_and_caught_failure_preserve_outer_counts():
    class Nested(nn.Module):
        def forward(self, x, depth):
            if depth:
                return self(x, depth - 1) + x
            return x + x

    ignored = nn.Linear(2, 3)
    counter = op_counter.FlopCounter(extra_ignore_modules=[nn.Linear])
    nested = Nested()
    x = torch.ones(1, 4)
    with op_counter.DispatchCounterMode([counter]):
        with pytest.raises(RuntimeError):
            ignored(x)
        nested(x, 1)
    assert counter.get_counts()["Nested"][torch.ops.aten.add.Tensor] == 8
    assert counter.get_total() == 8
    assert not ignored._forward_hooks and not nested._forward_hooks


def test_module_mode_composes_custom_rules_with_dispatch_memory():
    model = nn.Linear(2, 3)
    memory = op_counter.NeuromorphicMemoryAccessCounter()
    layer = _LinearModuleCounter()
    with op_counter.ModuleCounterMode([layer, memory], model=model, strict=True):
        model(torch.tensor([[1.0, 0.0]]))
    assert layer.get_total() == 3
    assert memory.get_total() == 24


def test_logical_memory_only_observes_forward_with_backward_in_scope():
    model = nn.Linear(2, 3)
    x = torch.tensor([[1.0, 0.0]], requires_grad=True)
    memory = op_counter.NeuromorphicMemoryAccessCounter()
    with op_counter.ModuleCounterMode([memory], model=model, strict=True) as mode:
        model(x).sum().backward()
    assert memory.get_total() == 24
    assert mode.get_unsupported(memory) == {}


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize(
    "grad_x, grad_weight", [(True, False), (False, True), (True, True)]
)
def test_grouped_convolution_backward_flops_per_requested_gradient(
    transposed, grad_x, grad_weight
):
    conv = nn.ConvTranspose2d if transposed else nn.Conv2d
    m = conv(4, 6, 3, groups=2)
    m.weight.requires_grad_(grad_weight)
    x = torch.ones(1, 4, 5, 5, requires_grad=grad_x)
    y = m(x)
    grad = torch.ones_like(y)
    counter = op_counter.FlopCounter()
    with op_counter.DispatchCounterMode([counter]):
        y.backward(grad)
    # Each of the 3x3 taps connects 4 input and 6 output channels in 2 groups.
    sites = 5 * 5 if transposed else 3 * 3
    products = sites * 3 * 3 * 4 * 6 // 2
    expected = 2 * products * (grad_x + grad_weight) + y.numel() - 6
    assert (
        counter.get_counts()["Global"][torch.ops.aten.convolution_backward.default]
        == expected
    )


@pytest.mark.parametrize("functional_grad", [False, True])
def test_inner_backward_keeps_ignored_forward_scope(functional_grad):
    class Branch(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2, 3)

        def forward(self, x):
            y = self.fc(input=x)
            if functional_grad:
                torch.autograd.grad(y.sum(), x)
            else:
                y.sum().backward()
            return self.fc(x)

    m = Branch()
    x = torch.rand(2, 2, requires_grad=True)
    counter = op_counter.FlopCounter(extra_ignore_modules=[Branch])
    with op_counter.DispatchCounterMode([counter]):
        m(x)
        x + x
    assert counter.get_total() == x.numel()


def test_multiple_leaf_inputs_support_repeated_and_selective_gradients():
    class Pair(nn.Module):
        def forward(self, x, y):
            return x.square() + y.square()

    x, y = (torch.randn(2, requires_grad=True) for _ in range(2))
    grad = torch.ones_like(x)
    counter = op_counter.FlopCounter(extra_ignore_modules=[Pair])
    with op_counter.DispatchCounterMode([counter]):
        out = Pair()(x, y)
        (first,) = torch.autograd.grad(out, (x,), grad, retain_graph=True)
        _, second = torch.autograd.grad(out, (x, y), grad)
        torch.autograd.grad(Pair()(x * 2, y * 3), x, grad)
    # Two forward multiplies, then only the requested upstream gradient.
    assert counter.get_total() == 3 * x.numel()
    torch.testing.assert_close(first, 2 * x)
    torch.testing.assert_close(second, 2 * y)


def test_custom_counter_probes_are_invisible_to_dispatch():
    model = nn.Linear(2, 3, bias=False)
    x = torch.tensor([[1.0, 0.0]])

    def probe(*args):
        return torch.nn.functional.linear(x, model.weight).numel()

    layer = op_counter.ModuleCounter()
    layer.rules[("forward", nn.Linear)] = probe
    function = op_counter.BaseCounter()
    function.rules[torch.nn.functional.linear] = probe
    memory = op_counter.NeuromorphicMemoryAccessCounter()
    flops = op_counter.FlopCounter()
    with torch.no_grad(), op_counter.DispatchCounterMode([flops]):
        with op_counter.ModuleCounterMode([memory, layer], model=model):
            model(x)
        with op_counter.FunctionCounterMode([function]):
            model(x)
    assert layer.get_total() == function.get_total() == 3
    assert memory.get_total() == 12
    assert flops.get_total() == 2 * (2 * 2 * 3)


def test_caught_backward_failure_does_not_hide_next_operation():
    def fail(grad):
        raise RuntimeError("aborted backward")

    x = torch.rand(2, 2, requires_grad=True)
    model = nn.Linear(2, 3)
    counter = op_counter.FlopCounter(extra_ignore_modules=[nn.Linear])
    with op_counter.DispatchCounterMode([counter]):
        y = model(x)
        y.register_hook(fail)
        with pytest.raises(RuntimeError, match="aborted"):
            y.backward(torch.ones_like(y))
        x + x
    assert counter.get_total() == x.numel()


@pytest.mark.parametrize("abort", [False, True])
def test_nested_backward_restores_ignored_outer_gradient_scope(abort):
    def fail(grad):
        raise RuntimeError("inner backward")

    model = nn.Linear(2, 2)
    x = torch.full((2, 2), 0.25, requires_grad=True)
    grad = torch.ones_like(x)
    counter = op_counter.FlopCounter(extra_ignore_modules=[nn.Linear])
    with op_counter.DispatchCounterMode([counter]):
        outer = model(x)
        inner = nn.Identity()(x * 3)

        def nested(g):
            if abort:
                inner.register_hook(fail)
                with pytest.raises(RuntimeError, match="inner backward"):
                    inner.backward(grad)
            else:
                inner.backward(grad)
            return g

        outer.register_hook(nested)
        outer.backward(grad)
    assert counter.get_counts()["Global"].get(torch.ops.aten.mm.default, 0) == 0


def test_custom_memory_rules_run_without_adding_module_counts_to_bytes():
    class Memory(op_counter.NeuromorphicMemoryAccessCounter):
        def __init__(self):
            super().__init__()
            self.outputs = []
            self.rules[("forward", nn.Linear)] = self.track

        def track(self, module, args, kwargs, out):
            self.outputs.append(out.numel())
            return out.numel()

    model = nn.Sequential(nn.Identity(), nn.Linear(2, 3, bias=False))
    memory = Memory()
    other = op_counter.ModuleCounter()
    other.rules[("forward", nn.Identity)] = lambda *args: 1
    with op_counter.ModuleCounterMode([memory, other], model=model, strict=True):
        model(torch.tensor([[1.0, 0.0]]))
    assert other.get_total() == 1
    assert memory.outputs == [3]
    assert (
        memory.get_total() == memory.get_counts()["Global"]["weight_read_bytes"] == 12
    )
