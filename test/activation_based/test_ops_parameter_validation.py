import importlib

import pytest
import torch

from spikingjelly.activation_based import neuron, surrogate
from spikingjelly.activation_based.functional import neuron_implementation


def _valid_forward_args(family, device):
    x = torch.rand(3, 2, device=device)
    v = torch.zeros(2, device=device)
    common = dict(threshold=1.0, reset=0.0, detach_reset=False, alpha=4.0)
    tail = dict(store_v_seq=True, surrogate_id=0)
    if family == "if_":
        return dict(x=x, v=v, **common, **tail)
    if family == "lif":
        return dict(x=x, v=v, tau=2.0, decay_input=True, **common, **tail)
    if family == "plif":
        w = torch.tensor(0.0, device=device)
        return dict(x=x, v=v, w=w, decay_input=True, **common, **tail)
    if family == "qif":
        return dict(x=x, v=v, tau=2.0, rest=0.0, critical=0.8, a0=1.0, **common, **tail)
    if family == "eif":
        return dict(x=x, v=v, tau=2.0, rest=0.0, theta=0.8, delta=1.0, **common, **tail)
    w = torch.zeros(2, device=device)
    return dict(
        x=x,
        v=v,
        w=w,
        tau=2.0,
        rest=0.0,
        critical=0.8,
        a0=1.0,
        a=1.0,
        b=0.1,
        tau_w=2.0,
        **common,
        **tail,
    )


_FAMILIES = ("if_", "lif", "plif", "qif", "eif", "izhikevich")
_INVALID = (
    ("alpha", 0.0, "alpha must be finite and positive"),
    ("alpha", float("nan"), "alpha must be finite and positive"),
    ("surrogate_id", 7, r"surrogate_id must be in \[0, 6\]"),
    ("threshold", float("inf"), "threshold and reset must be finite"),
)


def _native_message(family, name, message):
    """Native CUDA kernels, preferred over Triton when built, word some errors differently."""
    if name == "threshold":
        return "threshold must be finite"
    if family in ("qif", "eif", "izhikevich"):
        return "invalid surrogate parameters"
    return message


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize("name, value, message", _INVALID)
def test_registered_neuron_forward_rejects_invalid_parameters_on_every_provider(
    family, name, value, message, device
):
    """The CPU provider is the Torch reference; it must validate like the kernels."""
    importlib.import_module(f"spikingjelly._ops.{family}")
    args = _valid_forward_args(family, device)
    namespace = "if" if family == "if_" else family
    forward = getattr(torch.ops, f"sj_{namespace}").forward
    forward(*args.values())  # the valid arguments are accepted

    args[name] = value
    if (
        neuron_implementation(namespace, torch.device(device))["implementation"]
        == "cuda"
    ):
        message = _native_message(family, name, message)
    with pytest.raises(ValueError, match=message):
        forward(*args.values())


@pytest.mark.parametrize("family", ("lif", "qif", "eif", "izhikevich"))
def test_cpu_neuron_forward_rejects_tau_rejected_by_the_kernels(family):
    importlib.import_module(f"spikingjelly._ops.{family}")
    args = _valid_forward_args(family, "cpu")
    args["tau"] = 0.5
    with pytest.raises(ValueError, match="tau must"):
        getattr(torch.ops, f"sj_{family}").forward(*args.values())


@pytest.mark.parametrize("device", _devices())
def test_lif_node_rejects_non_positive_surrogate_alpha_on_every_device(device):
    node = neuron.LIFNode(
        surrogate_function=surrogate.Sigmoid(alpha=-1.0), step_mode="m"
    ).to(device)
    with pytest.raises(ValueError, match="alpha must be finite and positive"):
        node(torch.rand(4, 2, 3, device=device))


class _SigmoidWithOwnGradient(surrogate.Sigmoid):
    """A user subclass that redefines the gradient of a built-in surrogate."""


def test_triton_surrogate_resolver_matches_built_in_classes_exactly():
    from spikingjelly._ops.surrogate_dispatch import resolve_sg_triton_id_and_alpha

    assert resolve_sg_triton_id_and_alpha(surrogate.ATan(alpha=3.0)) == (1, 3.0)
    with pytest.raises(NotImplementedError, match="_SigmoidWithOwnGradient"):
        resolve_sg_triton_id_and_alpha(_SigmoidWithOwnGradient())


@pytest.mark.parametrize("alpha", (0.0, -1.0, float("inf")))
def test_triton_surrogate_resolver_rejects_alpha_rejected_by_the_kernels(alpha):
    from spikingjelly._ops.surrogate_dispatch import resolve_sg_triton_id_and_alpha

    with pytest.raises(ValueError, match="alpha must be finite and positive"):
        resolve_sg_triton_id_and_alpha(surrogate.Sigmoid(alpha=alpha))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("name", ["lif_multi_step", "if_multi_step"])
def test_explicit_precision_path_rejects_non_positive_surrogate_alpha(name):
    """The neuron_storage kernels must reject what the automatic CUDA path rejects."""
    pytest.importorskip("triton")
    from spikingjelly.activation_based.functional import neuron as functional_neuron

    # alpha only enters the surrogate gradient, so training is the affected case.
    x = torch.rand(4, 2, 3, device="cuda", requires_grad=True)
    v = torch.zeros(2, 3, device="cuda")
    with pytest.raises(ValueError, match="alpha must be finite and positive"):
        getattr(functional_neuron, name)(
            x,
            v,
            surrogate_function=surrogate.Sigmoid(alpha=-1.0),
            neuron_storage="fp32",
        )
