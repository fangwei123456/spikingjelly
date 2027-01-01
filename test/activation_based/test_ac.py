import pytest
import torch
import torch.nn as nn

from spikingjelly.activation_based import functional, neuron, op_counter
from spikingjelly.activation_based.model.sew_resnet import sew_resnet18
from _op_counter_test_utils import TinySNN


def test_ac_basic():
    net = sew_resnet18(cnf="ADD", spiking_neuron=neuron.LIFNode, detach_reset=True)
    functional.set_step_mode(net, "m")
    x = torch.randn(1, 2, 3, 32, 32)

    counter = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter]):
        _ = net(x)

    records = counter.get_counts()
    assert "Global" in records
    assert any("conv" in k for k in records.keys())
    assert any("fc" in k for k in records.keys())

    total = counter.get_total()
    assert total > 0


def test_ac_covers_more_than_synop():
    net = nn.Sequential(
        nn.Linear(100, 50),
        nn.BatchNorm1d(50),
    )
    x = torch.randn(32, 100)

    synop_counter = op_counter.SynOpCounter()
    ac_counter = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([synop_counter, ac_counter]):
        _ = net(x)

    total_synop = synop_counter.get_total()
    total_ac = ac_counter.get_total()
    assert total_synop == 0, "float×float matmul should produce 0 SynOps"
    assert total_ac > total_synop


def test_ac_spike_increases_total():
    net = nn.Conv2d(3, 3, kernel_size=3, padding=1)
    all_zero = torch.zeros(8, 3, 224, 224)  # all-zero → no spike-driven ACs in conv
    all_one = torch.ones(8, 3, 224, 224)  # all-one → maximum spike-driven ACs

    counter1 = op_counter.ACCounter()
    counter2 = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter1]):
        _ = net(all_zero)
    with op_counter.DispatchCounterMode([counter2]):
        _ = net(all_one)

    ac_all_zero = counter1.get_total()
    ac_all_one = counter2.get_total()
    assert ac_all_one > ac_all_zero


def test_ac_element_wise_add():
    x = torch.randn(32, 64)
    y = torch.randn(32, 64)

    counter = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter]):
        _ = x + y

    assert counter.get_total() == x.numel()
    assert (
        counter.count(torch.ops.aten.add.Tensor, (x,), {"other": y}, x + y) == x.numel()
    )


def test_inplace_add_respects_count_override():
    class Double(op_counter.ACCounter):
        def count(self, *args, **kwargs):
            return 2 * super().count(*args, **kwargs)

    x = torch.zeros(4)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0])
    counter = Double()
    with op_counter.DispatchCounterMode([counter]):
        x.add_(y)
    assert counter.get_total() == 4


def test_ac_matmul_float_vs_spike():
    model = nn.Linear(100, 50, bias=False)
    float_x = torch.randn(32, 100)
    spike_x = (torch.rand(32, 100) > 0.8).float()

    counter_float = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter_float]):
        model(float_x)
    assert counter_float.get_total() == 0, "float×float should produce 0 AC"

    counter_spike = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter_spike]):
        model(spike_x)
    expected = int(spike_x.count_nonzero().item()) * 50
    assert counter_spike.get_total() == expected


def test_ac_ignore():
    net = TinySNN()
    x = torch.randn(2, 2, 3, 8, 8)

    counter_full = op_counter.ACCounter(extra_ignore_modules=[neuron.BaseNode])
    counter_no_bn = op_counter.ACCounter(
        extra_ignore_modules=[nn.BatchNorm2d, neuron.BaseNode]
    )

    with op_counter.DispatchCounterMode([counter_full]):
        net(x)
    with op_counter.DispatchCounterMode([counter_no_bn]):
        net(x)

    total_full = counter_full.get_total()
    total_no_bn = counter_no_bn.get_total()
    assert total_no_bn < total_full


def test_ac_preserves_large_transposed_convolution_reduction():
    size = 192
    model = nn.ConvTranspose2d(64, 1, kernel_size=3, padding=1, bias=False)
    x = torch.ones(1, 64, size, size)
    x[0, 0, size // 2, size // 2] = 0
    counter = op_counter.ACCounter()

    with op_counter.DispatchCounterMode([counter]):
        model(x)

    assert counter.get_total() == 64 * (3 * size - 2) ** 2 - 9


@pytest.mark.parametrize("sigmoid", [torch.sigmoid, torch.Tensor.sigmoid_])
def test_ac_counts_sigmoid(sigmoid):
    x = torch.rand(10)
    counter = op_counter.ACCounter()
    with op_counter.DispatchCounterMode([counter]):
        sigmoid(x)
    assert counter.get_total() == x.numel()
