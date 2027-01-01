"""Compare energy estimates for trained Conv2d + IF stages on MNIST."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau
from torchvision.datasets import MNIST

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.energy_model_validation import (
    CROSS_ESTIMATORS,
    OUTPUT_DIR,
    ROOT,
    _estimate_cross_stage,
    _revision,
)
from spikingjelly.activation_based import functional, neuron


def _network():
    blocks = []
    for cin, cout, stride in ((1, 8, 2), (8, 16, 2), (16, 16, 1)):
        conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1)
        nn.init.constant_(conv.bias, 0.25)
        blocks.append(nn.Sequential(conv, neuron.IFNode(detach_reset=True)))
    return nn.Sequential(*blocks, nn.Flatten(), nn.Linear(16 * 7 * 7, 10))


def _logits(model, x, steps):
    functional.reset_net(model)
    return torch.stack([model(x) for _ in range(steps)]).mean(0)


def _train(model, data_root, path):
    train = MNIST(data_root, train=True, download=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    for _ in range(3):
        for batch in torch.randperm(len(train)).split(128):
            x = train.data[batch, None].float() / 255
            logits = _logits(model, x, 4)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(logits, train.targets[batch]).backward()
            optimizer.step()
    np.savez_compressed(path, **{k: v.numpy() for k, v in model.state_dict().items()})


@torch.no_grad()
def _measure(model, test, indices, steps, writer):
    correct = 0
    for batch in torch.arange(len(test)).split(128):
        x = test.data[batch, None].float() / 255
        predicted = _logits(model, x, steps).argmax(1)
        correct += int((predicted == test.targets[batch]).sum())
    print(f"T={steps}  accuracy={correct}/{len(test)}")

    blocks = model[:3]
    energy = []
    firing_rates = np.zeros(len(blocks))
    for index in indices:
        functional.reset_net(model)
        image = test.data[index].float() / 255
        x = image.expand(steps, 1, 1, 28, 28)
        stages = []
        for stage, block in enumerate(blocks, 1):
            spikes = torch.stack([block(frame) for frame in x])
            fired = int(spikes.count_nonzero())
            firing_rates[stage - 1] += fired / spikes.numel()
            costs = _estimate_cross_stage(block[0], x)
            values = [round(costs[name], 6) for name in CROSS_ESTIMATORS]
            writer.writerow(
                [
                    steps,
                    index,
                    int(test.targets[index]),
                    stage,
                    int(x.count_nonzero()),
                    x.numel(),
                    fired,
                    spikes.numel(),
                    *(f"{v:.6f}" for v in values),
                ]
            )
            stages.append(values)
            x = spikes
        energy.append(stages)
    print("Mean IF firing rates", (firing_rates / len(indices)).round(6))
    return np.array(energy)


def _summarize(steps, energy):
    # Sum six-decimal pJ values as integers to preserve ties (10^12 units per µJ).
    energy = np.rint(energy * 1e6).astype(np.int64)
    totals = energy.sum(axis=1)
    later = totals - energy[:, 0]
    simple = CROSS_ESTIMATORS.index("Simple")

    def tau_b(costs, i):
        tau = kendalltau(costs[:, simple], costs[:, i]).statistic
        return "NA" if np.isnan(tau) else f"{tau:.4f}"

    for i, name in enumerate(CROSS_ESTIMATORS):
        gap = np.abs(totals[:, simple] - totals[:, i]).mean()
        yield (
            steps,
            name,
            f"{totals[:, i].mean() / 1e12:.3f}",
            f"{later[:, i].mean() / 1e12:.3f}",
            f"{gap / 1e12:.3f}",
            f"{100 * energy[:, 0, i].sum() / totals[:, i].sum():.1f}",
            tau_b(totals, i),
            tau_b(later, i),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, required=True, help="torchvision MNIST directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "benchmark/output/energy_mnist"
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train a new checkpoint in the output directory",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    model = _network()
    weights = OUTPUT_DIR / "mnist_if.npz"
    if args.train:
        weights = args.output_dir / weights.name
        _train(model, args.data_root, weights)
    with np.load(weights, allow_pickle=False) as arrays:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in arrays.items()})
    print(f"SpikingJelly {_revision(ROOT)} | torch {torch.__version__} | CPU FP32")
    print("B=1. Mean absolute gap and Kendall tau-b compare each model with Simple.")
    print(f"{weights} SHA256 {hashlib.sha256(weights.read_bytes()).hexdigest()}")

    test = MNIST(args.data_root, train=False, download=True)
    indices = [
        i
        for digit in range(10)
        for i in (test.targets == digit).nonzero().flatten()[:10].tolist()
    ]
    summary = [
        (
            "steps",
            "estimator",
            "mean_uJ",
            "without_first_uJ",
            "mean_abs_gap_vs_simple_uJ",
            "first_stage_pct",
            "tau_b_vs_simple",
            "tau_b_without_first",
        )
    ]
    with (args.output_dir / "energy_mnist.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "steps",
                "test_index",
                "digit",
                "stage",
                "nonzero_inputs",
                "inputs",
                "spikes",
                "outputs",
                *(f"{name} (pJ)" for name in CROSS_ESTIMATORS),
            ]
        )
        for steps in (2, 4, 8):
            energy = _measure(model.eval(), test, indices, steps, writer)
            summary.extend(_summarize(steps, energy))

    with (args.output_dir / "energy_mnist_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        csv.writer(f, lineterminator="\n").writerows(summary)
    csv.writer(sys.stdout, lineterminator="\n").writerows(summary)


if __name__ == "__main__":
    main()
