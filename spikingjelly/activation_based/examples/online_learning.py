"""Train SLTT, OTTT or DPET on MNIST, reading seven new rows at each step.

用 SLTT、OTTT 或 DPET 训练 MNIST 网络，每步读入七行新像素。
"""

import argparse
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST

from spikingjelly.activation_based import functional, layer, neuron
from spikingjelly.activation_based.learning.online_learning import ottt_online_training


def _model(rule: str) -> nn.Sequential:
    projection = nn.Linear(7 * 28, 256)
    readout = nn.Linear(256, 10)
    if rule == "sltt":
        lif = neuron.SLTTLIFNode(decay_input=False, v_reset=None)
        return nn.Sequential(projection, lif, readout)
    pair = layer.OTTTLIF if rule == "ottt" else layer.DPETLIF
    return nn.Sequential(pair(projection), readout)


def _loader(root: str, train: bool) -> DataLoader:
    data = MNIST(root, train=train, download=True)
    rows = data.data.reshape(-1, 4, 7 * 28)
    return DataLoader(TensorDataset(rows, data.targets), batch_size=256, shuffle=train)


def _batches(
    loader: DataLoader, device: str
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    for pixels, labels in loader:
        yield (pixels.to(device) / 255 - 0.1307) / 0.3081, labels.to(device)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--rule", choices=["sltt", "ottt", "dpet"], default="dpet")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.manual_seed(830)
    net = _model(args.rule).to(args.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
    train = _loader(args.data_dir, True)
    test = _loader(args.data_dir, False)

    for epoch in range(args.epochs + 1):
        if epoch:
            net.train()
            total = 0.0
            for x, label in _batches(train, args.device):
                functional.reset_net(net)
                targets = label[:, None].expand(-1, x.size(1))
                loss, _ = ottt_online_training(
                    net,
                    optimizer,
                    x,
                    targets,
                    lambda y, t: F.cross_entropy(y, t) / x.size(1),
                    online=False,
                )
                total += loss * x.size(0)
            print(f"epoch {epoch} train loss {total.item() / len(train.dataset):.4f}")

        net.eval()
        correct = 0
        with torch.no_grad():
            for x, label in _batches(test, args.device):
                functional.reset_net(net)
                logits = sum(net(step) for step in x.unbind(1))
                correct += (logits.argmax(1) == label).sum()
        accuracy = correct.item() / len(test.dataset)
        print(f"{args.rule} epoch {epoch} test accuracy {accuracy:.2%}")


if __name__ == "__main__":
    _main()
