"""Train SLTT, OTTT or DPET on CIFAR-100 with six steps per image.

在 CIFAR-100 上训练 SLTT、OTTT 或 DPET。同一张图像输入六步，序列末更新参数。
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR100
from torchvision.transforms import v2

from spikingjelly.activation_based import functional, layer, neuron
from spikingjelly.activation_based.learning.online_learning import ottt_online_training

_STEPS = 6


class _VGG11(nn.Module):
    def __init__(self, rule: str, bf16: bool = False) -> None:
        super().__init__()
        self.bf16 = bf16
        blocks = []
        inputs = 3
        for widths, pool in (
            ((64, 128), 2),
            ((256, 256), 2),
            ((512, 512), 2),
            ((512, 512), 4),
        ):
            for width in widths:
                conv = nn.Conv2d(inputs, width, 3, padding=1)
                nn.init.kaiming_normal_(
                    conv.weight, mode="fan_out", nonlinearity="relu"
                )
                nn.init.zeros_(conv.bias)
                if rule == "sltt":
                    blocks.append(conv)
                    blocks.append(
                        neuron.SLTTLIFNode(
                            decay_input=False, v_reset=None, detach_reset=False
                        )
                    )
                elif rule == "ottt":
                    blocks.append(layer.OTTTLIF(conv, detach_reset=False))
                else:
                    blocks.append(layer.DPETLIF(conv))
                blocks.append(nn.BatchNorm2d(width))
                inputs = width
            blocks.append(nn.AvgPool2d(pool))

        self.features = nn.Sequential(*blocks)
        readout = nn.Linear(512, 100)
        nn.init.normal_(readout.weight, std=0.01)
        nn.init.zeros_(readout.bias)
        self.classifier = nn.Sequential(nn.Flatten(), layer.Dropout(0.1), readout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # End autocast before each backward, so weight casts never span two graphs.
        with torch.autocast(x.device.type, torch.bfloat16, enabled=self.bf16):
            return self.classifier(self.features(x))


def _cutout(image: torch.Tensor) -> torch.Tensor:
    y, x = torch.randint(32, (2,)).tolist()
    image[:, max(0, y - 8) : y + 8, max(0, x - 8) : x + 8] = 0
    return image


def _loader(root: str, train: bool) -> DataLoader:
    normalize = transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    if train:
        pipeline = [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.AutoAugment(transforms.AutoAugmentPolicy.CIFAR10),
            transforms.ToTensor(),
            _cutout,
            normalize,
        ]
    else:
        pipeline = [transforms.ToTensor(), normalize]
    data = CIFAR100(
        root, train=train, transform=transforms.Compose(pipeline), download=True
    )
    return DataLoader(
        data,
        batch_size=128,
        shuffle=train,
        drop_last=train,
        num_workers=4,
        pin_memory=True,
    )


@torch.no_grad()
def _clip_gradients(features: nn.Module) -> None:
    # Adaptive gradient clipping per output channel, or per vector for BN and biases.
    for p in features.parameters():
        if p.grad is None:
            continue
        dims = tuple(range(1, p.ndim)) if p.ndim > 1 else (0,)
        weight_norm = torch.linalg.vector_norm(p, dim=dims, keepdim=True)
        limit = 0.008 * weight_norm.clamp_min(1e-3)
        norm = torch.linalg.vector_norm(p.grad, dim=dims, keepdim=True)
        p.grad.mul_(torch.where(norm > limit, limit / norm.clamp_min(1e-3), 1.0))


def _tet_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return 0.95 * F.cross_entropy(logits, target) + 0.05 * F.mse_loss(
        logits, torch.ones_like(logits)
    )


@torch.no_grad()
def _accuracy(net: nn.Module, test: DataLoader, device: torch.device) -> float:
    net.eval()
    correct = 0
    for images, labels in test:
        x = images.to(device)
        functional.reset_net(net)
        logits = sum(net(x).float() for _ in range(_STEPS))
        correct += (logits.argmax(1) == labels.to(device)).sum()
    return correct.item() / len(test.dataset)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--rule", choices=["sltt", "ottt", "dpet"], default="dpet")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Save each epoch and resume if this file exists.",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(2025)
    device = torch.device(args.device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    net = _VGG11(args.rule, bf16).to(device)
    criterion = torch.autocast(device.type, torch.bfloat16, enabled=bf16)(_tet_loss)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)
    optimizer.register_step_pre_hook(lambda *_: _clip_gradients(net.features))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train = _loader(args.data_dir, True)
    test = _loader(args.data_dir, False)
    mix = v2.RandomChoice(
        [v2.MixUp(alpha=0.2, num_classes=100), v2.CutMix(alpha=1.0, num_classes=100)]
    )

    start = 0
    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint and args.checkpoint.exists():
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["rule"] != args.rule or saved["scheduler"]["T_max"] != args.epochs:
            parser.error("Checkpoint requires the same --rule and --epochs")
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        if device.type == "cuda" and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        start = saved["epoch"] + 1
        del saved

    print(
        f"rule={args.rule} device={device} bf16={bf16} steps={_STEPS} "
        f"epochs={args.epochs} start={start} train={len(train.dataset)} "
        f"test={len(test.dataset)}",
        flush=True,
    )
    for epoch in range(start, args.epochs + 1):
        begin = time.monotonic()
        if epoch:
            net.train()
            total = 0.0
            lr = optimizer.param_groups[0]["lr"]
            for batch, (images, labels) in enumerate(train):
                images, labels = mix(images, labels)
                x, y = images.to(device), labels.to(device)
                functional.reset_net(net)
                loss, _ = ottt_online_training(
                    net,
                    optimizer,
                    x[:, None].expand(-1, _STEPS, -1, -1, -1),
                    y[:, None].expand(-1, _STEPS, -1),
                    criterion,
                    online=False,
                )
                total += loss
                if epoch == 1 and batch == 0:
                    print(
                        f"first_batch_loss_per_step={loss.item() / _STEPS:.5f}",
                        flush=True,
                    )
            mean_loss = total.item() / (len(train) * _STEPS)
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            scheduler.step()
            print(
                f"epoch={epoch} lr={lr:.7g} train_loss_per_step={mean_loss:.5f}",
                flush=True,
            )

        accuracy = _accuracy(net, test, device)
        print(
            f"{args.rule} epoch={epoch} test_top1={accuracy:.2%} "
            f"seconds={time.monotonic() - begin:.1f}",
            flush=True,
        )

        if epoch and args.checkpoint:
            temp = args.checkpoint.with_name(args.checkpoint.name + ".tmp")
            torch.save(
                {
                    "rule": args.rule,
                    "epoch": epoch,
                    "model": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                },
                temp,
            )
            temp.replace(args.checkpoint)


if __name__ == "__main__":
    _main()
