"""Run a locally verified Qwen3.5 Decision release with imported calibration.

The example consumes trusted custom model code. Calibration is a tensor/primitive
packet with a ``calibration`` key. Source identity and data selection remain the
application's responsibility. This is inference, with no weight updates.
"""

import argparse
import json
from pathlib import Path

import torch

from spikingjelly.activation_based.ann2snn import Decision1SNNRecipe, ModuleConverter


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from transformers import AutoModel

    packet = torch.load(args.calibration, map_location="cpu", weights_only=True)
    model = AutoModel.from_pretrained(
        args.model, trust_remote_code=True, local_files_only=True, device=args.device
    )
    model.decision = model.runtime.model = ModuleConverter(
        Decision1SNNRecipe(packet["calibration"]), device=args.device
    ).convert(model.decision)
    request = json.loads(args.request.read_text())
    with torch.inference_mode():
        result = model.system_one(
            state=request["state"], questions=request["questions"]
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
