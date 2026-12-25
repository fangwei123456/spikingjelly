import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


def _save_checkpoint(state, path):
    # Stage on the same filesystem so a failed write leaves the old checkpoint intact.
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as tmp_dir:
        staged = Path(tmp_dir) / path.name
        torch.save(state, staged)
        staged.replace(path)


def _save_san_checkpoint(path, actor, replay_buffer):
    _save_checkpoint(
        {
            "state_dict": actor.state_dict(),
            "mean": torch.from_numpy(replay_buffer.mean),
            "var": torch.from_numpy(replay_buffer.var),
        },
        path,
    )


def _load_san_checkpoint(path, mean_var_path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        return state["state_dict"], state["mean"].numpy(), state["var"].numpy()

    # Older SAN runs stored a bare state dict and a separate normalization file.
    with open(mean_var_path, "rb") as f:
        mean, var = pickle.load(f)
    return state, mean, var
