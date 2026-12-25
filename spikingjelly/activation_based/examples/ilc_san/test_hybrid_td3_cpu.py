import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ilc_san import PopSpikeActor
from replay_buffer_norm import ReplayBuffer
from spikingjelly.activation_based import functional
from spikingjelly.activation_based.examples._rl_checkpoint import _load_san_checkpoint


@torch.no_grad()
def test_mujoco_render(
    san_model_file,
    mean_var_file,
    env_fn,
    encoder_pop_dim,
    decoder_pop_dim,
    mean_range,
    std,
    spike_ts,
    encode,
    decode,
    hidden_sizes=(256, 256),
    norm_clip_limit=3,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Set environment
    test_env = env_fn()
    obs_dim = test_env.observation_space.shape[0]
    act_dim = test_env.action_space.shape[0]
    act_limit = test_env.action_space.high[0]

    # Replay buffer for running z-score norm
    replay_buffer = ReplayBuffer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        size=1,
        clip_limit=norm_clip_limit,
        norm_update_every=1,
    )
    state, replay_buffer.mean, replay_buffer.var = _load_san_checkpoint(
        san_model_file, mean_var_file
    )

    # SAN
    san = PopSpikeActor(
        obs_dim,
        act_dim,
        encoder_pop_dim,
        decoder_pop_dim,
        hidden_sizes,
        mean_range,
        std,
        spike_ts,
        encode,
        decode,
        act_limit,
    )

    san.load_state_dict(state)
    san.to(device)

    o, _ = test_env.reset()
    ep_ret = 0
    for _ in range(1000):
        obs = torch.as_tensor(
            replay_buffer.normalize_obs(o), dtype=torch.float32, device=device
        )
        a = np.clip(san(obs).cpu().numpy(), -act_limit, act_limit)
        functional.reset_net(san)
        o, r, terminated, truncated, _ = test_env.step(a.reshape(act_dim))
        ep_ret += r
        if terminated or truncated:
            break

    test_env.close()
    return ep_ret


if __name__ == "__main__":
    import argparse
    import math

    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah-v5")
    parser.add_argument("--encoder_pop_dim", type=int, default=10)
    parser.add_argument("--decoder_pop_dim", type=int, default=10)
    parser.add_argument("--encoder_var", type=float, default=0.15)
    parser.add_argument("--start_model_idx", type=int, default=0)
    parser.add_argument("--num_model", type=int, default=10)
    parser.add_argument("--root_dir", type=str, default=".")
    parser.add_argument(
        "--encode",
        type=str,
        default="pop-det",
        choices=["pop-det", "pop-ran", "pop-raw"],
    )
    parser.add_argument(
        "--decode",
        type=str,
        default="last-mem",
        choices=["fr-mlp", "last-mem", "max-mem", "max-abs-mem", "mean-mem"],
    )
    args = parser.parse_args()

    mean_range = (-3, 3)
    std = math.sqrt(args.encoder_var)
    spike_ts = 5

    model_dir = (
        Path(args.root_dir)
        / "params"
        / f"hybrid-td3_ilc-san-{args.env}-{args.encode}-{args.decode}"
    )
    reward_list = []

    for model_idx in range(args.start_model_idx, args.start_model_idx + args.num_model):
        prefix = model_dir / f"model{model_idx}"
        with open(f"{prefix}_test_rewards.p", "rb") as f:
            test_reward, _ = pickle.load(f)
        # ILC-SAN selects checkpoints every fifth epoch and at the end.
        best_rewards = [max([test_reward[-1], *test_reward[4::5]])]

        for tag in ("last", "best"):
            reward = test_mujoco_render(
                f"{prefix}_{tag}.pt",
                f"{prefix}_{tag}_mean_var.p",
                lambda: gym.make(args.env),
                args.encoder_pop_dim,
                args.decoder_pop_dim,
                mean_range,
                std,
                spike_ts,
                args.encode,
                args.decode,
            )
            best_rewards.append(reward)

        print("Model", model_idx, ", Reward:", best_rewards)

        reward_list.append(max(best_rewards))

    print("------------------------------------------------")
    print("mean: ", np.mean(reward_list))
    if len(reward_list) > 1:
        print("std: ", np.std(reward_list, ddof=1))
