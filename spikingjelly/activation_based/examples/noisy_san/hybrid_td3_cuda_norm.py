import pickle
import random
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter

from core_cuda import MLPQFunction
from noisy_san import NoisyPopSpikeActor
from replay_buffer_norm import ReplayBuffer
from spikingjelly.activation_based import functional

SUP_R = {
    "Ant-v5": 6000,
    "HalfCheetah-v5": 12000,
    "Hopper-v5": 4000,
    "Walker2d-v5": 6000,
    "Humanoid-v5": 6000,
    "HumanoidStandup-v5": 180000,
    "InvertedDoublePendulum-v5": 10000,
    "BipedalWalker-v3": 320,
}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class SpikeActorDeepCritic(nn.Module):
    def __init__(
        self,
        observation_space,
        action_space,
        encoder_pop_dim,
        decoder_pop_dim,
        mean_range,
        std,
        spike_ts,
        beta,
        sigma_init,
        hidden_sizes=(256, 256),
        activation=nn.ReLU,
    ):
        super().__init__()
        obs_dim = observation_space.shape[0]
        act_dim = action_space.shape[0]
        act_limit = action_space.high[0]
        # build policy and value functions
        self.san = NoisyPopSpikeActor(
            obs_dim,
            act_dim,
            encoder_pop_dim,
            decoder_pop_dim,
            hidden_sizes,
            mean_range,
            std,
            spike_ts,
            act_limit,
            beta,
            sigma_init,
        )

        self.q1 = MLPQFunction(obs_dim, act_dim, hidden_sizes, activation)
        self.q2 = MLPQFunction(obs_dim, act_dim, hidden_sizes, activation)

    def act(self, obs, use_noise=True):
        with torch.no_grad():
            action = (
                self.san.act(obs).cpu().numpy()
                if not use_noise
                else self.san(obs).cpu().numpy()
            )
            functional.reset_net(self.san)
            return action


def hybrid_td3(
    env_name,
    actor_critic=SpikeActorDeepCritic,
    ac_kwargs=dict(),
    seed=0,
    steps_per_epoch=10000,
    epochs=100,
    replay_size=int(1e6),
    gamma=0.99,
    polyak=0.995,
    san_lr=1e-4,
    q_lr=1e-3,
    batch_size=100,
    start_steps=10000,
    update_after=1000,
    update_every=50,
    target_noise=0.2,
    noise_clip=0.5,
    policy_delay=2,
    num_test_episodes=10,
    max_ep_len=1000,
    save_freq=5,
    norm_clip_limit=3,
    norm_update=50,
    tb_comment="",
    model_idx=0,
    root_dir=".",
):
    # Set device
    device = torch.device("cuda")

    # Set random seed
    setup_seed(seed)

    env, test_env = gym.make(env_name), gym.make(env_name)
    obs_dim = env.observation_space.shape
    act_dim = env.action_space.shape[0]

    # Action limit for clamping: critically, assumes all dimensions share the same bound!
    act_limit = env.action_space.high[0]

    # Create actor-critic module and target networks
    ac = actor_critic(env.observation_space, env.action_space, **ac_kwargs)
    ac_targ = deepcopy(ac)
    ac.to(device)
    ac_targ.to(device)

    ac_targ.requires_grad_(False)

    cn_length = ac.san.get_colored_noise_length()

    # Experience buffer
    replay_buffer = ReplayBuffer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        size=replay_size,
        clip_limit=norm_clip_limit,
        norm_update_every=norm_update,
        spike_ts=ac_kwargs["spike_ts"],
        cn_length=cn_length,
    )

    # Set up function for computing TD3 Q-losses
    def compute_loss_q(data):
        o, a, r, o2, d = (
            data["obs"],
            data["act"],
            data["rew"],
            data["obs2"],
            data["done"],
        )

        q1 = ac.q1(o, a)
        q2 = ac.q2(o, a)

        # Bellman backup for Q functions
        with torch.no_grad():
            san_targ = ac_targ.san.act(o2)
            functional.reset_net(ac_targ.san)

            # Target policy smoothing
            epsilon = torch.randn_like(san_targ) * target_noise
            epsilon = torch.clamp(epsilon, -noise_clip, noise_clip)
            a2 = san_targ + epsilon
            a2 = torch.clamp(a2, -act_limit, act_limit)

            # Target Q-values
            q1_san_targ = ac_targ.q1(o2, a2)
            q2_san_targ = ac_targ.q2(o2, a2)
            q_san_targ = torch.min(q1_san_targ, q2_san_targ)
            backup = r + gamma * (1 - d) * q_san_targ

        # MSE loss against Bellman backup
        loss_q1 = ((q1 - backup) ** 2).mean()
        loss_q2 = ((q2 - backup) ** 2).mean()
        return loss_q1 + loss_q2

    def compute_loss_san(data):
        o = data["obs"]
        ac.san.load_colored_noise(data["cn"])
        q1_san = ac.q1(o, ac.san(o))
        functional.reset_net(ac.san)

        noise_sigma = ac.san.get_noise_sigma()
        k = max(0, test_mean_reward) / SUP_R[env_name]

        return -q1_san.mean() + k * torch.pow(noise_sigma, 2)

    # Set up optimizers for policy and q-function
    san_optimizer = Adam(ac.san.parameters(), lr=san_lr)
    q_optimizer = Adam([*ac.q1.parameters(), *ac.q2.parameters()], lr=q_lr)

    def update(data, timer):
        # First run one gradient descent step for Q1 and Q2
        q_optimizer.zero_grad()
        compute_loss_q(data).backward()
        q_optimizer.step()

        # Possibly update pi and target networks
        if timer % policy_delay == 0:
            ac.q1.requires_grad_(False)
            san_optimizer.zero_grad()
            compute_loss_san(data).backward()
            san_optimizer.step()
            ac.q1.requires_grad_(True)

            # Finally, update target networks by polyak averaging.
            with torch.no_grad():
                for p, p_targ in zip(ac.parameters(), ac_targ.parameters()):
                    p_targ.mul_(polyak)
                    p_targ.add_((1 - polyak) * p)

    def get_action(o, use_noise=True):
        return ac.act(
            torch.as_tensor(o, dtype=torch.float32, device=device), use_noise=use_noise
        ).reshape(act_dim)

    def test_agent():
        test_reward_sum = 0
        for _ in range(num_test_episodes):
            o, _ = test_env.reset()
            for _ in range(max_ep_len):
                a = get_action(replay_buffer.normalize_obs(o), use_noise=False)
                o, r, terminated, truncated, _ = test_env.step(a)
                test_reward_sum += r
                if terminated or truncated:
                    break
        return test_reward_sum / num_test_episodes

    save_test_reward = []
    save_test_reward_steps = []
    model_dir = Path(root_dir) / "params" / f"hybrid-td3_{tb_comment}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_prefix = model_dir / f"model{model_idx}"

    def save_model(tag):
        torch.save(ac.san.cpu().state_dict(), f"{model_prefix}_{tag}.pt")
        ac.san.to(device)
        with open(f"{model_prefix}_{tag}_mean_var.p", "wb") as f:
            pickle.dump([replay_buffer.mean, replay_buffer.var], f)

    writer = SummaryWriter(log_dir=model_dir / "tb" / str(seed))
    test_mean_reward = 0.0
    total_steps = steps_per_epoch * epochs
    env.action_space.seed(seed)
    o, _ = env.reset(seed=seed)
    ep_len = 0
    max_test_reward = -float("inf")

    ac.san.reset_noise(max_ep_len + 1)

    # Main loop: collect experience in env and update/log each epoch
    for t in range(total_steps):
        if t <= start_steps:
            a = env.action_space.sample()
        else:
            a = get_action(replay_buffer.normalize_obs(o), use_noise=True)

        # Step the env
        o2, r, terminated, truncated, _ = env.step(a)
        ep_len += 1
        replay_buffer.store(o, a, r, o2, terminated, ac.san.get_colored_noise())
        o = o2

        if terminated or truncated or ep_len == max_ep_len:
            o, _ = env.reset()
            ep_len = 0
            ac.san.reset_noise(max_ep_len + 1)

        # Update handling
        if t >= update_after and t % update_every == 0:
            for j in range(update_every):
                batch = replay_buffer.sample_batch(device, batch_size)
                update(data=batch, timer=j)

            ac.san.cancel_load()

        # End of epoch handling
        if (t + 1) % steps_per_epoch == 0:
            epoch = (t + 1) // steps_per_epoch

            # Test the performance of the deterministic version of the agent
            test_mean_reward = test_agent()
            save_test_reward.append(test_mean_reward)
            save_test_reward_steps.append(t + 1)
            print(
                "Model: ",
                model_idx,
                " Steps: ",
                t + 1,
                " Mean Reward: ",
                test_mean_reward,
            )

            if (
                epoch % save_freq == 0 or epoch == epochs
            ) and test_mean_reward > max_test_reward:
                save_model("best")
                max_test_reward = test_mean_reward
            if epoch == epochs:
                save_model("last")

            noise_sigma = ac.san.get_noise_sigma()
            writer.add_scalar(
                tag="nsn", scalar_value=noise_sigma.item(), global_step=epoch
            )

    env.close()
    test_env.close()

    with open(f"{model_prefix}_test_rewards.p", "wb") as f:
        pickle.dump([save_test_reward, save_test_reward_steps], f)
    writer.close()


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
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--root_dir", type=str, default=".")
    parser.add_argument(
        "--beta",
        type=float,
        default=0.0,
        help="the exponent for the power-spectrum of the generated noise",
    )
    parser.add_argument(
        "--sigma_init",
        type=float,
        default=0.5,
        help="the sigma for the generated noise",
    )
    args = parser.parse_args()

    AC_KWARGS = dict(
        hidden_sizes=[256, 256],
        encoder_pop_dim=args.encoder_pop_dim,
        decoder_pop_dim=args.decoder_pop_dim,
        mean_range=(-3, 3),
        std=math.sqrt(args.encoder_var),
        spike_ts=5,
        beta=args.beta,
        sigma_init=args.sigma_init,
    )

    COMMENT = args.env + "_NoisySAN_B" + str(args.beta) + "_S" + str(args.sigma_init)

    for num in range(args.start_model_idx, args.start_model_idx + args.num_model):
        seed = num * 10
        hybrid_td3(
            env_name=args.env,
            actor_critic=SpikeActorDeepCritic,
            ac_kwargs=AC_KWARGS,
            san_lr=1e-4,
            gamma=0.99,
            seed=seed,
            epochs=args.epochs,
            norm_clip_limit=3.0,
            tb_comment=COMMENT,
            model_idx=num,
            root_dir=args.root_dir,
        )
