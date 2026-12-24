import argparse
import os
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import ptan
from spikingjelly.activation_based import functional
from utils import atari_wrappers, common, model

PLAY_STEPS = 4
MODEL_SAVE_FREQUENCY = 10**5

# Full evaluation phases of length T (Double DQN)
EVAL_LEN = 125000


def _save_checkpoint(state, path):
    # A failed write must leave the previous checkpoint intact.
    with TemporaryDirectory(dir=os.path.dirname(path)) as tmp_dir:
        tmp_path = os.path.join(tmp_dir, "checkpoint.pth")
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)


def make_env(params, training=True):
    env = atari_wrappers.make_atari(
        params["env_name"], params["repeat_action_probability"]
    )
    return atari_wrappers.wrap_deepmind(env, training)


@torch.no_grad()
def _eval_step(env, obs, net, device, selector):
    state = ptan.agent.default_states_preprocessor([obs]).to(device)
    q = net(state).cpu().numpy()
    obs, reward, terminated, truncated, _ = env.step(selector(q).item())
    functional.reset_net(net)
    return obs, reward, terminated or truncated, q.max()


def eval_Q(env, net, cuda):
    device = torch.device("cuda" if cuda else "cpu")
    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=0.05)
    value_estimate = 0.0
    done = True
    for _ in range(EVAL_LEN):
        if done:
            obs, _ = env.reset()
        obs, _, done, value = _eval_step(env, obs, net, device, selector)
        value_estimate += value
    return value_estimate / EVAL_LEN


def test(env, net, n_episodes, cuda):
    device = torch.device("cuda" if cuda else "cpu")
    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=0.05)
    total_reward = 0.0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            obs, reward, done, _ = _eval_step(env, obs, net, device, selector)
            total_reward += reward
    return total_reward / n_episodes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cuda", default=False, action="store_true", help="Enable cuda"
    )
    parser.add_argument("--game", type=str, default="breakout", help="Atari game")
    parser.add_argument("--T", type=int, default=8, help="The simulation time")
    parser.add_argument(
        "--dec_type",
        type=str,
        default="max-mem",
        help="The type of SNN decoder, e.g. max-mem, mean-mem, max-abs-mem, last-mem, fr-mlp",
    )
    parser.add_argument(
        "--early_stop",
        default=False,
        action="store_true",
        help="Use stop reward to stop early",
    )
    parser.add_argument(
        "--eval_q", default=False, action="store_true", help="Record the Q-value (eval)"
    )
    parser.add_argument(
        "--sticky_actions",
        default=False,
        action="store_true",
        help="Use sticky actions",
    )
    parser.add_argument(
        "--frame_num", type=int, default=20 * 10**6, help="The number of frames"
    )
    parser.add_argument("--seed", type=int, default=12, help="Random seed to use")
    args = parser.parse_args()

    device = torch.device("cuda" if args.cuda else "cpu")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    game = args.game + "-sa" if args.sticky_actions else args.game
    params = common.HYPERPARAMS[game]
    results_dir = f"results/{game}/snn/seed={args.seed}/T={args.T}/{args.dec_type}"
    test_writer = SummaryWriter(log_dir=results_dir)

    batch_size = params["batch_size"] * PLAY_STEPS

    env = make_env(params)
    test_env = make_env(params, training=False)

    writer = SummaryWriter(comment=f"-{game}-dsqn_seed={args.seed}")
    net = model.DSQN(
        (len(env.observation_space), *env.observation_space[0].shape),
        env.action_space.n,
        args.T,
        args.dec_type,
        args.cuda,
    ).to(device)
    tgt_net = ptan.agent.TargetNet(net)
    selector = ptan.actions.EpsilonGreedyActionSelector(epsilon=params["epsilon_start"])
    epsilon_tracker = common.EpsilonTracker(selector, params)
    agent = ptan.agent.DQNAgent(net, selector, device=device)

    exp_source = ptan.experience.ExperienceSourceFirstLast(
        env, agent, gamma=params["gamma"], steps_count=1, seed=args.seed
    )
    buffer = ptan.experience.ExperienceReplayBuffer(
        exp_source, buffer_size=params["replay_size"]
    )
    optimizer = optim.Adam(net.parameters(), lr=params["learning_rate"])

    frame_idx = 0
    max_frame_idx = 0
    max_reward = -float("Inf")

    backup_path = os.path.join(results_dir, "dsqn_" + args.game + "_backup.pth")
    if os.path.exists(backup_path):
        print("Reloading!")
        checkpoint = torch.load(backup_path, map_location=device)
        net.load_state_dict(checkpoint["net"])
        tgt_net.sync()
        optimizer.load_state_dict(checkpoint["optimizer"])
        frame_idx = checkpoint["frame_idx"]
        max_frame_idx = checkpoint["max_frame_idx"]
        max_reward = checkpoint["max_reward"]
        if frame_idx < args.frame_num:
            # Checkpoints omit replay data. Refill without advancing the training clock.
            epsilon_tracker.frame(frame_idx)
            buffer.populate(min(frame_idx, params["replay_initial"]))
            exp_source.pop_total_rewards()

    print("------------------------------------------------")
    print("Frame: %d / %d" % (frame_idx, args.frame_num))
    print("Max Frame Idx: ", max_frame_idx, ", Max Reward: ", max_reward)
    print("------------------------------------------------")

    with common.RewardTracker(writer, frame_idx) as reward_tracker:
        while frame_idx < args.frame_num:
            play_steps = min(PLAY_STEPS, args.frame_num - frame_idx)
            buffer.populate(play_steps)
            frame_idx += play_steps
            epsilon_tracker.frame(frame_idx)

            for reward in exp_source.pop_total_rewards():
                reward_tracker.reward(reward, frame_idx, selector.epsilon)

            if len(buffer) >= params["replay_initial"]:
                optimizer.zero_grad()
                batch = buffer.sample(batch_size)
                loss_v = common.calc_loss_dqn(
                    batch,
                    net,
                    tgt_net.target_model,
                    gamma=params["gamma"],
                    cuda=args.cuda,
                    cuda_async=True,
                )
                loss_v.backward()
                optimizer.step()

                functional.reset_net(net)
                functional.reset_net(tgt_net.target_model)

                if frame_idx % params["target_net_sync"] < play_steps:
                    tgt_net.sync()

            evaluate = frame_idx % MODEL_SAVE_FREQUENCY < play_steps
            if evaluate:
                # Save the best-performance model
                test_reward = test(test_env, net, n_episodes=30, cuda=args.cuda)
                if test_reward > max_reward:
                    max_reward = test_reward
                    max_frame_idx = frame_idx
                    _save_checkpoint(
                        net.state_dict(),
                        os.path.join(results_dir, "dsqn_" + args.game + ".pth"),
                    )

                print("------------------------------------------------")
                test_writer.add_scalar(game + "/reward", test_reward, frame_idx)
                print(
                    "F: %d, Max-F: %d, R: %.1f, Max-R: %.1f"
                    % (frame_idx, max_frame_idx, test_reward, max_reward)
                )

                if args.eval_q:
                    eval_q = eval_Q(test_env, net, cuda=args.cuda)
                    print("Eval-Q: %.1f" % (eval_q))
                    test_writer.add_scalar(game + "/eval_q", eval_q, frame_idx)

                print("------------------------------------------------")

            if evaluate or frame_idx == args.frame_num:
                _save_checkpoint(
                    {
                        "net": net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "frame_idx": frame_idx,
                        "max_frame_idx": max_frame_idx,
                        "max_reward": max_reward,
                    },
                    backup_path,
                )

            if evaluate and args.early_stop and test_reward > params["stop_reward"]:
                print("Solved in %d frames!" % frame_idx)
                break

    print("Max Frame Idx: ", max_frame_idx, ", Max Reward: ", max_reward)

    env.close()
    test_env.close()
    test_writer.close()
