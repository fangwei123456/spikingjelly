import sys
import time

import numpy as np
import torch
import torch.nn as nn

# Gymnasium environment ID and early stopping reward.
_GAMES = {
    "atlantis": ("ALE/Atlantis-v5", 500000.0),
    "beam_rider": ("ALE/BeamRider-v5", 15000.0),
    "boxing": ("ALE/Boxing-v5", 150.0),
    "breakout": ("ALE/Breakout-v5", 1000.0),
    "crazy_climber": ("ALE/CrazyClimber-v5", 200000.0),
    "gopher": ("ALE/Gopher-v5", 20000.0),
    "jamesbond": ("ALE/Jamesbond-v5", 1000.0),
    "kangaroo": ("ALE/Kangaroo-v5", 25000.0),
    "krull": ("ALE/Krull-v5", 10000.0),
    "name_this_game": ("ALE/NameThisGame-v5", 20000.0),
    "pong": ("ALE/Pong-v5", 20.5),
    "road_runner": ("ALE/RoadRunner-v5", 100000.0),
    "space_invaders": ("ALE/SpaceInvaders-v5", 5000.0),
    "star_gunner": ("ALE/StarGunner-v5", 100000.0),
    "tennis": ("ALE/Tennis-v5", 20.0),
    "tutankham": ("ALE/Tutankham-v5", 500.0),
    "video_pinball": ("ALE/VideoPinball-v5", 500000.0),
}

HYPERPARAMS = {
    game + suffix: {
        "env_name": env_name,
        "repeat_action_probability": probability,
        "stop_reward": stop_reward,
        "replay_size": 10**6,
        "replay_initial": 50000,
        "target_net_sync": 10000,
        "epsilon_frames": 10**6,
        "epsilon_start": 1.0,
        "epsilon_final": 0.1,
        "learning_rate": 0.00025,
        "gamma": 0.99,
        "batch_size": 32,
    }
    for game, (env_name, stop_reward) in _GAMES.items()
    for suffix, probability in (("", 0.0), ("-sa", 0.25))
}


def unpack_batch(batch):
    states, actions, rewards, dones, last_states = [], [], [], [], []
    for exp in batch:
        states.append(exp.state)
        actions.append(exp.action)
        rewards.append(exp.reward)
        dones.append(exp.last_state is None)
        last_states.append(exp.state if exp.last_state is None else exp.last_state)
    return (
        np.asarray(states),
        np.array(actions),
        np.array(rewards, dtype=np.float32),
        np.array(dones, dtype=np.uint8),
        np.asarray(last_states),
    )


def calc_loss_dqn(batch, net, tgt_net, gamma, cuda=False, cuda_async=False):
    states, actions, rewards, dones, next_states = unpack_batch(batch)

    states_v = torch.tensor(states).float() / 256
    next_states_v = torch.tensor(next_states).float() / 256
    actions_v = torch.tensor(actions)
    rewards_v = torch.tensor(rewards)
    done_mask = torch.BoolTensor(dones)
    if cuda:
        states_v = states_v.cuda(non_blocking=cuda_async)
        next_states_v = next_states_v.cuda(non_blocking=cuda_async)
        actions_v = actions_v.cuda(non_blocking=cuda_async)
        rewards_v = rewards_v.cuda(non_blocking=cuda_async)
        done_mask = done_mask.cuda(non_blocking=cuda_async)

    state_action_values = net(states_v).gather(1, actions_v.unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        next_state_values = tgt_net(next_states_v).amax(1)
        next_state_values[done_mask] = 0.0

    expected_state_action_values = next_state_values * gamma + rewards_v
    return nn.MSELoss()(state_action_values, expected_state_action_values)


class RewardTracker:
    def __init__(self, writer, start_frame):
        self.writer = writer
        self.ts_frame = start_frame

    def __enter__(self):
        self.ts = time.time()
        self.total_rewards = []
        return self

    def __exit__(self, *args):
        self.writer.close()

    def reward(self, reward, frame, epsilon=None):
        self.total_rewards.append(reward)
        speed = (frame - self.ts_frame) / (time.time() - self.ts)
        self.ts_frame = frame
        self.ts = time.time()
        mean_reward = np.mean(self.total_rewards[-100:])
        epsilon_str = "" if epsilon is None else ", eps %.2f" % epsilon
        print(
            "%d: done %d games, mean reward %.3f, speed %.2f f/s%s"
            % (frame, len(self.total_rewards), mean_reward, speed, epsilon_str)
        )

        sys.stdout.flush()

        if epsilon is not None:
            self.writer.add_scalar("epsilon", epsilon, frame)
        self.writer.add_scalar("speed", speed, frame)
        self.writer.add_scalar("reward_100", mean_reward, frame)
        self.writer.add_scalar("reward", reward, frame)


class EpsilonTracker:
    def __init__(self, epsilon_greedy_selector, params):
        self.epsilon_greedy_selector = epsilon_greedy_selector
        self.epsilon_start = params["epsilon_start"]
        self.epsilon_final = params["epsilon_final"]
        self.epsilon_frames = params["epsilon_frames"]
        self.frame(0)

    def frame(self, frame):
        self.epsilon_greedy_selector.epsilon = max(
            self.epsilon_final, self.epsilon_start - frame / self.epsilon_frames
        )
