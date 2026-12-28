import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from spikingjelly.activation_based import functional, layer, neuron
from spikingjelly.activation_based.examples.common.multiprocessing_env import (
    SubprocVecEnv,
    _step_actor_critic,
)


class NonSpikingLIFNode(neuron.SimpleLIFNode):
    def single_step_forward(self, x: torch.Tensor):
        self.neuronal_charge(x)
        return self.v

    def single_step_functional_forward(
        self,
        inputs: tuple[torch.Tensor, ...],
        states: tuple[object, ...],
        **kwargs: object,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[object, ...]]:
        (v,) = states
        v = self._charge(inputs[0], v)
        return (v,), (v,)


# Neural Network
class ActorCritic(nn.Module):
    def __init__(self, num_inputs, num_outputs, hidden_size, T=16):
        super(ActorCritic, self).__init__()

        self.critic = nn.Sequential(
            layer.Linear(num_inputs, hidden_size),
            neuron.IFNode(),
            layer.Linear(hidden_size, 1),
            NonSpikingLIFNode(tau=2.0, decay_input=True),
        )

        self.actor = nn.Sequential(
            layer.Linear(num_inputs, hidden_size),
            neuron.IFNode(),
            layer.Linear(hidden_size, num_outputs),
            NonSpikingLIFNode(tau=2.0, decay_input=True),
        )

        self.T = T

    def forward(self, x):
        for t in range(self.T):
            self.critic(x)
            self.actor(x)
        value = self.critic[-1].v
        probs = F.softmax(self.actor[-1].v, dim=1)
        dist = Categorical(probs)

        return dist, value


if __name__ == "__main__":
    import gymnasium as gym

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

    # Keep the 200-step horizon of CartPole-v0.
    num_envs = 4
    env_name = "CartPole-v1"

    def make_env():
        return gym.make(env_name, max_episode_steps=200)

    envs = SubprocVecEnv([make_env] * num_envs)
    env = make_env()

    @torch.no_grad()
    def test_env():
        state, _ = env.reset(seed=seed if step_idx == test_interval else None)
        total_reward = 0
        while True:
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            dist, _ = model(state)
            functional.reset_net(model)
            state, reward, terminated, truncated, _ = env.step(
                dist.sample().cpu().numpy()[0]
            )
            total_reward += reward
            if terminated or truncated:
                return total_reward

    # A2C: Synchronous Advantage Actor Critic
    def compute_returns(next_value, rewards, masks, gamma):
        R = next_value
        returns = []
        for step in reversed(range(len(rewards))):
            R = rewards[step] + gamma * R * masks[step]
            returns.insert(0, R)
        return returns

    num_inputs = envs.observation_space.shape[0]
    num_outputs = envs.action_space.n

    print("State Num: %d, Action Num: %d" % (num_inputs, num_outputs))

    # Hyper params:
    gamma = 0.99
    test_interval = 1000
    hidden_size = 256
    lr = 3e-4
    num_steps = 5
    T = 16

    model = ActorCritic(num_inputs, num_outputs, hidden_size, T).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    max_steps = 100000
    step_idx = 0

    state = envs.reset(seed=seed)

    writer = SummaryWriter(log_dir="./log")

    while step_idx < max_steps:
        log_probs = []
        values = []
        rewards = []
        masks = []
        entropy = 0

        for _ in range(num_steps):
            state = torch.FloatTensor(state).to(device)
            dist, value = model(state)
            functional.reset_net(model)

            action = dist.sample()
            next_state, reward, mask = _step_actor_critic(
                envs, action.cpu().numpy(), model, device, gamma
            )

            log_prob = dist.log_prob(action)
            entropy += dist.entropy().mean()

            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)
            masks.append(mask)

            state = next_state
            step_idx += 1

            if step_idx % test_interval == 0:
                test_reward = test_env()
                print("Step: %d, Reward: %.2f" % (step_idx, test_reward))
                writer.add_scalar(
                    "Spiking-A2C-multi_env-" + env_name + "/Reward",
                    test_reward,
                    step_idx,
                )

        next_state = torch.FloatTensor(next_state).to(device)
        _, next_value = model(next_state)
        functional.reset_net(model)
        returns = compute_returns(next_value, rewards, masks, gamma)

        log_probs = torch.cat(log_probs).unsqueeze(1)
        returns = torch.cat(returns).detach()
        values = torch.cat(values)

        advantage = returns - values

        actor_loss = -(log_probs * advantage.detach()).mean()
        critic_loss = advantage.pow(2).mean()

        loss = actor_loss + 0.5 * critic_loss - 0.001 * entropy

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print("----------------------------")
    print("Complete")

    envs.close()
    env.close()
    writer.close()
