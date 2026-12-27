import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

from spikingjelly.activation_based import functional, layer, neuron
from spikingjelly.activation_based.examples.common.multiprocessing_env import (
    SubprocVecEnv,
    _step_actor_critic,
)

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

    # Neural Network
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

    class ActorCritic(nn.Module):
        def __init__(self, num_inputs, num_outputs, hidden_size, T=16, std=0.0):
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

            self.log_std = nn.Parameter(torch.ones(1, num_outputs) * std)

            self.T = T

        def forward(self, x):
            for t in range(self.T):
                self.critic(x)
                self.actor(x)
            value = self.critic[-1].v
            mu = self.actor[-1].v
            std = self.log_std.exp().expand_as(mu)
            dist = Normal(mu, std)
            return dist, value

    @torch.no_grad()
    def test_env():
        state, _ = env.reset(seed=seed if step_idx == test_interval else None)
        total_reward = 0
        while True:
            state = torch.FloatTensor(state).unsqueeze(0).to(device)
            dist, _ = model(state)
            functional.reset_net(model)
            state, reward, terminated, truncated, _ = env.step(
                torch.max(dist.sample(), 1)[1].cpu().numpy()[0]
            )
            total_reward += reward
            if terminated or truncated:
                return total_reward

    # GAE
    def compute_gae(next_value, rewards, masks, values, gamma, tau=0.95):
        values = values + [next_value]
        gae = 0
        returns = []
        for step in reversed(range(len(rewards))):
            delta = (
                rewards[step] + gamma * values[step + 1] * masks[step] - values[step]
            )
            gae = delta + gamma * tau * masks[step] * gae
            returns.insert(0, gae + values[step])
        return returns

    # Proximal Policy Optimization Algorithm
    # Arxiv: "https://arxiv.org/abs/1707.06347"
    def ppo_iter(mini_batch_size, states, actions, log_probs, returns, advantage):
        batch_size = states.size(0)
        ids = np.random.permutation(batch_size)
        ids = np.split(
            ids[: batch_size // mini_batch_size * mini_batch_size],
            batch_size // mini_batch_size,
        )
        for i in range(len(ids)):
            yield (
                states[ids[i], :],
                actions[ids[i], :],
                log_probs[ids[i], :],
                returns[ids[i], :],
                advantage[ids[i], :],
            )

    def ppo_update(
        ppo_epochs,
        mini_batch_size,
        states,
        actions,
        log_probs,
        returns,
        advantages,
        clip_param=0.2,
    ):
        for _ in range(ppo_epochs):
            for state, action, old_log_probs, return_, advantage in ppo_iter(
                mini_batch_size, states, actions, log_probs, returns, advantages
            ):
                dist, value = model(state)
                functional.reset_net(model)
                entropy = dist.entropy().mean()
                new_log_probs = dist.log_prob(action)

                ratio = (new_log_probs - old_log_probs).exp()
                surr1 = ratio * advantage
                surr2 = (
                    torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * advantage
                )

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = (return_ - value).pow(2).mean()

                loss = 0.5 * critic_loss + actor_loss - 0.001 * entropy

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

    num_inputs = envs.observation_space.shape[0]
    num_outputs = env.action_space.n

    print("State Num: %d, Action Num: %d" % (num_inputs, num_outputs))

    # Hyper params:
    gamma = 0.99
    test_interval = 100
    hidden_size = 32
    lr = 1e-3
    num_steps = 128
    mini_batch_size = 256
    ppo_epochs = 30

    T = 16

    model = ActorCritic(num_inputs, num_outputs, hidden_size, T).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    max_steps = 10000
    step_idx = 0

    state = envs.reset(seed=seed)

    writer = SummaryWriter(log_dir="./log")

    while step_idx < max_steps:
        log_probs = []
        values = []
        states = []
        actions = []
        rewards = []
        masks = []
        entropy = 0

        for _ in range(num_steps):
            state = torch.FloatTensor(state).to(device)
            dist, value = model(state)
            functional.reset_net(model)

            action = dist.sample()
            next_state, reward, mask = _step_actor_critic(
                envs, action.argmax(1).cpu().numpy(), model, device, gamma
            )

            log_prob = dist.log_prob(action)
            entropy += dist.entropy().mean()

            log_probs.append(log_prob)
            values.append(value)
            rewards.append(reward)
            masks.append(mask)

            states.append(state)
            actions.append(action)

            state = next_state
            step_idx += 1

            if step_idx % test_interval == 0:
                test_reward = test_env()
                print("Step: %d, Reward: %.2f" % (step_idx, test_reward))
                writer.add_scalar(
                    "Spiking-PPO-" + env_name + "/Reward", test_reward, step_idx
                )

        next_state = torch.FloatTensor(next_state).to(device)
        _, next_value = model(next_state)
        functional.reset_net(model)
        returns = compute_gae(next_value, rewards, masks, values, gamma)

        returns = torch.cat(returns).detach()
        log_probs = torch.cat(log_probs).detach()
        values = torch.cat(values).detach()
        states = torch.cat(states)
        actions = torch.cat(actions)
        advantage = returns - values

        ppo_update(
            ppo_epochs, mini_batch_size, states, actions, log_probs, returns, advantage
        )

    print("----------------------------")
    print("Complete")

    envs.close()
    env.close()
    writer.close()
