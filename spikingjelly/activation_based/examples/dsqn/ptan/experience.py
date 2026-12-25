from collections import deque, namedtuple

import gymnasium as gym
import numpy as np

from .agent import BaseAgent

# one single experience step
Experience = namedtuple(
    "Experience", ["state", "action", "reward", "done", "last_state"]
)


class ExperienceSource:
    """
    Simple n-step experience source using single or multiple environments

    Every experience contains n list of Experience entries
    """

    def __init__(
        self, env, agent, steps_count=2, steps_delta=1, vectorized=False, seed=None
    ):
        """
        Create simple experience source
        :param env: environment or list of environments to be used
        :param agent: callable to convert batch of states into actions to take
        :param steps_count: count of steps to track for every experience chain
        :param steps_delta: how many steps to do between experience items
        :param vectorized: use Gymnasium vector environments with next-step autoreset
        :param seed: seed for the first reset of each environment
        """
        assert isinstance(env, (gym.Env, gym.vector.VectorEnv, list, tuple))
        assert isinstance(agent, BaseAgent)
        assert isinstance(steps_count, int)
        assert steps_count >= 1
        assert isinstance(vectorized, bool)
        if isinstance(env, (list, tuple)):
            self.pool = env
        else:
            self.pool = [env]
        self.agent = agent
        self.steps_count = steps_count
        self.steps_delta = steps_delta
        self.total_rewards = []
        self.total_steps = []
        self.vectorized = vectorized
        self.seed = seed

    def __iter__(self):
        states, agent_states, histories, cur_rewards, cur_steps = [], [], [], [], []
        env_lens = []
        for env in self.pool:
            obs, _ = env.reset(
                seed=None if self.seed is None else self.seed + len(states)
            )
            if self.vectorized:
                if env.metadata["autoreset_mode"] != gym.vector.AutoresetMode.NEXT_STEP:
                    raise ValueError("ExperienceSource requires next-step autoreset")
                obs_len = len(obs)
                states.extend(obs)
            else:
                obs_len = 1
                states.append(obs)
            env_lens.append(obs_len)

            for _ in range(obs_len):
                histories.append(deque(maxlen=self.steps_count))
                cur_rewards.append(0.0)
                cur_steps.append(0)
                agent_states.append(self.agent.initial_state())

        iter_idx = 0
        while True:
            actions = [None] * len(states)
            states_input = []
            states_indices = []

            for idx, state in enumerate(states):
                if state is None:
                    # Gymnasium ignores the action on the reset step.
                    actions[idx] = self.pool[0].single_action_space.sample()
                else:
                    states_input.append(state)
                    states_indices.append(idx)

            if states_input:
                states_actions, new_agent_states = self.agent(
                    states_input, [agent_states[i] for i in states_indices]
                )
                for idx, action in enumerate(states_actions):
                    g_idx = states_indices[idx]
                    actions[g_idx] = action
                    agent_states[g_idx] = new_agent_states[idx]

            global_ofs = 0
            for env, env_len in zip(self.pool, env_lens):
                action_n = actions[global_ofs : global_ofs + env_len]
                if self.vectorized:
                    obs, rewards, terminations, truncations, _ = env.step(action_n)
                    transitions = zip(obs, rewards, terminations, truncations)
                else:
                    transitions = [env.step(action_n[0])[:4]]

                for ofs, (next_state, r, terminated, truncated) in enumerate(
                    transitions
                ):
                    is_done = terminated or truncated
                    idx = global_ofs + ofs
                    state = states[idx]
                    states[idx] = next_state
                    if state is None:
                        continue
                    history = histories[idx]

                    cur_rewards[idx] += r
                    cur_steps[idx] += 1
                    if is_done:
                        self.total_rewards.append(cur_rewards[idx])
                        self.total_steps.append(cur_steps[idx])
                        cur_rewards[idx] = 0.0
                        cur_steps[idx] = 0

                    history.append(
                        Experience(
                            state=state,
                            action=action_n[ofs],
                            reward=r,
                            done=is_done,
                            last_state=None if terminated else next_state,
                        )
                    )

                    if (
                        len(history) == self.steps_count
                        and iter_idx % self.steps_delta == 0
                    ):
                        yield tuple(history)

                    if is_done:
                        # in case of very short episode (shorter than our steps count), send gathered history
                        if 0 < len(history) < self.steps_count:
                            yield tuple(history)

                        # generate tail of history
                        while len(history) > 1:
                            history.popleft()
                            yield tuple(history)
                        # vectorized envs are reset automatically
                        states[idx] = env.reset()[0] if not self.vectorized else None
                        agent_states[idx] = self.agent.initial_state()
                        history.clear()

                global_ofs += env_len
            iter_idx += 1

    def pop_total_rewards(self):
        r = self.total_rewards
        if r:
            self.total_rewards = []
            self.total_steps = []
        return r

    def pop_rewards_steps(self):
        res = list(zip(self.total_rewards, self.total_steps))
        if res:
            self.total_rewards, self.total_steps = [], []
        return res


ExperienceFirstLast = namedtuple(
    "ExperienceFirstLast", ("state", "action", "reward", "last_state")
)


class ExperienceSourceFirstLast(ExperienceSource):
    def __init__(
        self,
        env,
        agent,
        gamma,
        steps_count=1,
        steps_delta=1,
        vectorized=False,
        seed=None,
    ):
        """
        This is a wrapper around ExperienceSource to prevent storing full trajectory in replay buffer when we need
        only first and last states. For every trajectory piece it calculates discounted reward and emits only first
        and last states and action taken in the first state.

        Only a true termination removes the bootstrap state.
        """
        assert isinstance(gamma, float)
        super(ExperienceSourceFirstLast, self).__init__(
            env, agent, steps_count, steps_delta, vectorized=vectorized, seed=seed
        )
        self.gamma = gamma

    def __iter__(self):
        for exp in super(ExperienceSourceFirstLast, self).__iter__():
            total_reward = 0.0

            for e in reversed(exp):
                total_reward *= self.gamma
                total_reward += e.reward

            yield ExperienceFirstLast(
                state=exp[0].state,
                action=exp[0].action,
                reward=total_reward,
                last_state=exp[-1].last_state,
            )


class ExperienceReplayBuffer:
    def __init__(self, experience_source, buffer_size):
        assert isinstance(experience_source, (ExperienceSource, type(None)))
        assert isinstance(buffer_size, int)
        self.experience_source_iter = (
            None if experience_source is None else iter(experience_source)
        )
        self.buffer = []
        self.capacity = buffer_size
        self.pos = 0

    def __len__(self):
        return len(self.buffer)

    def __iter__(self):
        return iter(self.buffer)

    def sample(self, batch_size):
        """
        Get one random batch from experience replay
        :param batch_size:
        :return:
        """
        if len(self.buffer) <= batch_size:
            return self.buffer
        # Warning: replace=False makes random.choice O(n)
        keys = np.random.choice(len(self.buffer), batch_size, replace=True)
        return [self.buffer[key] for key in keys]

    def _add(self, sample):
        if len(self.buffer) < self.capacity:
            self.buffer.append(sample)
        else:
            self.buffer[self.pos] = sample
        self.pos = (self.pos + 1) % self.capacity

    def populate(self, samples):
        """
        Populates samples into the buffer
        :param samples: how many samples to populate
        """
        for _ in range(samples):
            entry = next(self.experience_source_iter)
            self._add(entry)
