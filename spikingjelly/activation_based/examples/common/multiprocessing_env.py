# This code is from openai baseline
# https://github.com/openai/baselines/tree/master/baselines/common/vec_env

from copy import deepcopy
from multiprocessing import Pipe, Process
from typing import Iterable, Optional

import numpy as np
import torch

from spikingjelly.activation_based import functional


def worker(remote, parent_remote, env_fn_wrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, reward, terminated, truncated, info = env.step(data)
            done = terminated or truncated
            if done:
                info = {
                    **info,
                    "terminal_observation": deepcopy(ob),
                    "TimeLimit.truncated": truncated and not terminated,
                }
                ob, _ = env.reset()
            remote.send((ob, reward, done, info))
        elif cmd == "reset":
            ob, _ = env.reset(seed=data)
            remote.send(ob)
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.action_space))
        else:
            raise NotImplementedError


class VecEnv(object):
    """
    An abstract asynchronous, vectorized environment.
    """

    def __init__(self, num_envs, observation_space, action_space):
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.action_space = action_space

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        r"""
        **API Language** - :ref:`中文 <vec-env-reset-cn>` | :ref:`English <vec-env-reset-en>`

        ----

        .. _vec-env-reset-cn:

        * **中文**

        重置所有环境。请先等待未完成的环境步进结束。

        :param seed: 非负整数，环境 ``i`` 使用 ``seed + i``。默认 ``None`` 不重新播种。
        :type seed: Optional[int]
        :return: 沿首维堆叠的初始观测，每个环境一项。
        :rtype: numpy.ndarray

        ----

        .. _vec-env-reset-en:

        * **English**

        Reset all environments after any pending step has finished.

        :param seed: Nonnegative integer. Environment ``i`` uses ``seed + i``.
            The default ``None`` does not reseed the environments.
        :type seed: Optional[int]
        :return: Initial observations stacked along the first axis, one per environment.
        :rtype: numpy.ndarray
        """

    def step_async(self, actions: Iterable) -> None:
        r"""
        **API Language** - :ref:`中文 <vec-env-step-async-cn>` | :ref:`English <vec-env-step-async-en>`

        ----

        .. _vec-env-step-async-cn:

        * **中文**

        启动所有环境的一步交互。再次调用前，请用 ``step_wait()`` 取回结果。

        :param actions: 按环境顺序排列的动作，每个环境一个。
        :type actions: Iterable
        :raises ValueError: 动作数量与环境数不符，此时不会发送任何动作。

        ----

        .. _vec-env-step-async-en:

        * **English**

        Start one step in each environment. Call ``step_wait()`` to collect
        the results before starting another step.

        :param actions: One action per environment, in environment order.
        :type actions: Iterable
        :raises ValueError: If the action count differs from the environment
            count. No actions are sent in this case.
        """

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
        r"""
        **API Language** - :ref:`中文 <vec-env-step-wait-cn>` | :ref:`English <vec-env-step-wait-en>`

        ----

        .. _vec-env-step-wait-cn:

        * **中文**

        等待 ``step_async()`` 完成。环境终止或截断时自动重置，返回新回合的初始观测。
        此时 ``info["terminal_observation"]`` 保存重置前的观测，
        ``info["TimeLimit.truncated"]`` 仅在截断且未终止时为真。

        :return: 按环境顺序排列的观测、奖励、回合结束标志和信息字典。
        :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, tuple]

        ----

        .. _vec-env-step-wait-en:

        * **English**

        Wait for ``step_async()``. Terminated or truncated environments reset
        automatically and return the next episode's initial observation.
        Their ``info["terminal_observation"]`` holds the observation before reset.
        ``info["TimeLimit.truncated"]`` is true only for truncation without termination.

        :return: Observations, rewards, episode-end flags and info dictionaries
            in environment order.
        :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, tuple]
        """

    def close(self):
        """
        Clean up the environments' resources.
        """

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()


class CloudpickleWrapper(object):
    """
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


class SubprocVecEnv(VecEnv):
    def __init__(self, env_fns, spaces=None):
        """
        env_fns: factories for Gymnasium environments to run in subprocesses
        """
        self.waiting = False
        self.closed = False
        self.nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*(Pipe() for _ in range(self.nenvs)))
        self.ps = [
            Process(
                target=worker,
                args=(work_remote, remote, CloudpickleWrapper(env_fn)),
                daemon=True,
            )
            for work_remote, remote, env_fn in zip(
                self.work_remotes, self.remotes, env_fns
            )
        ]
        for p in self.ps:
            p.start()
        for remote in self.work_remotes:
            remote.close()

        self.remotes[0].send(("get_spaces", None))
        observation_space, action_space = self.remotes[0].recv()
        super().__init__(self.nenvs, observation_space, action_space)

    def step_async(self, actions: Iterable) -> None:
        # Validate the whole batch before any worker advances.
        pairs = list(zip(self.remotes, actions, strict=True))
        for remote, action in pairs:
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, rews, dones, infos = zip(*results)
        return np.stack(obs), np.asarray(rews), np.asarray(dones), infos

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        for i, remote in enumerate(self.remotes):
            remote.send(("reset", None if seed is None else seed + i))
        return np.stack([remote.recv() for remote in self.remotes])

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True

    def __len__(self):
        return self.num_envs


@torch.no_grad()
def _step_actor_critic(envs, actions, model, device, gamma):
    next_state, reward, done, infos = envs.step(actions)
    rewards = torch.as_tensor(reward, dtype=torch.float32, device=device).unsqueeze(1)
    # The mask ends the return recursion, so include the timeout value in the reward.
    timeouts = [i for i, info in enumerate(infos) if info.get("TimeLimit.truncated")]
    if timeouts:
        final_obs = np.stack([infos[i]["terminal_observation"] for i in timeouts])
        _, values = model(
            torch.as_tensor(final_obs, dtype=torch.float32, device=device)
        )
        functional.reset_net(model)
        rewards[timeouts] += gamma * values
    masks = torch.as_tensor(~done, dtype=torch.float32, device=device).unsqueeze(1)
    return next_state, rewards, masks
