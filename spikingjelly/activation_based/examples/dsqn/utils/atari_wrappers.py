from collections import deque
from typing import Any, SupportsFloat

import ale_py
import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces

gym.register_envs(ale_py)
cv2.ocl.setUseOpenCL(False)


class NoopResetEnv(gym.Wrapper):
    def __init__(self, env, noop_max=30):
        """Sample initial states by taking random number of no-ops on reset.
        No-op is assumed to be action 0.
        """
        gym.Wrapper.__init__(self, env)
        self.noop_max = noop_max
        assert env.unwrapped.get_action_meanings()[0] == "NOOP"

    def reset(self, **kwargs):
        """Do no-op action for a number of steps in [1, noop_max]."""
        obs, info = self.env.reset(**kwargs)
        noops = self.np_random.integers(1, self.noop_max + 1)
        for _ in range(noops):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info


class FireResetEnv(gym.Wrapper):
    def __init__(self, env):
        """Take action on reset for environments that are fixed until firing."""
        gym.Wrapper.__init__(self, env)
        assert env.unwrapped.get_action_meanings()[1] == "FIRE"
        assert len(env.unwrapped.get_action_meanings()) >= 3

    def reset(self, **kwargs):
        self.env.reset(**kwargs)
        for action in (1, 2):
            obs, _, terminated, truncated, info = self.env.step(action)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info


class EpisodicLifeEnv(gym.Wrapper):
    def __init__(self, env):
        """Make end-of-life == end-of-episode, but only reset on true game over.
        Done by DeepMind for the DQN and co. since it helps value estimation.
        """
        gym.Wrapper.__init__(self, env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = terminated or truncated
        # check current lives, make loss of life terminal,
        # then update lives to handle bonus lives
        lives = self.env.unwrapped.ale.lives()
        if lives < self.lives and lives > 0:
            # for Qbert sometimes we stay in lives == 0 condition for a few frames
            # so it's important to keep lives > 0, so that we only reset once
            # the environment advertises done.
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset only when lives are exhausted.
        This way all states are still reachable even though lives are episodic,
        and the learner need not know about any of this behind-the-scenes.
        """
        if self.was_real_done or kwargs.get("seed") is not None:
            obs, info = self.env.reset(**kwargs)
        else:
            # no-op step to advance from terminal/lost life state
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        self.lives = self.env.unwrapped.ale.lives()
        return obs, info


class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        """Return only every `skip`-th frame"""
        gym.Wrapper.__init__(self, env)
        self._skip = skip

    def step(self, action):
        """Repeat action, sum reward, and max over last observations."""
        total_reward = 0.0
        previous = None
        for i in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated or i == self._skip - 1:
                break
            previous = obs
        # A timeout can occur before all repeats, and its last frame is bootstrapped.
        if previous is not None:
            obs = np.maximum(previous, obs)
        return obs, total_reward, terminated, truncated, info


class ClipRewardEnv(gym.RewardWrapper):
    def reward(self, reward):
        return np.sign(reward)


class WarpFrame(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = spaces.Box(0, 255, (84, 84), dtype=np.uint8)

    def observation(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        # Keep the width-first orientation used by existing DSQN checkpoints.
        return cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA).T.copy()


class FrameStack(gym.Wrapper):
    def __init__(self, env: gym.Env, k: int) -> None:
        r"""
        **API Language** - :ref:`中文 <dsqn-FrameStack-init-cn>` | :ref:`English <dsqn-FrameStack-init-en>`

        ----

        .. _dsqn-FrameStack-init-cn:

        * **中文**

        观测空间为 ``gymnasium.spaces.Tuple``。每次观测按从旧到新的顺序返回最近 ``k`` 帧。
        DSQN 的每帧是形状为 ``(84, 84)`` 的 ``uint8`` 灰度数组，宽度在前。
        ``np.asarray(obs)`` 可将元组转换为形状为 ``(k, 84, 84)`` 的数组。

        :param env: 每次返回一帧的环境。
        :type env: gymnasium.Env
        :param k: 保留的帧数，须为正整数。DSQN 使用 4。
        :type k: int

        ----

        .. _dsqn-FrameStack-init-en:

        * **English**

        Each observation is a tuple of the last ``k`` frames, oldest first, with a
        matching ``gymnasium.spaces.Tuple`` space. Each DSQN frame is a width-first
        ``uint8`` grayscale array of shape ``(84, 84)``. Use ``np.asarray(obs)`` to
        obtain a ``(k, 84, 84)`` array.

        :param env: Environment that returns one frame per observation.
        :type env: gymnasium.Env
        :param k: Positive number of frames to retain. DSQN uses 4.
        :type k: int
        """
        super().__init__(env)
        self.frames = deque(maxlen=k)
        self.observation_space = spaces.Tuple((env.observation_space,) * k)

    def reset(self, **kwargs: Any) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
        r"""
        **API Language** - :ref:`中文 <dsqn-FrameStack-reset-cn>` | :ref:`English <dsqn-FrameStack-reset-en>`

        ----

        .. _dsqn-FrameStack-reset-cn:

        * **中文**

        重置环境，用首帧的 ``k`` 个引用替换上一回合的全部帧。

        :param kwargs: 传给底层环境 ``reset`` 的关键字参数，如 ``seed`` 和 ``options``。
        :type kwargs: Any
        :return: ``(obs, info)``，其中 ``obs`` 的各项指向同一数组，``info`` 来自底层环境。
        :rtype: tuple[tuple[numpy.ndarray, ...], dict[str, Any]]

        ----

        .. _dsqn-FrameStack-reset-en:

        * **English**

        Reset the environment and replace the entire history with ``k`` references
        to the first frame.

        :param kwargs: Keywords passed to the wrapped environment's ``reset``,
            such as ``seed`` and ``options``.
        :type kwargs: Any
        :return: ``(obs, info)`` with every entry of ``obs`` pointing to the same
            array and ``info`` from the wrapped environment.
        :rtype: tuple[tuple[numpy.ndarray, ...], dict[str, Any]]
        """
        frame, info = self.env.reset(**kwargs)
        self.frames.extend([frame] * self.frames.maxlen)
        return tuple(self.frames), info

    def step(
        self, action: int
    ) -> tuple[tuple[np.ndarray, ...], SupportsFloat, bool, bool, dict[str, Any]]:
        r"""
        **API Language** - :ref:`中文 <dsqn-FrameStack-step-cn>` | :ref:`English <dsqn-FrameStack-step-en>`

        ----

        .. _dsqn-FrameStack-step-cn:

        * **中文**

        丢弃最旧帧，追加新帧。新元组复用上一观测的后 ``k - 1`` 个帧引用。
        原地修改共享帧会影响其他回放样本。回合结束时返回包含最后一帧的元组，
        由调用方重置环境。

        :param action: 传给底层环境的离散动作。
        :type action: int
        :return: ``(obs, reward, terminated, truncated, info)``。仅将观测替换为帧元组。
        :rtype: tuple[tuple[numpy.ndarray, ...], SupportsFloat, bool, bool, dict[str, Any]]

        ----

        .. _dsqn-FrameStack-step-en:

        * **English**

        Drop the oldest frame and append the new one. The new tuple reuses the
        last ``k - 1`` frame references from the previous observation. In-place
        edits to shared frames affect other replay entries. The last observation
        includes the final frame. The caller resets the environment.

        :param action: Discrete action passed to the wrapped environment.
        :type action: int
        :return: ``(obs, reward, terminated, truncated, info)``. Only the observation
            is replaced with the frame tuple.
        :rtype: tuple[tuple[numpy.ndarray, ...], SupportsFloat, bool, bool, dict[str, Any]]
        """
        frame, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(frame)
        return tuple(self.frames), reward, terminated, truncated, info


def make_atari(env_id, repeat_action_probability):
    # MaxAndSkipEnv handles all four frames, including reward summation and pooling.
    env = gym.make(
        env_id, frameskip=1, repeat_action_probability=repeat_action_probability
    )
    env = NoopResetEnv(env, noop_max=30)
    env = MaxAndSkipEnv(env, skip=4)
    return env


def wrap_deepmind(env, training):
    if training:
        env = EpisodicLifeEnv(env)
    if "FIRE" in env.unwrapped.get_action_meanings():
        env = FireResetEnv(env)
    env = WarpFrame(env)
    if training:
        env = ClipRewardEnv(env)
    return FrameStack(env, 4)
