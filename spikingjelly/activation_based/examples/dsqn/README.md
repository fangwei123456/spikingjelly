
# Deep Reinforcement Learning with Spiking Q-learning (Based on PTAN)

## Dependencies

Install the reinforcement learning dependencies from the repository root.
If Box2D builds from source, first install a C++ compiler and run
`uv pip install "swig==4.*"`.

```shell
uv pip install -e ".[rl]"
cd spikingjelly/activation_based/examples/dsqn
```

ALE advances one frame per step. The DSQN wrapper repeats each action four
times. Use `--sticky_actions` to set the probability of repeating the previous
action to 0.25.

The example's environment returns four grayscale frames as a tuple so adjacent
replay entries can share frames. Use `np.asarray(obs)` to obtain the original
`(4, 84, 84)` array for a single observation.

## Training

```bash
python train.py --cuda --game breakout --T 8 --dec_type max-mem --seed 123
```

`--frame_num` counts training transitions, including those before a restart.
The script saves the checkpoint at that limit, even mid-episode. On resume,
it refills the replay buffer without counting those steps toward the limit.
