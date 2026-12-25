
# Fully Spiking Actor Network With Intralayer Connections for Reinforcement Learning

## Dependencies

Install the reinforcement learning dependencies from the repository root.
If Box2D builds from source, first install a C++ compiler and run
`uv pip install "swig==4.*"`.

```shell
uv pip install -e ".[rl]"
cd spikingjelly/activation_based/examples/ilc_san
```

Training requires CUDA. Evaluation uses CUDA when available and otherwise
runs on CPU. Use the same Gymnasium environment ID for both. The default
is now `HalfCheetah-v5`. Older MuJoCo environments can
differ in observations, dynamics and rewards. Use the original environment
to reproduce earlier experiments.

## Training

```shell
python hybrid_td3_cuda_norm.py --env HalfCheetah-v5 --num_model 10 --epochs 100
```

## Inference

Use the same encoder, decoder, `--root_dir` and `--start_model_idx` settings as
in training. The best checkpoint is selected from every fifth epoch and the
final epoch, including runs shorter than five epochs.

Each `_best.pt` or `_last.pt` file contains the actor's `state_dict` and the
observation `mean` and `var` tensors. The evaluator also reads older weight files
with their matching `_mean_var.p` files.

```shell
python test_hybrid_td3_cpu.py --env HalfCheetah-v5 --num_model 10
```
