# 🚀 Contributing to SpikingJelly

SpikingJelly is an open-source framework for spiking neural networks, and we welcome contributions from the community. This document outlines the recommended ways to contribute and the standards we expect contributors to follow.

## Ways to Contribute

You can contribute to SpikingJelly in several ways:

- [reporting bugs or requesting features](#reporting-issues)
- [submitting code changes or new features](#contributing-code)
- [improving or translating documentation and tutorials](#contributing-docs-and-tutorials)

Each contribution type is described in more detail below.

## Reporting Issues

If you encounter a bug or would like to request a new feature, please open an issue on GitHub.

Before creating a new issue:

1. Search the existing issues to **avoid duplicates**.
2. Ensure that the issue is **reproducible** with a supported version of SpikingJelly.

When creating an issue, please include:

- SpikingJelly version
- Python version
- Operating system
- Relevant error messages or logs
- Minimal code snippet to reproduce the issue (if applicable)

Please use appropriate labels (e.g., `bug`, `feature request`) to help maintainers categorize the issue.

## Contributing Code

### Overall Workflow

1. Fork the repository and clone it locally.
2. Create a new branch for your work: `git checkout -b <descriptive-branch-name>` .
3. Make your changes following the coding and style guidelines.
4. Add or update tests if your changes affect functionality.
5. Submit a Pull Request (PR) with a clear and concise description of the changes.

### Development Environment

We highly suggest contributors to use [uv](https://docs.astral.sh/uv/) for environment management.

1. [Install uv](https://docs.astral.sh/uv/getting-started/installation/) to your machine.
2. Deactivate other Python environments.
3. Create a new virtual environment at `.venv` inside the project directory: `uv venv --python 3.11`. `python>=3.11` is recommended.
4. Install PyTorch from wheels following the [official instructions](https://pytorch.org/get-started/previous-versions/). We suggest using [`uv pip install`](https://docs.astral.sh/uv/pip/packages/) instead of `pip install`.
5. Install SpikingJelly according to our `pyproject.toml`: `uv pip install --editable . --group dev` .

    - This will install SpikingJelly in **editable mode**, which means you can make changes to the code and they will be reflected in your environment immediately.
    - The root `ops/` directory is installed as `spikingjelly._ops`. Install this
      checkout in editable mode before running source scripts; `PYTHONPATH` alone
      does not install that mapping. Use an environment bound to this checkout
      when switching worktrees.
    - All dependencies will be installed automatically.
    - The argument `--group dev` installs all development and doc tools (e.g. sphinx).
    - To install optional dependencies, use the syntax `uv pip install --editable ".[triton]"`. See the `project.optional-dependencies` table in `pyproject.toml` for a list of optional dependencies.

6. Activate the virtual environment: `source .venv/bin/activate` .

The default editable install does not build the native CUDA extensions, even on
a machine with an NVIDIA GPU. Native CUDA layout tests skip cases whose extension
has not been built.

To develop native CUDA operators or run their tests, prepare CUDA-enabled Torch,
a matching CUDA Toolkit, and a C++ compiler. Then run
`SJ_BUILD_NATIVE_CUDA=1 uv pip install --no-build-isolation -e .` from this
checkout. Explicit builds fail if prerequisites are missing. Editable installs do
not recompile `.cu` or headers automatically; repeat this command after changing
them. User installation and post-build checks are in the
[installation guide](https://spikingjelly.readthedocs.io/zh_CN/latest/tutorials/en/install.html).

You may want to directly sync your virtual environment through `uv sync --extra ...` . However, we discourage this because it locks your PyTorch version.

### Coding Standards

New code should be readable, **well-documented**, and maintainable. Public APIs should include clear docstrings. Please follow the docstring style of other modules in SpikingJelly.

Use `nn.Module` for ordinary composition. `StepModule` and `MemoryModule` can
nest. The default `step_mode` setter changes only the current module.
To configure a network, call `functional.set_step_mode(net, mode)`. It sets
the current module's mode before visiting its children. Set
`set_step_mode_visits_children = False` on a container to skip its children,
for example when a recurrent container feeds them one step at a time.

Each concrete `MemoryModule` must implement explicit transitions for its
supported modes. Keep the flat state order fixed after construction. In a
composite, pass child states explicitly and return them in registration order.
Implement `single_step_forward` and `multi_step_forward` for the modes the
composite supports. Do not use `base.to_functional_forward`
inside a transition. It replays a network's ordinary forward, including hooks.
Test replay from the same state, continuation and gradients.

Before committing, run `uv format --preview-features format` and
`uvx ruff check .` at the project root.
When changing production diagnostics, also run
`uv run python tools/check_logging_policy.py`.

### Contribution Licensing

New contributions intentionally submitted for inclusion are provided under
Apache-2.0 unless a separate agreement applies. Contributors must have the
right to submit their work, identify third-party material, and preserve its
applicable license and attribution notices.

Contributors retain their copyright. These terms do not retroactively
relicense earlier contributions.

### Pull Request Guidelines

- Keep PRs focused on a single issue or feature.
- Avoid unrelated refactoring unless necessary.
- Clearly explain what was changed and why.
- Reference related issues when applicable.

All PRs will be reviewed by maintainers. Feedback and revision requests are a normal part of the review process.

## Contributing Docs and Tutorials

We welcome improvements to [documentation and tutorials](https://spikingjelly.readthedocs.io/), including:

- Fixing inaccuracies or typos
- Improving clarity or examples
- Translating documentation between English and Chinese

### Workflow

1. Fork the repository and clone it locally.
2. Create a new branch for your work: `git checkout -b <descriptive-branch-name>` .
3. Make your changes.

    - Docs contents are placed in the docstrings of the corresponding modules. Docs are organized according to `docs/source/APIs`.
    - Tutorials are located in `docs/source/tutorials`.
    - Assets (e.g., images) should be placed in `docs/source/_static`.
    - Make the style and structure of your changes consistent with the rest of the docs!

4. Submit a Pull Request (PR) with a clear and concise description of the changes.

### Build the Docs Locally

You may want to build the docs locally to preview your changes. Follow these steps:

1. Prepare a Python virtual environment (through conda, uv, etc.). From the repository root, install the dependencies listed in `docs/requirements.txt` (this also installs SpikingJelly itself in editable mode).
2. Go into the `docs` directory, and build the docs:

    ```bash
    cd docs
    make html
    ```

3. A new directory `docs/build` will then be available. Open `docs/build/html/index.html` in your browser to preview the docs.

For a PDF, run `make latexpdf` from `docs`. This also requires ImageMagick with
SVG support, Chinese fonts, and a TeX installation with XeLaTeX, `ctex`,
`latexmk`, and `xindy`.
