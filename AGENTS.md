# Repository Guidelines

## Project Structure & Module Organization

RoboJuDo is a Python package for composable robot deployment modules. Core code lives in `robojudo/`: `controller/` handles input sources, `environment/` wraps simulation or robot runtimes, `policy/` contains learned policy adapters, `pipeline/` composes execution flow, and `config/` defines robot/task presets such as `robojudo/config/g1/g1_cfg.py`. Entry points are in `scripts/`. Tests are in `tests/`. Assets are in `assets/`; docs are in `docs/`; optional SDK/vendor code is under `packages/` and `third_party/`.

## Build, Test, and Development Commands

- `pip install torch --index-url https://download.pytorch.org/whl/cpu`: optional CPU Torch install for local development.
- `pip install -e .`: install RoboJuDo and runtime dependencies in editable mode.
- `pip install -e ".[dev]"`: install development tools, including Ruff and pre-commit.
- `python submodule_install.py`: install optional modules selected in `submodule_cfg.yaml`; pass a module name such as `unitree_cpp` to install only one.
- `python scripts/run_pipeline.py`: run the default G1 sim2sim pipeline.
- `python scripts/run_pipeline.py -c g1_beyondmimic`: run a named configuration.
- `python -m unittest discover tests`: run the current test suite.
- `pre-commit run --all-files`: run Ruff checks and formatting hooks.

## Coding Style & Naming Conventions

Use Python 3.11. Ruff is the formatter and linter; configuration is in `pyproject.toml` with a 120-character line length and Ruff-sorted imports. Prefer 4-space indentation, `snake_case` for functions, modules, and config names, and `PascalCase` for classes. New modules should follow the existing registry pattern.

## Testing Guidelines

Add focused tests under `tests/` using `test_*.py` filenames. The existing suite uses `unittest` and validates registry imports, so new modules should be importable without requiring robot hardware. For hardware-specific behavior, keep tests guarded or mock external SDKs and document any manual validation command.

## Commit & Pull Request Guidelines

Recent history favors short, direct commit subjects such as `tune_parkour` and occasional scoped messages like `docs: clarify protomotion docstring in g1_cfg`. Use concise imperative subjects and explain behavior or config changes in the body. Pull requests should describe the affected robot/config path, list tests or simulations run, link related issues, and include screenshots or logs for UI, visualization, or robot behavior changes.

## Safety & Configuration Tips

Treat real-robot configs as safety-critical. Verify emergency-stop behavior before running real hardware, and keep network/interface settings such as `net_if` out of unrelated commits. Do not commit generated caches, local logs, model checkpoints, or private robot/site configuration unless explicitly intended.
