# Contributing to LocSSL

Thanks for your interest in LocSSL. Contributions, bug reports, and
re-implementation feedback are all welcome.

## Reporting issues

When opening an issue, please include:

- the operating system, GPU model, CUDA version and PyTorch version,
- the exact command(s) you ran (preferably copy-pasted from the docs),
- the full stack trace or unexpected output,
- the dataset and config in use.

## Development setup

```bash
git clone https://github.com/auXiao2022/LocSSL.git
cd LocSSL
conda env create -f environment.yml
conda activate locssl
pip install -e ".[dev]"
pre-commit install || true  # optional
```

## Coding conventions

- **Formatter**: `black` with `line-length = 100`.
- **Linter**: `ruff` (configured in `pyproject.toml`).
- **Type hints**: encouraged on all public functions.
- **Docstrings**: Google or NumPy style. Public losses and modules should
  reference the corresponding equation number(s) in the manuscript.
- **Tests**: every new module must come with at least one unit test in
  `tests/`. Run them with `pytest -q`.

## Pull requests

1. Fork the repository and create a topic branch from `main`.
2. Run `ruff check .`, `black --check .`, and `pytest -q` locally.
3. Open a PR with a clear description of *what* changed and *why*. If the
   change touches an equation in the manuscript, link the equation number
   and update `docs/ALGORITHM.md` accordingly.

## Reproducibility contributions

If you reproduce the manuscript on a different GPU / OS / driver, please
open an issue or PR adding your numbers (and the exact commit hash) to
`docs/REPRODUCE.md` so that future readers can compare across hardware.
