# Contributing

Thank you. Bantham is small on purpose, and so is this package: the bar for a
change is that it makes a forecast better, safer or easier to get, and that it
stays within the ONNX contract.

## Setting up

```sh
git clone https://github.com/digiLab-ai/bantham.git
cd bantham
make setup
make test
```

`make setup` refreshes the lock file, installs the package with the hub, pandas and
notebook extras and the dev and docs tools, and builds the commit hooks (ruff and a
few file checks). The hooks are built from PyPI even if your pip is pointed at a
private index; `make setup HOOKS_INDEX=<url>` uses another. `make docs` serves the
documentation site locally.

Poetry keeps the virtualenv in `.venv` inside the project (`poetry.toml`), which is
what the committed `.vscode/` settings point at, so VS Code is set up on open.

The tests build tiny ONNX graphs from `bantham.synthetic` that honour the
contract, so the whole path from history to forecast — including the rollout past
the native horizon, the events and the tilt — runs without any released weights.
If you change the notebook, re-execute it with `make notebook` so the committed
outputs match (ruff leaves the notebook's formatting alone).

## Conventions

- `ruff check` and `ruff format` are the style; both run in pre-commit and CI.
- Every public object carries a numpy-style docstring.
- Tests live in `tests/`, one file per module; a change to behaviour comes with a
  test that would have failed before it.
- The package depends on numpy and onnxruntime, and nothing else that is not
  optional. A new hard dependency needs a reason in the pull request.
- Python 3.11 is the floor, because that is where onnxruntime's wheels start.

## The contract

`docs/onnx-contract.md` is the interface between the released graph and every
client of it, this package included. A change to an input or output name, dtype
or shape is a major version and needs a matching change in the export; propose
it as an issue first.

## Reporting

Open an issue with the inputs that reproduce the problem (a small `.npz` of the
context and covariates is ideal), the call you made, the model you loaded and
the versions of `bantham`, `numpy` and `onnxruntime`.

## Licence

By contributing you agree that your contribution is licensed under the
Apache License 2.0, as the project is.
