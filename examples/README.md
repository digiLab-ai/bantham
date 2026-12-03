# Examples

## `transformer_top_oil.ipynb` — start here

A power transformer's top-oil and hot-spot temperatures, forecast 12 hours ahead
from the load schedule and the ambient forecast, with the IEEE C57.91 thermal
model standing in for the asset. One notebook, top to bottom: the inputs built from
a DataFrame with `build_context`, the forecast with its sample paths, the physical
floor and rate limit, the risk questions asked as events on the paths (an hour over
the limit, two limits at once, time to threshold), the maximum-entropy tilt against
what the site's records say, and the scores against what happened.

It runs with no download. Unless it is given weights the notebook falls back to
the stand-in graph in `bantham.synthetic`, which has the real model's inputs and
outputs but forecasts like the baseline every engineer has — yesterday's shape
shifted to start from the last reading, with a spread that grows with lead time;
the text says where that shows. Set `WEIGHTS` in the first cell to a Hub repo id (`digiLab-ai/bantham-1.2M`)
or a local `.onnx` — or export `BANTHAM_WEIGHTS=/path/to/bantham-1.2M-guided.onnx`
before opening it — and nothing else changes.

## `quickstart.py`

The same pipeline from plain arrays, Timestral-style, in a short script — bounds,
events, a tilt and a rollout past the native horizon:
`python examples/quickstart.py --synthetic`.

## Opening the notebook in VS Code

The repo carries its workspace setup (`.vscode/`), and Poetry puts the virtualenv
inside the project (`poetry.toml`), so VS Code finds the interpreter and the
Jupyter kernel on its own.

```sh
git clone https://github.com/digiLab-ai/bantham.git
cd bantham
make setup
code .
```

`make setup` creates the virtualenv in `.venv` and installs the package with the
notebook's extras and the development tools. Then, in VS Code:

1. Accept the recommended extensions when prompted (Python, Jupyter, Ruff).
2. Open `examples/transformer_top_oil.ipynb`.
3. If the kernel picker asks, choose **`.venv`** (listed as *Python Environments*).
4. **Run All.**

The Testing sidebar runs `pytest`; the Run and Debug panel has configurations for
the quickstart; **Terminal → Run Task** has *Set up*, *Test*, *Lint* and *Run the
quickstart*. Ruff formats Python files on save (the notebook is left as it is).

Re-execute the notebook from the shell with `make notebook` — it keeps the outputs
in the file so GitHub renders the figures.
