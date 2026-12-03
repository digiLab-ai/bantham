# Hub layout

The released models live on the Hugging Face Hub under the `digiLab-ai`
organisation, one repo per member of the set. This folder holds what goes into
each repo beside the graphs: its model card.

| Hub repo | Model card | Graphs |
|---|---|---|
| `digiLab-ai/bantham-1.2M` | [`bantham-1.2M/README.md`](bantham-1.2M/README.md) | `bantham-1.2M-guided.onnx`, `bantham-1.2M.onnx` |
| `digiLab-ai/bantham-4.7M` | [`bantham-4.7M/README.md`](bantham-4.7M/README.md) | `bantham-4.7M-guided.onnx`, `bantham-4.7M.onnx` |

## What a repo holds

```
digiLab-ai/bantham-1.2M
├── README.md                          the model card
├── bantham-1.2M-guided.onnx           the model with its pre-trained guide inside; loaded by default
├── bantham-1.2M-guided.config.json    that graph's spec as JSON
├── bantham-1.2M.onnx                  the backbone alone; also rolls a guided forecast out past 64 steps
├── bantham-1.2M.config.json
├── LICENSE                            Apache-2.0
└── NOTICE
```

The names are a convention the package relies on (`bantham.hub`):

- `from_pretrained("digiLab-ai/<name>")` fetches `<name>-guided.onnx`, and with it
  `<name>.onnx`, because a guided forecast longer than 64 steps continues with the
  backbone. `guided=False` fetches `<name>.onnx` alone.
- A repo with no guided graph resolves to its backbone, so a future member can ship
  without a guide.
- The same four files in a local folder load the same way:
  `from_pretrained("/path/to/bantham-1.2M")`. Keep one member per folder.

The weights are not kept in this Git repository (`*.onnx` is ignored).

## Checksums of the v0 graphs

SHA-256, as exported on 2 December 2026:

```
8b669bab1ae19ddd7bb445a3d2cbf9166c04102d30b2dc611fcd5d2a66b5096f  bantham-1.2M-guided.onnx
08e6ec05e9330d9ebf6d3b12dd6cd63bf6f27b657236ac75792a01f962fcbb25  bantham-1.2M.onnx
39eb50cbdf37e5703237d2d1ff47814438d7747cee3e63f6a724d3fd4fd05c50  bantham-4.7M-guided.onnx
4a98a36cd11b6c1cf49fe70f0bf306b6b36243b2d72f5c8f87e583bcb73f560a  bantham-4.7M.onnx
```

## Before publishing a graph

Every graph that goes to the Hub passes the release gate, loaded the way a user
loads it:

```sh
python benchmarks/release_check.py /path/to/bantham-1.2M-guided.onnx
python benchmarks/release_check.py /path/to/bantham-1.2M.onnx
```

## Publishing

With the four files of a member and its card in one folder (the card as
`README.md`, plus `LICENSE` and `NOTICE` from the root of this repository):

```sh
huggingface-cli upload digiLab-ai/bantham-1.2M /path/to/bantham-1.2M . --repo-type model
huggingface-cli upload digiLab-ai/bantham-4.7M /path/to/bantham-4.7M . --repo-type model
```

Tag the Hub commit with the release (`v0`) so that `revision="v0"` pins it.
