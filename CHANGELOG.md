# Changelog

All notable changes to Bantham are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). A change to the ONNX contract's
input or output names, dtypes or shapes is a major version.

## [Unreleased]

### Added

- The inference-time package: `Forecaster`, the ONNX runtime wrapper, per-window
  scaling and tokenisation matching the model's training, hard constraints
  (bounds and rate limits), the maximum-entropy tilt, proper scores, a Hugging Face
  Hub loader and a CLI.
- The ONNX contract (`docs/onnx-contract.md`), the model card and the docs.

## [0.1.0] — to accompany the first weights

