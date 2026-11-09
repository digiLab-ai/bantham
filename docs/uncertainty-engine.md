# Bantham and the Uncertainty Engine

This package is Bantham in the open: the released model, served from ONNX, with
the two inference-time steps that need nothing but the forecast cloud — a hard
projection and a maximum-entropy tilt. It is complete for what it does, and it
is what you should reach for first.

digiLab's **Uncertainty Engine** is where the same model does the rest of its
work. It is a library and a platform for probabilistic machine learning in
safety- and mission-critical engineering, and Bantham is one of its models.

## What the Engine adds

**Guided inference-time reasoning.** Bantham's path lane is a recursion, and a
recursion can be steered. In the Engine, constraints and problem-specific guides
become *potentials* that weight and resample the model's particles as it reasons
— the method of our NeurIPS paper, [Boosting Inference with Guided Reasoning](https://arxiv.org/abs/2605.25230).
The same small model then gives a different predictive for a tail-risk question,
a soft-envelope question and a plain-fit question, without retraining. The
projection and tilt in this package are the two members of that family that can
be applied after the fact; the rest need to run inside the sampler.

**Per-asset adaptation.** Fine-tuning and calibration on an asset's own history,
with the held-out checks that say whether it helped.

**Assurance.** Drift detection, coverage monitoring, and the audit trail that
lets a forecast stand behind a decision in a regulated setting.

**The larger models.** Bantham comes in sizes; the open release is the smallest.

**Everything around the forecast.** Surrogates, Bayesian optimisation, sensitivity
analysis, experimental design and the workflow tooling that puts them in front of
engineers rather than data scientists.

## When to move

If a Bantham forecast is going in front of a decision that matters — a maintenance
call, a dispatch, a safety case — talk to us. The open package gets you a
calibrated, admissible forecast today; the Engine is how that forecast earns the
right to be trusted.

[digilab.ai](https://digilab.ai)
