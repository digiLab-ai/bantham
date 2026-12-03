# Bantham and the Uncertainty Engine

This package is Bantham in the open: the released models, served from ONNX, each
with its pre-trained guide inside the graph, and the two inference-time steps that
need nothing but the forecast cloud — a hard projection and a maximum-entropy
tilt. It is complete for what it does, and it is what you should reach for first.

digiLab's **Uncertainty Engine** is where the same model does the rest of its
work. It is a library and a platform for probabilistic machine learning in
safety- and mission-critical engineering, and Bantham is one of its models.

## What the Engine adds

**Guides for your asset and your goal.** The guide in the open graphs is
pre-trained for forecast accuracy and applies to any series. In the Engine a guide
is fitted to an asset's own past windows, which needs forecasts only and no
gradients through the model, or trained towards a goal: the cost of a missed alarm,
the reliability of one event probability.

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

**Everything around the forecast.** Surrogates, Bayesian optimisation, sensitivity
analysis, experimental design and the workflow tooling that puts them in front of
engineers rather than data scientists.

## When to move

| When you need to | The Uncertainty Engine adds |
|---|---|
| Steer the forecast for one asset or one decision | a guide fitted to the asset's own history, or trained towards a goal |
| Reshape the predictive under a soft envelope or a problem-specific guide | guided inference-time reasoning inside the sampler, beyond projecting and reweighting |
| Forecast a whole fleet continuously | managed deployment, scheduling, monitoring and alerting on events |
| Trust it in a safety case | calibration reports, drift detection, validation evidence and an audit trail |
| Fit it to your plant | per-asset fine-tuning, with your data kept in your environment |

Code written against the open package carries over: the same `Forecaster` calls,
the same events, the same constraints.

If a Bantham forecast is going in front of a decision that matters — a maintenance
call, a dispatch, a safety case — talk to us. The open package gets you a
calibrated, admissible forecast today; the Engine is how that forecast earns the
right to be trusted.

[digilab.ai](https://digilab.ai)
