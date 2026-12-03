---
title: Bantham
hide:
  - navigation
  - toc
---

<div class="bn-home" markdown>

<section class="bn-hero" markdown>

<p class="bn-chip"><span>+</span>Bantham · v0 · Apache-2.0</p>

<h1>Small probabilistic forecasters<br> for engineering time series.</h1>

<p class="bn-lead">Bantham reads a window of sensor history and the inputs you have planned, and returns joint sample paths that respect physical limits. The probability of an event, and when it is likely, is read straight from the forecast.</p>

<div class="bn-actions" markdown>
[Get started](quickstart.md){ .md-button .md-button--primary }
[The models](models.md){ .md-button .bn-dark }
[GitHub](https://github.com/digiLab-ai/bantham){ .md-button .bn-out }
</div>

<div class="bn-install"><span>$</span><code>pip install "bantham[hub]"</code></div>

<div class="bn-stage">
--8<-- "overrides/home/turbofan-question.html"
</div>

</section>

<div class="bn-stats">
  <div><b>1.2M · 4.7M</b><span class="bn-label">Parameters</span><p>Two members, in ONNX graphs of 6.5 and 20 MB.</p></div>
  <div><b>×0.93 · ×0.88</b><span class="bn-label">CRPS against Timestral-5M</span><p>On 48 real engineering test sets, with the pre-trained guide.</p></div>
  <div><b>55 ms</b><span class="bn-label">One signal, one CPU thread</span><p>A guided forecast of 32 paths from Bantham-1.2M.</p></div>
  <div><b>100%</b><span class="bn-label">Inside physical bounds</span><p>Every path value, on every test set.</p></div>
</div>

<section class="bn-band bn-band--white" markdown>

<div class="bn-head" markdown>
<div markdown>
<p class="bn-chip"><span>+</span>Why Bantham</p>

## Built for physical systems. <span>Small enough to run beside them.</span>
</div>
<div class="bn-head__aside bn-head__aside--end" markdown>
[Explore the models](models.md){ .md-button .bn-pill }
</div>
</div>

<div class="bn-points">
  <div><span class="bn-label">01</span><h3>Paths, not only quantiles.</h3><p>Every forecast is a set of joint sample paths across several signals. Sustained exceedances, joint conditions and time to threshold are read off them.</p></div>
  <div><span class="bn-label">02</span><h3>Physical.</h3><p>A floor and a ceiling per target are enforced inside the model, on every path and every quantile.</p></div>
  <div><span class="bn-label">03</span><h3>Planned inputs.</h3><p>Setpoints, schedules and flight plans are read as known-future inputs, alongside measurements seen only in the past.</p></div>
  <div><span class="bn-label">04</span><h3>Guided.</h3><p>A pre-trained guide of a few thousand parameters steers each forecast inside the graph, and lifts small models most.</p></div>
  <div><span class="bn-label">05</span><h3>Small.</h3><p>Tens of milliseconds for a signal on one CPU thread. No GPU, no PyTorch, and no call to anyone's API.</p></div>
  <div><span class="bn-label">06</span><h3>Correctable.</h3><p>Fold in what the site knows with a maximum-entropy tilt: exact, convex, and honest about what is not reachable.</p></div>
  <div><span class="bn-label">07</span><h3>Familiar.</h3><p>The same calls as Timestral and Chronos-2, a GluonTS predictor, and a command-line tool for a CSV in, quantiles out.</p></div>
  <div><span class="bn-label">08</span><h3>Open.</h3><p>Apache-2.0, code and weights. The ONNX graph is a documented contract, so anything that runs ONNX can serve it.</p></div>
</div>

</section>

<section class="bn-band bn-band--panel" markdown>

<div class="bn-head" markdown>
<div markdown>
<p class="bn-chip"><span>+</span>Events</p>

## Ask the forecast <span>a question.</span>
</div>
<div class="bn-head__aside" markdown>
Most forecasting models answer "what is the most likely value?". An engineer asks whether the temperature will cross the alarm threshold, and when. A Bantham forecast is a set of whole possible futures, 128 by default, and every question is answered by counting the paths on which it holds.
</div>
</div>

<div class="bn-split" markdown>
<div class="bn-card" markdown>
<div class="bn-card__bar"><span class="bn-label">events.py</span><span class="bn-label">Python</span></div>

```python
import bantham
from bantham.events import above

model = bantham.Forecaster.from_pretrained("digiLab-ai/bantham-1.2M")
fc = model.forecast(history, prediction_length=64,
                    known_covariates=flight_plan, floor=0.0)

hot = above("T48", 1887.0)       # true or false at each step
fc.prob(hot)                     # will it cross the threshold?
fc.prob(hot.for_at_least(10))    # ... and stay there ten steps?
fc.prob_by(hot)                  # P(crossed by step h)
fc.paths                         # (B, 128, V, 64), all >= 0
```

</div>
<div markdown>
<div class="bn-rows">
  <div><span class="bn-label">01</span><h3>Will it cross the threshold?</h3><p><code>fc.prob(hot)</code></p></div>
  <div><span class="bn-label">02</span><h3>And stay there for ten steps?</h3><p><code>fc.prob(hot.for_at_least(10))</code></p></div>
  <div><span class="bn-label">03</span><h3>By when?</h3><p><code>fc.prob_by(hot)</code></p></div>
  <div><span class="bn-label">04</span><h3>What do the futures look like?</h3><p><code>fc.paths</code></p></div>
</div>

<div class="bn-actions" style="margin-top: 1.4rem" markdown>
[How events work](events.md){ .md-button .bn-dark }
[Hard constraints](constraints.md){ .md-button }
</div>
</div>
</div>

</section>

<section class="bn-band" markdown>

<div class="bn-head" markdown>
<div markdown>
<p class="bn-chip"><span>+</span>Benchmarks</p>

## Accuracy for size. <span>48 real engineering test sets.</span>
</div>
<div class="bn-head__aside" markdown>
Every model is scored on identical windows. Bantham is built for driven, bounded, multichannel physical systems. It is not a general-purpose forecaster: series with no physical process behind them, such as retail sales or web traffic, are not what it was trained for.
</div>
</div>

<div class="bn-split" markdown>
<figure markdown>
<div class="bn-card">
<div class="bn-card__bar"><span class="bn-label">CRPS relative to Timestral-5M</span><span class="bn-label">Lower is better</span></div>
<img src="assets/accuracy-vs-size.png#only-light" alt="CRPS relative to Timestral-5M against model size on 48 real engineering test sets, for Bantham-1.2M, Bantham-4.7M and other foundation models from 4M to 2.5B parameters">
<img src="assets/accuracy-vs-size-dark.png#only-dark" alt="CRPS relative to Timestral-5M against model size on 48 real engineering test sets, for Bantham-1.2M, Bantham-4.7M and other foundation models from 4M to 2.5B parameters">
</div>
<figcaption>Teal points are Bantham: at each size the backbone is on top and the same model with its guide is below.</figcaption>
</figure>
<div markdown>

| Model | CRPS against Timestral-5M |
|---|--:|
| **Bantham-1.2M** with its guide | ×0.932 |
| **Bantham-4.7M** with its guide | ×0.883 |
| Timestral-5M (5.2M parameters) | ×1.000 |
| Timestral-28M | ×0.910 |

<div class="bn-actions" style="margin-top: 1.4rem" markdown>
[Read the benchmarks](benchmarks.md){ .md-button .bn-dark }
</div>
</div>
</div>

</section>

<section class="bn-band bn-band--panel" markdown>

<div class="bn-lists" markdown>
<div class="bn-list" markdown>
<div class="bn-list__head" markdown><span class="bn-label">Start here</span>[Quickstart](quickstart.md)</div>
<a class="bn-item" href="quickstart/"><span class="bn-label">01<br>First steps</span><span><b>Quickstart</b><small>Install, and a first forecast from arrays or a DataFrame.</small></span></a>
<a class="bn-item" href="models/"><span class="bn-label">02<br>First steps</span><span><b>The models</b><small>The two members, guided and backbone graphs, and which to load.</small></span></a>
<a class="bn-item" href="inputs/"><span class="bn-label">03<br>Guide</span><span><b>Preparing inputs</b><small>From your arrays or DataFrame to a forecast-ready context.</small></span></a>
<a class="bn-item" href="forecasts/"><span class="bn-label">04<br>Guide</span><span><b>Reading a forecast</b><small>Quantiles, paths, and what each is for.</small></span></a>
<a class="bn-item" href="events/"><span class="bn-label">05<br>Guide</span><span><b>Events</b><small>Turning engineering questions into probabilities.</small></span></a>
<a class="bn-item" href="constraints/"><span class="bn-label">06<br>Guide</span><span><b>Hard constraints</b><small>Floors, ceilings and rate limits, per asset.</small></span></a>
</div>
<div class="bn-list" markdown>
<div class="bn-list__head" markdown><span class="bn-label">Go further</span>[API reference](api.md)</div>
<a class="bn-item" href="maxent/"><span class="bn-label">07<br>Guide</span><span><b>The maximum-entropy tilt</b><small>Folding site knowledge into the forecast cloud.</small></span></a>
<a class="bn-item" href="runtime/"><span class="bn-label">08<br>Guide</span><span><b>Long horizons and performance</b><small>Rollouts past the native horizon, speed knobs and load time.</small></span></a>
<a class="bn-item" href="migrating/"><span class="bn-label">09<br>Guide</span><span><b>Coming from another model</b><small>Side by side with Timestral, Chronos-2, TimesFM and Toto.</small></span></a>
<a class="bn-item" href="benchmarks/"><span class="bn-label">10<br>Results</span><span><b>Benchmarks</b><small>Accuracy, calibration of the paths, and speed.</small></span></a>
<a class="bn-item" href="onnx-contract/"><span class="bn-label">11<br>Reference</span><span><b>The ONNX contract</b><small>Serving Bantham from anything that runs ONNX.</small></span></a>
<a class="bn-item" href="api/"><span class="bn-label">12<br>Reference</span><span><b>API reference</b><small>The public classes and modules, in one place.</small></span></a>
</div>
</div>

</section>

<section class="bn-band bn-band--night bn-close" markdown>

## Engineering beyond the unknown.

<p>Bantham is one of the models in digiLab's Uncertainty Engine, where a guide is fitted to an asset's own history and a forecast is monitored once it is in service.</p>

<div class="bn-actions" markdown>
[The Uncertainty Engine](uncertainty-engine.md){ .md-button .md-button--primary }
[digilab.ai](https://digilab.ai){ .md-button .bn-out }
</div>

<span class="bn-wordmark" aria-hidden="true">Bantham</span>

</section>

</div>
