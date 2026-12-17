HMP
==========

> [!WARNING]
> We are transitionning to a stable version of HMP 1.0.0 by autumn 2026. There will be some bumps on the road sorry for that. The stable version 0.5.0 is usable but we recommend new users to start with the latest version as this will be closer to the future stable version (and is also the one presented on [readthedocs: https://hmp.readthedocs.io/en/latest/welcome.html](https://hmp.readthedocs.io/en/latest/welcome.html)). In case of problem or questions because of the transition period don't hesitate to open issues, threads in the discussion section or drop an email to one of the contributor (e.g. see https://github.com/GWeindel).



![](plots/general_illustration.png)


HMP is an open-source Python package to analyze neural time-series (e.g. EEG) to estimate Hidden Multivariate Patterns.  HMP is described in Weindel, van Maanen & Borst (2024, [paper](https://direct.mit.edu/imag/article/doi/10.1162/imag_a_00400/125469/Trial-by-trial-detection-of-cognitive-events-in)
) and is a generalized and simplified version of the HsMM-MVPA method developed by Anderson, Zhang, Borst, & Walsh  ([2016](https://psycnet.apa.org/doi/10.1037/rev0000030)).

As a summary of the method, an HMP model parses the reaction time into a number of successive events determined based on patterns in a neural time-serie (e.g. EEG, MEG). Hence any reaction time (or any other relevant behavioral duration) can then be described by a number of cognitive events and the duration between them estimated using HMP. The important aspect of HMP is that it is a whole-brain analysis (or whole scalp analysis) that estimates the peak of trial-recurrent multivariate events on a single-trial basis. These by-trial estimates allow you then to further dig into any aspect you are interested in a signal:
- Describing an experiment or a clinical sample in terms of events detected in the EEG signal
- Describing experimental effects based on the time onset of a particular event
- Estimating the effect of trial-wise manipulations on the identified event presence and time occurrence (e.g. the by-trial variation of stimulus strength or the effect of time-on-task)
- Time-lock EEG signal to the onset of a given event and perform classical ERPs or time-frequency analysis based on the onset of a new event
- And many more (e.g. evidence accumulation models, classification based on the number of events in the signal,...)

# Documentation

The documentation for the latest version is available on  [readthedocs: https://hmp.readthedocs.io/en/latest/welcome.html](https://hmp.readthedocs.io/en/latest/welcome.html)

# To get started
To get started with the code you can run the different tutorials in `docs/source/notebooks` after having installed HMP (see documentation)
- [General aspects on HMP (tutorial 1)](docs/source/notebooks/1-How_HMP_works.ipynb)
- [The different estimation methods (tutorial 2)](docs/source/notebooks/2-The_different_model_classes.ipynb)
- [Applying HMP to real data (tutorial 3)](docs/source/notebooks/3-Applying_HMP_to_real_data.ipynb)
- [Load your own EEG data ](docs/source/notebooks/Data_loading.ipynb)

# Modifications for the CS-433 project

## Hallucination metric
For each event we build a null model from the fitted one: same time and channel parameters, except that the channel contribution of the studied event is set to 0. At each trial's most likely onset we compare the event probability under the fitted model with one under the null model. This is the hallucination metric ([issue #183](https://github.com/GWeindel/hmp/issues/183)). A value close to 0 means that the EEG contribution adds little information and that the event position is primarily determined by the time distribution.

### What to run
- Install the package from the root of the repository: `pip install -e .` (the simulations need this version of hmp).
- All the results are in `docs/source/notebooks/Metrics.ipynb`. This file will download the SAT data.
- The last part of the notebook "Testing the metric on data that have hallucinated events", takes about 6 hours to run with the full settings. Set `TESTING = TRUE` if you want a short run (3 seeds, 300 trials).
- Tests: `tests/test_hallucination_metric.py`.

### Files added
- `docs/source/notebooks/Metrics.ipynb`: the notebook with all the results.
- Creation of a new folder `hmp/evaluation` that contains `__init__.py`, `metrics.py` that introduced the new hallucination metric and `visualisation.py`to visualize the metric.
- Tests: `pytest tests/test_hallucination_metric.py`.

### Files modified
- `hmp/__init__.py` : exposes the new module.

## Exact M-step of the stage durations

The M-step of HMP updates the scale of each stage distribution by matching the mean of the distribution to the expected stage duration. This is the exact M-step only for the Gamma ([issue #336](https://github.com/GWeindel/hmp/issues/336)). These changes compute the posterior of each stage duration and use it for an exact M-step of the scales, for the Gamma, Weibull, Lognormal and Wald distributions. All new behaviour is behind a new option: the default (`time_mstep="mean"`) gives the same results as before.

### Files added
- `docs/source/weights_calculs.pdf`: derivation of the posterior of the stage durations from the forward and backward variables (hidden semi-Markov models, Yu 2010).
- `experiments/estim_d_probs/estim_d_probs_benchmark.ipynb`: benchmark of the posterior of the stage durations on realistic simulations (MNE sources, coloured noise), against the product of event marginals used in [PR #267](https://github.com/GWeindel/hmp/pull/267). Results in `experiments/estim_d_probs/benchmark_results/`.
- `experiments/mstep/mean_mstep_cost_benchmark.ipynb`: what the current mean-based M-step costs compared with the exact M-step (log-likelihood at convergence, scales, event times, monotonicity of EM).
- `experiments/mstep/closed_form_mstep_validation_benchmark.ipynb`: validation of the closed-form M-steps against the exact M-step of the discrete distribution.
- `experiments/mstep/mstep_benchmark.py`: data generation, fits and measures shared by the two notebooks above. Results cached in `experiments/mstep/results/rows/`.
- `experiments/variants/benchmark_mstep_variants.ipynb`: comparison of four M-steps (devel, the closed forms, [PR #341](https://github.com/GWeindel/hmp/pull/341), PR #341 with its searches bounded by the closed forms) on fixed-n fits and on the distribution matrix of appendix C of the 2024 paper (TPR, PPV, computation cost).
- `experiments/variants/run_variants.py`: runs the four variants, each in processes that import its own version of `hmp` (PR #341 must be cloned in `../hmp-pr341` to recompute). Results cached in `experiments/variants/results/`.

### Files modified
- `hmp/models/event.py`, class `EventModel`:
  - `_forward_backward` (new): the forward/backward computation, moved unchanged out of `estim_probs` so that it can be reused. It also returns the gains, the pmf and the trial durations.
  - `estim_probs`: now calls `_forward_backward`. Its output is identical to before.
  - `estim_duration_probs` (new): posterior probability that each stage of each trial lasts `d` samples. Internal stages use the joint posterior of the two surrounding events. PR #267 used the product of their marginals, which is wrong when the event positions are dependent.
  - `duration_probabilities` (new): group-aware wrapper of `estim_duration_probs`, returned as an `xarray.DataArray`.
  - Selection of trials (`subset_epochs`): `None` now selects all trials (it raised a `TypeError`), and a full-length list of trial indices is no longer mistaken for a boolean mask (trial 0 was silently dropped).
  - `__init__`: new argument `time_mstep` (`"mean"`, the default and current behaviour; `"closed_form"`; or `"numerical"`), checked against `TIME_MSTEPS`.
  - `get_channel_time_parameters_expectation`: takes the current `channel_pars` and `time_pars`. When `time_mstep` is not `"mean"`, it computes the posterior of the stage durations and updates the scales with `scale_parameters_from_durations`.
  - `scale_parameters_from_durations` (new): exact M-step of the scale of each stage, with the closed forms (`"closed_form"`) or with a 1-D numerical maximization (`"numerical"`).
  - `expected_log_pmf` and `numerical_scale` (new): the M-step objective on the discrete pmf actually used by the model (grid normalization and location included), and its 1-D maximization. This exact M-step is the reference for the benchmarks.
- `hmp/distributions.py`: new method `mstep_scale(durations, weights)` in `Gamma`, `Weibull`, `Lognormal` and `Wald`. It returns the scale that maximizes the weighted log-density for a fixed shape, in closed form: `E_w[d]/a` (Gamma), `E_w[d^a]^(1/a)` (Weibull), `exp(E_w[log d])` (Lognormal), and the positive root of a quadratic equation (Wald). New helper `_weighted_mean`, which ignores durations of zero weight so that `log 0` or `1/0` never occurs.
- `hmp/estimators/em.py`, `EMEstimator.em`: passes the current parameters to the M-step, which needs them to compute the posterior of the stage durations.
- `hmp/models/cumulative.py`, `CumulativeMethod`: new argument `time_mstep`, passed to every `EventModel` that the method fits.

## Event recovery (TPR / PPV)

The hallucination metric is compared with a null-event criterion on simulations (3 true events, 9 generating × 9 fitted laws, three M-steps).

### What to run
- The raw results are in `experiments/distribution_results_mstep/`, so the simulations do not need to be rerun.
- Analysis: run `experiments/tpr_ppv_analysis.ipynb` from the `experiments` folder.
- To regenerate the results (in an empty results folder): run `experiments/PS_distributions_server.py` as a SLURM array job (one seed per task).
- Tests: `pytest experiments/test_tpr_ppv.py`.

### Files added
- `experiments/tpr_ppv.py`: TPR, PPV, ghost and duplicate counts.
- `experiments/PS_distributions_server.py`: simulations and fits.
- `experiments/tpr_ppv_analysis.ipynb`: analysis of the results.
- `experiments/test_tpr_ppv.py`: tests of `tpr_ppv.py`.
- `experiments/distribution_results_mstep/`: raw results (NetCDF).
- `experiments/figures_mstep/`: figures and tables made by the notebook.

# Citation: 
To cite the HMP method you can use the following paper: 
```
Weindel, G., van Maanen, L., & Borst, J. P. (2024). Trial-by-trial detection of cognitive events in neural time-series. Imaging Neuroscience, 2, 1-28.
```
