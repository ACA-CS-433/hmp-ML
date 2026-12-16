"""Mean-based M-step of the stage scales vs the exact M-step.

Cost of the mean-based M-step (issue #336). HMP updates the scale of each stage distribution by matching the mean
of the distribution to the expected stage duration (``time_mstep="mean"``). This is
the exact M-step only for the Gamma. We measure what it costs for Gamma, Weibull,
Lognormal and Wald durations, against the exact M-step of the discrete pmf maximized
numerically (``time_mstep="numerical"``), which turns HMP's EM into an exact EM whose
fixed points are maxima of the likelihood (the reference for the "direct optimization
of the likelihood" of #336).

Validation of the closed forms. The closed-form M-steps (``time_mstep="closed_form"``: E_w[d^k], E_w[log d],
E_w[d] and E_w[1/d]) are validated against that reference: same scales, same
likelihood, monotone EM.

Two kinds of data:

* ``synthetic``: drawn from the HMP model itself (durations from the discrete pmf of
  the model, white N(0, 1) noise on the cross-correlation), for the four laws. The
  true parameters are known exactly, so scale and event-time errors are meaningful.
* ``realistic``: the MNE simulations of the duration-weights benchmark
  (``experiments/estim_d_probs/simulated``, TPRPPV protocol: cortical sources,
  coloured sensor noise, durations shifted by 50 ms rather than truncated). The HMP
  model is misspecified; Gamma, Weibull and Wald only.

For each dataset and each M-step, EM is started (a) from the true parameters and
(b) from HMP's default starting point. We also isolate one M-step: from the E-step
at the true parameters, the gap ``Q_j(numerical) - Q_j(method)`` of the expected
complete log-likelihood.

Usage (from the repository root)::

    python experiments/mstep/mstep_benchmark.py            # everything
    python experiments/mstep/mstep_benchmark.py --quick    # small smoke run
    python experiments/mstep/mstep_benchmark.py --part synthetic

Results go to ``experiments/mstep/results/`` (one CSV per dataset, so an interrupted
run resumes where it stopped, then ``summary.md`` and figures).
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import xarray as xr  # noqa: E402

import hmp  # noqa: E402
from hmp.distributions import Gamma, Lognormal, Wald, Weibull  # noqa: E402
from hmp.models import EventModel  # noqa: E402
from hmp.patterndata import PatternData  # noqa: E402
from hmp.patterns import HalfSine  # noqa: E402

assert Path(hmp.__file__).resolve().is_relative_to(REPO), f"wrong hmp: {hmp.__file__}"

METHODS = ("mean", "closed_form", "numerical")
RES_DIR = HERE / "results"
SIM_DIR = REPO / "experiments" / "estim_d_probs" / "simulated"

SFREQ = 100  # Hz: 1 sample = 10 ms
LOC_SAMPLES = 5  # 50 ms location between internal events (pattern width)
N_EVENTS = 3

LAWS = {  # name -> hmp distribution with its fixed shape
    "Gamma 2": Gamma(2),
    "Gamma 3": Gamma(3),
    "Gamma 4": Gamma(4),
    "Weibull 1.5": Weibull(1.5),
    "Weibull 2": Weibull(2),
    "Weibull 3": Weibull(3),
    "Weibull 4": Weibull(4),
    "Lognormal 0.5": Lognormal(0.5),
    "Lognormal 0.8": Lognormal(0.8),
    "Wald 0.25": Wald(0.25),
    "Wald 0.5": Wald(0.5),
    "Wald 1": Wald(1.0),
}
SYNTHETIC_LAWS = ["Gamma 2", "Weibull 1.5", "Weibull 3", "Lognormal 0.5", "Lognormal 0.8",
                  "Wald 0.25", "Wald 1"]
REALISTIC_LAWS = ["Gamma 2", "Gamma 3", "Gamma 4", "Weibull 2", "Weibull 3", "Weibull 4",
                  "Wald 0.25", "Wald 0.5", "Wald 1"]


# --------------------------------------------------------------------------- data
def synthetic_dataset(law, amplitude, seed, n_trials=150, n_dims=4):
    """Data drawn from the HMP model: discrete pmf durations, white N(0,1) noise."""
    dist = LAWS[law]
    rng = np.random.default_rng(seed)
    model = EventModel(n_events=N_EVENTS, distribution=dist)
    locations = model._time_to_samples(model.locations, SFREQ)
    stage_means = rng.uniform(8, 35, N_EVENTS + 1)  # 80-350 ms between peaks
    scales = np.array([dist.mean_to_scale(m) for m in stage_means])
    max_d = 400
    pmfs = []
    for j, scale in enumerate(scales):
        p = model.distribution_pdf(dist.shape, scale, max_d)
        p[: locations[j]] = 0
        pmfs.append(p / p.sum())
    true_d = np.column_stack([rng.choice(max_d, n_trials, p=p) for p in pmfs])
    durations = true_d.sum(axis=1) + 1
    topo = rng.normal(0, 1, size=(N_EVENTS, n_dims))
    topo *= amplitude / np.linalg.norm(topo, axis=1, keepdims=True)  # ||w_e|| = amplitude

    ends = np.cumsum(durations) - 1
    starts = ends - durations + 1
    cross_corr = rng.normal(size=(durations.sum(), n_dims))
    peaks = np.cumsum(true_d[:, :-1], axis=1)
    for trial in range(n_trials):
        cross_corr[starts[trial] + peaks[trial]] += topo
    pattern = HalfSine(50)
    pdata = PatternData(
        durations=xr.DataArray(durations, dims="trial", coords={"trial": np.arange(n_trials)}),
        starts=starts, ends=ends, sfreq=SFREQ, pattern=pattern, template=pattern.template,
        cross_corr=cross_corr,
    )
    true_tpars = np.column_stack([np.full(N_EVENTS + 1, dist.shape), scales])
    return dict(pdata=pdata, true_d=true_d, true_cpars=topo, true_tpars=true_tpars)


def realistic_dataset(law, amplitude, iteration):
    """Load a duration-weights benchmark simulation (MNE sources + coloured noise), or None if absent/invalid."""
    import mne

    from hmp import simulations

    mne.set_log_level("error")
    name, shape = law.split()
    stem = f"{name.lower()}{shape}_{amplitude}_{iteration}_100_raw"
    fif = SIM_DIR / f"{stem}.fif"
    if not fif.exists():
        return None
    events = np.load(SIM_DIR / f"{stem}_generating_events.npy")
    resp_trigger = int(np.max(events[:, 2]))

    def keep_signal(data, montage, events, verbose, preprocessing_kwargs):
        return data, events

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        epoch_data, _ = hmp.io.read_mne_raw(
            [str(fif)], centering_id={"stimulus/0": 1}, event_id={"response/0": resp_trigger},
            events_provided=[events], montage=simulations.sim_info().get_montage(),
            preprocessing_fn=keep_signal, verbose=False,
            epoching_kwargs={"tmin": -0.2, "tmax": 5.0, "baseline": (None, 0)})
        if np.any(np.isnan(epoch_data.response_time.values)):
            return None
        base = hmp.basedata.default(epoch_data, n_comp=5, duration_id="response_time",
                                    verbose=False)
    pdata = PatternData.from_basedata(base)
    model = EventModel(n_events=N_EVENTS, distribution=LAWS[law])
    true_d, true_tpars, true_cpars, _ = simulations.simulated_times_and_parameters(
        events, model, pdata)
    true_d = np.asarray(true_d, dtype=int)
    if not np.array_equal(pdata.durations.values - 1, true_d.sum(axis=1)):
        return None
    return dict(pdata=pdata, true_d=true_d, true_cpars=np.asarray(true_cpars, dtype=float),
                true_tpars=np.asarray(true_tpars, dtype=float))


# --------------------------------------------------------------------------- measures
def isolated_mstep(law, data):
    """One M-step from the E-step at the true parameters: scales and Q_j gaps."""
    pdata = data["pdata"]
    model = EventModel(n_events=N_EVENTS, distribution=LAWS[law])
    model.n_dims = pdata.cross_corr.shape[1]
    cpars, tpars = data["true_cpars"], data["true_tpars"]
    _, eventprobs, _ = model.estim_probs(pdata, cpars, tpars)
    weights = model.estim_duration_probs(pdata, cpars, tpars).sum(axis=0)
    max_dur = weights.shape[0]
    scales = {}
    model.time_mstep = "mean"
    scales["mean"] = model.get_channel_time_parameters_expectation(pdata, eventprobs)[1][:, 1]
    for method in ("closed_form", "numerical"):
        model.time_mstep = method
        scales[method] = model.scale_parameters_from_durations(weights, tpars, SFREQ)[:, 1]
    n_trials = len(pdata.durations)
    rows = []
    for j in range(N_EVENTS + 1):
        q = {m: model.expected_log_pmf(scales[m][j], weights[:, j], j, max_dur, SFREQ)
             for m in METHODS}
        for m in METHODS:
            rows.append(dict(stage=j, method=m, scale=scales[m][j],
                             rel_scale_vs_numerical=scales[m][j] / scales["numerical"][j] - 1,
                             q_gap_per_trial=(q["numerical"] - q[m]) / n_trials))
    return rows


def fit_one(law, data, method, start):
    pdata = data["pdata"]
    model = EventModel(n_events=N_EVENTS, distribution=LAWS[law], time_mstep=method)
    kwargs = {}
    if start == "true":
        kwargs = dict(channel_pars=data["true_cpars"].copy(), time_pars=data["true_tpars"].copy())
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pdata, verbose=False, **kwargs)
    elapsed = time.perf_counter() - t0
    tpars = np.asarray(model.time_pars, dtype=float).reshape(N_EVENTS + 1, 2)
    cpars = np.asarray(model.channel_pars, dtype=float).reshape(N_EVENTS, -1)
    traces = np.asarray(model.traces, dtype=float)
    traces = traces[np.isfinite(traces)]
    drops = np.diff(traces) / np.abs(traces[:-1])

    # event times: posterior mean position vs true peak (ms)
    _, eventprobs, _ = model.estim_probs(pdata, cpars, tpars)
    expected_t = np.einsum("tse,s->te", eventprobs, np.arange(eventprobs.shape[1]))
    true_t = np.cumsum(data["true_d"][:, :-1], axis=1)
    mae_ms = np.mean(np.abs(expected_t - true_t)) * 1000 / pdata.sfreq
    row = dict(method=method, start=start, loglik=float(np.ravel(model.lkhs)[0]),
               n_iter=len(traces) - 1, seconds=elapsed, event_mae_ms=mae_ms,
               max_rel_drop=float(max(0.0, -drops.min())) if len(drops) else 0.0)
    for j in range(N_EVENTS + 1):
        row[f"scale_{j}"] = tpars[j, 1]
        row[f"true_scale_{j}"] = data["true_tpars"][j, 1]
    return row


def run_dataset(kind, law, amplitude, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "data was not padded" from PatternData
        data = (synthetic_dataset(law, amplitude, seed) if kind == "synthetic"
                else realistic_dataset(law, amplitude, seed))
    if data is None:
        return None, None
    base = dict(kind=kind, law=law, amplitude=amplitude, seed=seed,
                n_trials=len(data["pdata"].durations))
    mstep_rows = [dict(base, **r) for r in isolated_mstep(law, data)]
    fit_rows = [dict(base, **fit_one(law, data, method, start))
                for start in ("true", "default") for method in METHODS]
    return pd.DataFrame(mstep_rows), pd.DataFrame(fit_rows)


# --------------------------------------------------------------------------- report
def summarize(fits, msteps):
    def mean_sem(s):
        return f"{s.mean():.3g} ± {s.sem():.2g}" if len(s) > 1 else f"{s.mean():.3g}"

    lines = ["# Mean-based vs exact M-step of the stage scales", ""]
    lines += ["Generated by `experiments/mstep/mstep_benchmark.py`. Mean ± standard error over "
              "datasets.", ""]

    lines += ["## 1. One isolated M-step (E-step at the true parameters)", "",
              "`q_gap` = Q_j(numerical) - Q_j(method), per trial, summed over the stages "
              "(>= 0; 0 = exact M-step). `|scale err|` = mean over stages of "
              "|scale / numerical scale - 1|.", ""]
    ms = msteps.assign(abs_rel=msteps.rel_scale_vs_numerical.abs())
    per_ds = ms.groupby(["kind", "law", "amplitude", "seed", "method"]).agg(
        q_gap=("q_gap_per_trial", "sum"), abs_rel=("abs_rel", "mean")).reset_index()
    tab = per_ds.groupby(["kind", "law", "method"]).agg(
        q_gap=("q_gap", mean_sem), scale_err=("abs_rel", mean_sem)).unstack("method")
    lines += [tab.to_markdown(), ""]

    lines += ["## 2. Full EM fits", "",
              "`Δloglik` = log-likelihood of the fit minus that of the numerical M-step "
              "fit, same dataset and start (< 0: worse). `event MAE` = mean |posterior mean "
              "position - true peak| (ms). `max drop` = largest relative decrease of the "
              "likelihood along the EM trace (0 for an exact EM).", ""]
    ref = fits[fits.method == "numerical"].set_index(["kind", "law", "amplitude", "seed",
                                                      "start"]).loglik
    f = fits.join(ref.rename("ref"), on=["kind", "law", "amplitude", "seed", "start"])
    f["dloglik"] = f.loglik - f.ref
    scale_cols = [c for c in f.columns if c.startswith("scale_")]
    rel = np.column_stack([f[c] / f[f"true_{c}"] - 1 for c in scale_cols])
    f["true_scale_err"] = np.abs(rel).mean(axis=1)
    for start in ("true", "default"):
        sub = f[f.start == start]
        tab = sub.groupby(["kind", "law", "method"]).agg(
            dloglik=("dloglik", mean_sem), event_mae_ms=("event_mae_ms", mean_sem),
            scale_err_vs_truth=("true_scale_err", mean_sem), n_iter=("n_iter", mean_sem),
            seconds=("seconds", mean_sem), max_drop=("max_rel_drop", "max"))
        lines += [f"### Start: {start} parameters", "", tab.to_markdown(), ""]
    syn = f[(f.kind == "synthetic") & (f.start == "true")]
    if len(syn):
        bias = pd.DataFrame({
            "law": syn.law, "method": syn.method,
            "external (0, n)": [np.mean([r[f"scale_{j}"] / r[f"true_scale_{j}"] - 1
                                         for j in (0, N_EVENTS)]) for _, r in syn.iterrows()],
            "internal (1..n-1)": [np.mean([r[f"scale_{j}"] / r[f"true_scale_{j}"] - 1
                                           for j in range(1, N_EVENTS)])
                                  for _, r in syn.iterrows()],
        })
        lines += ["### Signed scale bias by stage type (synthetic, start: true)", "",
                  "Relative bias `scale / true scale - 1`. Internal stages are truncated at "
                  "the location without renormalization (PR #335): their bias affects every "
                  "M-step, the Gamma included (where mean = exact).", "",
                  bias.groupby(["law", "method"]).agg(mean_sem).to_markdown(), ""]
    lines += ["`scale_err_vs_truth` is only meaningful for `synthetic` data; for `realistic` "
              "data the 'true' scale is `mean_to_scale(mean duration)` of a shifted law, "
              "which is not a parameter of the (truncated) HMP model.", ""]
    (RES_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return f


def plot(f, msteps):
    import matplotlib.pyplot as plt

    colors = {"mean": "#257de0", "closed_form": "#f47230", "numerical": "#00b894"}
    for kind in f.kind.unique():
        sub = f[(f.kind == kind) & (f.start == "true")]
        laws = list(dict.fromkeys(sub.law))
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(laws) + 1.6), sharey=True)
        y = np.arange(len(laws))
        for k, method in enumerate(("mean", "closed_form")):
            g = sub[sub.method == method].groupby("law")
            for ax, col, label in ((axes[0], "dloglik", "Δ log-likelihood vs numerical M-step"),
                                   (axes[1], "event_mae_ms", "event-time MAE (ms)")):
                m = g[col].mean().reindex(laws)
                e = g[col].sem().reindex(laws).fillna(0)
                ax.errorbar(m, y + (k - 0.5) * 0.25, xerr=e, fmt="o", ms=6,
                            color=colors[method], label=method, capsize=2, lw=1.5)
                ax.set_xlabel(label)
        g = sub[sub.method == "numerical"].groupby("law")["event_mae_ms"]
        axes[1].errorbar(g.mean().reindex(laws), y + 0.25, xerr=g.sem().reindex(laws).fillna(0),
                         fmt="o", ms=6, color=colors["numerical"], label="numerical", capsize=2,
                         lw=1.5)
        axes[0].axvline(0, color="#9c9c9c", lw=1)
        axes[0].set_yticks(y, laws)
        axes[0].invert_yaxis()
        for ax in axes:
            ax.grid(axis="x", color="#e6e6e6", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].legend(frameon=False, loc="lower right")
        fig.suptitle(f"Mean-based vs exact M-step — {kind} data, EM started at the true parameters", x=0.01,
                     ha="left")
        fig.tight_layout()
        fig.savefig(RES_DIR / f"fits_{kind}.png", dpi=130)
        plt.close(fig)


# --------------------------------------------------------------------------- main
def build_grid(part="all", quick=False, seeds=5):
    """List of (kind, law, amplitude, seed) datasets of the benchmark."""
    grid = []
    if part in ("synthetic", "all"):
        laws = ["Weibull 1.5", "Lognormal 0.8", "Wald 0.25"] if quick else SYNTHETIC_LAWS
        amps = [3.0] if quick else [3.0, 4.0]  # ||w_e||: per-event log-gain ||w||^2/2
        grid += [("synthetic", law, a, s) for law in laws for a in amps
                 for s in range(1 if quick else seeds)]
    if part in ("realistic", "all"):
        laws = ["Weibull 2", "Wald 0.25"] if quick else REALISTIC_LAWS
        amps = ["5e-08"] if quick else ["2e-08", "5e-08"]
        grid += [("realistic", law, a, s) for law in laws for a in amps
                 for s in range(1 if quick else 3)]
    return grid


def dataset_key(kind, law, amplitude, seed):
    return f"{kind}_{law.replace(' ', '')}_{amplitude}_{seed}"


def run(grid, verbose=True):
    """Run (or load from ``results/rows``) every dataset of ``grid``.

    Returns ``(fits, msteps)``: one row per (dataset, start, method) fit, and one row
    per (dataset, stage, method) of the isolated M-step.
    """
    rows_dir = RES_DIR / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for kind, law, amp, seed in grid:
        key = dataset_key(kind, law, amp, seed)
        if (rows_dir / f"{key}_fits.csv").exists() or (rows_dir / f"{key}.skip").exists():
            continue
        try:
            msteps, fits = run_dataset(kind, law, amp, seed)
        except Exception as err:  # one failing dataset must not stop the run
            print(f"{key:<36} FAILED {err!r}", flush=True)
            continue
        if fits is None:
            (rows_dir / f"{key}.skip").touch()
            if verbose:
                print(f"{key:<36} skipped (no valid data)", flush=True)
            continue
        msteps.to_csv(rows_dir / f"{key}_msteps.csv", index=False)
        fits.to_csv(rows_dir / f"{key}_fits.csv", index=False)
        if verbose:
            print(f"{key:<36} ok ({time.perf_counter() - t0:.0f} s)", flush=True)

    wanted = {dataset_key(*g) for g in grid}
    fits = pd.concat([pd.read_csv(p) for p in rows_dir.glob("*_fits.csv")
                      if p.name[:-9] in wanted], ignore_index=True)
    msteps = pd.concat([pd.read_csv(p) for p in rows_dir.glob("*_msteps.csv")
                        if p.name[:-11] in wanted], ignore_index=True)
    return fits, msteps


def main():
    parser = argparse.ArgumentParser(description=__doc__.split(chr(10) * 2)[0])
    parser.add_argument("--part", choices=["synthetic", "realistic", "all"], default="all")
    parser.add_argument("--quick", action="store_true", help="1 seed, 1 amplitude, 3 laws")
    parser.add_argument("--seeds", type=int, default=5, help="synthetic seeds per cell")
    args = parser.parse_args()
    fits, msteps = run(build_grid(args.part, args.quick, args.seeds))
    f = summarize(fits, msteps)
    plot(f, msteps)
    print((RES_DIR / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
