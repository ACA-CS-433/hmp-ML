"""Benchmark of four M-steps of the stage scales: devel, closed forms, PR #341, PR #341 bounded.

Variants
--------
- ``devel``: this repository with ``time_mstep="mean"`` (bit-identical to devel).
- ``closed_form``: this repository with ``time_mstep="closed_form"`` (closed-form M-steps).
- ``pr341``: PR #341 (``../hmp-pr341``, branch renormalized-stages-noise-model) with
  ``scale_update="exact"``, unmodified.
- ``pr341_bounded``: the same code, but the 1-D searches of the exact M-step are bounded
  around the closed-form scale (``[theta_cf / 20, 20 theta_cf]``) and fall back to it
  (``start = theta_cf``) instead of using ``[1e-3, 10 M]`` and the mean rule.
Two reference variants are added in the fixed-n part only, as consistency checks:
``pr341_mean`` (PR #341 with its default ``scale_update="mean"``, must equal ``devel``) and
``numerical`` (this repository's exact discrete M-step, must equal ``pr341``).

Parts
-----
- ``fixed``: the datasets of experiments/mstep (70 synthetic + 52 realistic), ``EventModel`` with the true number
  of events and the true law, started at the true and at the default parameters.
- ``matrix``: Appendix-3 protocol on the 52 realistic datasets (simulations of the duration-weights benchmark, amplitudes
  2e-8 and 5e-8): ``CumulativeMethod`` for each of the 9 fitted laws, TPR and PPV from the
  topography classification, as in ``docs/source/TPRPPV/PS_distributions_server.py``.
- ``cost``: a few datasets fitted one at a time (no CPU contention) to time the pieces.

Each variant runs in worker processes that import the ``hmp`` of its own code base. The cost
counters (EM fits and iterations, pmf evaluations of the 1-D searches, time in the weights and
in the scale update) are collected by wrapping functions of the imported ``hmp``.

Usage (from the repository root)::

    python experiments/variants/run_variants.py fixed --workers 10
    python experiments/variants/run_variants.py matrix --workers 10
    python experiments/variants/run_variants.py cost
    python experiments/variants/run_variants.py matrix --quick   # ~1/100, a few minutes

Results: one CSV per task in ``experiments/variants/results/<part>/``; reruns skip done tasks.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one thread per worker process

import argparse
import random
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CODEBASES = {"ours": REPO, "pr341": REPO.parent / "hmp-pr341"}
RES = HERE / "results"
CACHE = HERE / "cache"
SIM_DIR = REPO / "experiments" / "estim_d_probs" / "simulated"

VARIANTS = {  # name -> (code base, model kwargs, search mode for the PR exact M-step)
    "devel": ("ours", {"time_mstep": "mean"}, None),
    "closed_form": ("ours", {"time_mstep": "closed_form"}, None),
    "pr341": ("pr341", {"scale_update": "exact"}, "plain"),
    "pr341_bounded": ("pr341", {"scale_update": "exact"}, "bounded"),
    # consistency checks (fixed part only)
    "numerical": ("ours", {"time_mstep": "numerical"}, None),
    "pr341_mean": ("pr341", {"scale_update": "mean"}, None),
}
MAIN_VARIANTS = ["devel", "closed_form", "pr341", "pr341_bounded"]
N_EVENTS = 3
SFREQ = 100
LAWS = {"Gamma 2": ("gamma", 2), "Gamma 3": ("gamma", 3), "Gamma 4": ("gamma", 4),
        "Weibull 1.5": ("weibull", 1.5), "Weibull 2": ("weibull", 2), "Weibull 3": ("weibull", 3),
        "Weibull 4": ("weibull", 4), "Lognormal 0.5": ("lognormal", 0.5),
        "Lognormal 0.8": ("lognormal", 0.8), "Wald 0.25": ("wald", 0.25),
        "Wald 0.5": ("wald", 0.5), "Wald 1": ("wald", 1.0)}
# --quick: about 1/100 of the benchmark (2 of 122 datasets; 8 of 1872 CumulativeMethod fits)
QUICK_KEYS = {"fixed": ["synthetic|Wald 1|3.0|0", "realistic|Weibull 2|5e-08|0"],
              "matrix": ["realistic|Weibull 2|5e-08|0"],
              "cost": ["realistic|Weibull 2|5e-08|0"]}
QUICK_TESTS = ["Weibull 2", "Wald 0.5"]
APPENDIX3_LAWS = ["Gamma 2", "Gamma 3", "Gamma 4", "Weibull 2", "Weibull 3", "Weibull 4",
                  "Wald 0.25", "Wald 0.5", "Wald 1"]

# ============================================================================ closed forms
def closed_form_scale(family, shape, weights):
    """Closed-form M-step from duration weights on d = 0, 1, ..., len(weights) - 1."""
    d = np.arange(len(weights), dtype=np.float64)
    keep = weights > 0
    w, d = np.asarray(weights, dtype=np.float64)[keep], d[keep]
    if w.sum() <= 0:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        if family == "gamma":
            return float(w @ d / w.sum() / shape)
        if family == "weibull":
            return float((w @ d**shape / w.sum()) ** (1 / shape))
        if family == "lognormal":
            return float(np.exp(w @ np.log(d) / w.sum()))
        if family == "wald":
            m, minv = w @ d / w.sum(), w @ (1 / d) / w.sum()
            return float((1 + np.sqrt(1 + 4 * m * minv / shape**2)) / (2 * minv))
    raise ValueError(family)


# ============================================================================ worker state
STATE = {"codebase": None, "mode": None, "family": None, "shape": None}
COUNT = {}


def reset_counters():
    COUNT.update(em_fits=0, em_iterations=0, pmf_evals=0, searches=0,
                 t_weights=0.0, t_scales=0.0)


def _timed(fn, key):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            COUNT[key] += time.perf_counter() - t0
    wrapper.__wrapped__ = fn
    return wrapper


def init_worker(codebase):
    """Import the hmp of ``codebase`` and install the cost counters."""
    root = str(CODEBASES[codebase])
    sys.path = [p for p in sys.path if Path(p or ".").resolve() not in
                {c.resolve() for c in CODEBASES.values()}]
    sys.path.insert(0, root)
    warnings.filterwarnings("ignore")
    import hmp
    assert Path(hmp.__file__).resolve().is_relative_to(Path(root).resolve()), hmp.__file__
    import mne
    mne.set_log_level("error")
    from hmp.estimators import em as em_mod
    from hmp.models import event as event_mod
    STATE["codebase"] = codebase
    reset_counters()

    original_em = em_mod.EMEstimator.em

    def counted_em(self, *args, **kwargs):
        out = original_em(self, *args, **kwargs)
        COUNT["em_fits"] += 1
        COUNT["em_iterations"] += int(out[-1])
        return out
    em_mod.EMEstimator.em = counted_em

    model = event_mod.EventModel
    if codebase == "ours":
        model.estim_duration_probs = _timed(model.estim_duration_probs, "t_weights")
        model.scale_parameters_from_durations = _timed(
            model.scale_parameters_from_durations, "t_scales")
        model.scale_parameters = _timed(model.scale_parameters, "t_scales")
        return

    model.stage_duration_histograms = staticmethod(
        _timed(model.stage_duration_histograms, "t_weights"))
    model.exact_scale_parameters = _timed(model.exact_scale_parameters, "t_scales")
    model.scale_parameters = _timed(model.scale_parameters, "t_scales")
    orig_hist, orig_mean = event_mod.scale_for_histogram, event_mod.scale_for_mean

    def counting(pmf_of_scale):
        def f(scale):
            COUNT["pmf_evals"] += 1
            return pmf_of_scale(scale)
        return f

    def bounds_around(theta, default):
        if np.isfinite(theta) and theta > 0:
            return (theta / 20.0, theta * 20.0)
        return default

    def scale_for_histogram(pmf_of_scale, histogram, scale_bounds, start=None):
        COUNT["searches"] += 1
        if STATE["mode"] == "bounded":
            theta = closed_form_scale(STATE["family"], STATE["shape"], histogram)
            scale_bounds = bounds_around(theta, scale_bounds)
            start = theta if np.isfinite(theta) else start
        return orig_hist(counting(pmf_of_scale), histogram, scale_bounds, start=start)

    def scale_for_mean(pmf_of_scale, target, scale_bounds):
        COUNT["searches"] += 1
        if STATE["mode"] == "bounded":
            scale_bounds = bounds_around(target / STATE["shape"], scale_bounds)
        return orig_mean(counting(pmf_of_scale), target, scale_bounds)

    event_mod.scale_for_histogram = scale_for_histogram
    event_mod.scale_for_mean = scale_for_mean


def make_dist(law):
    from hmp.distributions import Gamma, Lognormal, Wald, Weibull
    family, shape = LAWS[law]
    return {"gamma": Gamma, "weibull": Weibull, "lognormal": Lognormal, "wald": Wald}[family](shape)


def set_variant(variant, law):
    STATE["mode"] = VARIANTS[variant][2]
    STATE["family"], STATE["shape"] = LAWS[law]


# ============================================================================ data
def load_synthetic(key):
    import xarray as xr

    import hmp
    z = np.load(CACHE / f"{key}.npz")
    pattern = hmp.patterns.HalfSine(50)
    n = len(z["durations"])
    pdata = hmp.patterndata.PatternData(
        durations=xr.DataArray(z["durations"], dims="trial", coords={"trial": np.arange(n)}),
        starts=z["starts"], ends=z["ends"], sfreq=float(z["sfreq"]), pattern=pattern,
        template=pattern.template, cross_corr=z["cross_corr"])
    return dict(pdata=pdata, true_d=z["true_d"], true_cpars=z["true_cpars"],
                true_tpars=z["true_tpars"], epoch_data=None)


def load_realistic(law, amplitude, iteration, need_epochs=False):
    """Duration-weights benchmark simulation read with the current hmp, exactly as mstep_benchmark.realistic_dataset."""
    import hmp
    from hmp import simulations
    name, shape = law.split()
    stem = f"{name.lower()}{shape}_{amplitude}_{iteration}_100_raw"
    events = np.load(SIM_DIR / f"{stem}_generating_events.npy")
    resp_trigger = int(np.max(events[:, 2]))

    def keep_signal(data, montage, events, verbose, preprocessing_kwargs):
        return data, events

    epoch_data, _ = hmp.io.read_mne_raw(
        [str(SIM_DIR / f"{stem}.fif")], centering_id={"stimulus/0": 1},
        event_id={"response/0": resp_trigger}, events_provided=[events],
        montage=simulations.sim_info().get_montage(), preprocessing_fn=keep_signal,
        verbose=False, epoching_kwargs={"tmin": -0.2, "tmax": 5.0, "baseline": (None, 0)})
    base = hmp.basedata.default(epoch_data, n_comp=5, duration_id="response_time", verbose=False)
    pdata = hmp.patterndata.PatternData.from_basedata(base)
    model = hmp.models.EventModel(n_events=N_EVENTS, distribution=make_dist(law))
    true_d, true_tpars, true_cpars, _ = simulations.simulated_times_and_parameters(
        events, model, pdata)
    out = dict(pdata=pdata, true_d=np.asarray(true_d, dtype=int),
               true_cpars=np.asarray(true_cpars, dtype=float),
               true_tpars=np.asarray(true_tpars, dtype=float), epoch_data=None)
    if need_epochs:
        model.time_pars = np.array([out["true_tpars"]])
        model.channel_pars = np.array([out["true_cpars"]])
        _, true_estimates = model.transform(pdata)
        out["epoch_data"] = epoch_data
        out["true_topos"] = hmp.utils.event_channels(epoch_data, true_estimates, mean=True)
    return out


def parse_key(key):
    kind, law, amp, seed = key.split("|")
    return kind, law, amp, int(seed)


def load(key, need_epochs=False):
    kind, law, amp, seed = parse_key(key)
    if kind == "synthetic":
        return load_synthetic(key.replace("|", "_").replace(" ", ""))
    return load_realistic(law, amp, seed, need_epochs)


def data_fingerprint(pdata):
    cc = np.asarray(pdata.cross_corr, dtype=np.float64)
    return float(np.sum(cc**2)), float(np.sum(cc[: min(len(cc), 1000)]))


# ============================================================================ tasks
def fixed_task(key, variants):
    """EventModel with the true law and n, true and default starts, for some variants."""
    import hmp
    kind, law, amp, seed = parse_key(key)
    data = load(key)
    pdata = data["pdata"]
    ss, s1000 = data_fingerprint(pdata)
    rows = []
    for variant, start in product(variants, ("true", "default")):
        set_variant(variant, law)
        reset_counters()
        model = hmp.models.EventModel(n_events=N_EVENTS, distribution=make_dist(law),
                                      **VARIANTS[variant][1])
        kwargs = {}
        if start == "true":
            kwargs = dict(channel_pars=data["true_cpars"].copy(),
                          time_pars=data["true_tpars"].copy())
        t0 = time.perf_counter()
        model.fit(pdata, verbose=False, **kwargs)
        seconds = time.perf_counter() - t0
        traces = np.asarray(model.traces, dtype=float)
        traces = traces[np.isfinite(traces)]
        drops = np.diff(traces) / np.abs(traces[:-1])
        tpars = np.asarray(model.time_pars, dtype=float).reshape(N_EVENTS + 1, 2)
        cpars = np.asarray(model.channel_pars, dtype=float).reshape(N_EVENTS, -1)
        # boolean mask: in PR #341 (as in devel) subset_epochs=None raises, and a full-length
        # list of indices is mistaken for a mask (trial 0 dropped); both are fixed in this repository
        probs = model.estim_probs(pdata, cpars, tpars, np.ones(len(pdata.starts), bool))[1]
        expected_t = np.einsum("tse,s->te", probs, np.arange(probs.shape[1]))
        true_t = np.cumsum(data["true_d"][:, :-1], axis=1)
        row = dict(key=key, kind=kind, law=law, amplitude=amp, seed=seed, variant=variant,
                   start=start, loglik=float(np.ravel(model.lkhs)[0]), seconds=seconds,
                   n_iter=len(traces) - 1,
                   max_rel_drop=float(max(0.0, -drops.min())) if len(drops) else 0.0,
                   event_mae_ms=float(np.mean(np.abs(expected_t - true_t)) * 1000 / pdata.sfreq),
                   cc_sumsq=ss, cc_sum1000=s1000, **COUNT)
        for j in range(N_EVENTS + 1):
            row[f"scale_{j}"] = tpars[j, 1]
            row[f"true_scale_{j}"] = data["true_tpars"][j, 1]
        rows.append(row)
    return rows


def matrix_task(key, variant, tests=None):
    """Appendix-3 protocol for one dataset and one variant: 9 CumulativeMethod fits."""
    import hmp
    from hmp import simulations
    kind, law, amp, seed = parse_key(key)
    data = load(key, need_epochs=True)
    pdata = data["pdata"]
    ss, s1000 = data_fingerprint(pdata)
    rows = []
    for test in tests or APPENDIX3_LAWS:
        set_variant(variant, test)
        reset_counters()
        row = dict(key=key, gen=law, amplitude=amp, seed=seed, test=test, variant=variant,
                   mean_rt_ms=float(data["true_d"].sum(axis=1).mean() * 1000 / SFREQ),
                   cc_sumsq=ss, cc_sum1000=s1000, status="ok")
        t0 = time.perf_counter()
        try:
            cm = hmp.models.CumulativeMethod(distribution=make_dist(test), **VARIANTS[variant][1])
            lkh, estimates = cm.fit_transform(pdata, verbose=False)
        except Exception as err:
            row.update(status=f"error: {err!r}"[:200], seconds=time.perf_counter() - t0, **COUNT)
            rows.append(row)
            continue
        row.update(seconds=time.perf_counter() - t0, **COUNT)
        if not cm._fitted:
            row["status"] = "not fitted"
            rows.append(row)
            continue
        test_topos = hmp.utils.event_channels(data["epoch_data"], estimates, mean=True)
        # squeeze only the group dimension: the plain .squeeze() of the server script also drops
        # the event dimension when a single event is found, and classification_true then fails
        _, correct = simulations.classification_true(topo_matrix(data["true_topos"]),
                                                     topo_matrix(test_topos))
        n_found, n_hit = int(cm.submodels[-1].n_events), len(correct)
        row.update(test_n_events=n_found, n_hit=n_hit, TPR=n_hit / N_EVENTS, PPV=n_hit / n_found,
                   loglikelihood=float(np.ravel(lkh)[0]))
        rows.append(row)
    return rows


def topo_matrix(topos):
    """(event, channel) topographies from event_channels(..., mean=True)."""
    if "group" in topos.dims:
        topos = topos.squeeze("group", drop=True)
    return topos.transpose("event", "channel")


def run_task(part, key, variants, res_dir=None, tests=None):
    out = Path(res_dir or RES) / part / f"{key.replace('|', '_').replace(' ', '')}__{'+'.join(variants)}.csv"
    if out.exists():
        return out.name, "cached", 0.0
    t0 = time.perf_counter()
    try:
        if part in ("fixed", "cost"):
            rows = fixed_task(key, variants)
        else:
            rows = matrix_task(key, variants[0], tests)
    except Exception:
        return out.name, "FAILED " + traceback.format_exc(limit=4), time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out.name, "ok", time.perf_counter() - t0


# ============================================================================ main (ours only)
def dataset_keys():
    """Datasets of experiments/mstep; builds the synthetic cache with this repository's hmp."""
    sys.path.insert(0, str(REPO))
    import importlib.util
    spec = importlib.util.spec_from_file_location("bench", REPO / "experiments" / "mstep" /
                                                  "mstep_benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    CACHE.mkdir(parents=True, exist_ok=True)
    keys = []
    for kind, law, amp, seed in bench.build_grid():
        name = bench.dataset_key(kind, law, amp, seed)
        if (bench.RES_DIR / "rows" / f"{name}.skip").exists():
            continue
        keys.append(f"{kind}|{law}|{amp}|{seed}")
        if kind == "synthetic" and not (CACHE / f"{name}.npz").exists():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                d = bench.synthetic_dataset(law, amp, seed)
            p = d["pdata"]
            np.savez(CACHE / f"{name}.npz", durations=p.durations.values, starts=p.starts,
                     ends=p.ends, cross_corr=p.cross_corr, sfreq=p.sfreq, true_d=d["true_d"],
                     true_cpars=d["true_cpars"], true_tpars=d["true_tpars"])
    return keys


def schedule(part, keys, args):
    tasks = []
    if part == "fixed":
        for key in keys:
            tasks.append(("ours", key, ["devel", "closed_form", "numerical"]))
            tasks.append(("pr341", key, ["pr341", "pr341_bounded", "pr341_mean"]))
    elif part == "matrix":
        keys = [k for k in keys if k.startswith("realistic")]
        tasks = [(VARIANTS[v][0], k, [v]) for k in keys for v in MAIN_VARIANTS]
    elif part == "cost":
        rng = random.Random(0)
        realistic = [k for k in keys if k.startswith("realistic")]
        keys = rng.sample(realistic, min(args.n_cost, len(realistic)))
        tasks = [(VARIANTS[v][0], k, [v]) for k in keys for v in MAIN_VARIANTS]
    random.Random(1).shuffle(tasks)  # interleave variants so that CPU load is shared fairly
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split(chr(10) * 2)[0])
    parser.add_argument("part", choices=["fixed", "matrix", "cost"])
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    parser.add_argument("--n-cost", type=int, default=6)
    parser.add_argument("--quick", action="store_true",
                        help="about 1/100 of the benchmark, results in results_quick/")
    args = parser.parse_args()
    assert CODEBASES["pr341"].exists(), f"clone PR #341 into {CODEBASES['pr341']}"
    keys, res_dir, tests = dataset_keys(), RES, None
    if args.quick:
        keys = [k for k in keys if k in QUICK_KEYS[args.part]]
        res_dir, tests, args.n_cost = HERE / "results_quick", QUICK_TESTS, 1
    tasks = schedule(args.part, keys, args)[: args.limit]
    workers = {"ours": 1, "pr341": 1} if args.part == "cost" else \
        {"ours": max(1, args.workers // 2), "pr341": max(1, args.workers - args.workers // 2)}
    pools = {cb: ProcessPoolExecutor(n, initializer=init_worker, initargs=(cb,))
             for cb, n in workers.items()}
    if args.part == "cost":  # one code base at a time, no contention at all
        order = [t for cb in ("ours", "pr341") for t in tasks if t[0] == cb]
        results = [pools[cb].submit(run_task, "cost", k, v, str(res_dir)).result()
                   for cb, k, v in order]
        for name, status, sec in results:
            print(f"{name} {status} ({sec:.0f} s)", flush=True)
    else:
        futures = [pools[cb].submit(run_task, args.part, k, v, str(res_dir), tests)
                   for cb, k, v in tasks]
        t0 = time.perf_counter()
        for n, fut in enumerate(as_completed(futures), 1):
            name, status, sec = fut.result()
            print(f"[{n}/{len(futures)}] {name} {status} ({sec:.0f} s, "
                  f"total {time.perf_counter() - t0:.0f} s)", flush=True)
    for pool in pools.values():
        pool.shutdown()


if __name__ == "__main__":
    main()
