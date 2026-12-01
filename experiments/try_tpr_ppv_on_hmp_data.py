"""Try tpr_ppv on the datasets used in tests/test_fixed.py.
Run from the root of the repository: python experiments/try_tpr_ppv_on_hmp_data.py
"""
import sys
from pathlib import Path

import numpy as np

import hmp
from hmp import simulations
from hmp.models import EventModel
from hmp.patterndata import PatternData

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from test_io import init_data
from tpr_ppv import tpr_ppv
from hallucination_metric import event_update, update_summary, flag_hallucinations

event_b, event_a, epoch_data, positions, sfreq, n_events = init_data()
hmp_data = hmp.basedata.default(epoch_data, n_comp=3, center=True, duration_id="response_time")

for name, subject, events in [("b (no noise)", "b", event_b), ("a (noisy)", "a", event_a)]:
    pdata = PatternData.from_basedata(hmp_data.select_coord(subject, "subject"))
    model = EventModel(n_events=n_events)

    # Ground truth: the model with the true parameters of the simulation
    _, true_pars, true_magnitudes, _ = simulations.simulated_times_and_parameters(events, model, pdata)
    model.time_pars = np.array([true_pars])
    model.channel_pars = np.array([true_magnitudes])
    _, true_estimates = model.transform(pdata)
    true_topos = hmp.utils.event_channels(epoch_data, true_estimates, mean=True)

    # Estimation
    _, estimates = model.fit_transform(pdata)
    test_topos = hmp.utils.event_channels(epoch_data, estimates, mean=True)
    true_t, test_t = true_topos.squeeze().T, test_topos.squeeze().T

    # Ghosts according to the hallucination metric (one bool per event, in time order)
    flags = flag_hallucinations(update_summary(event_update(model, pdata)))
    metric_ghosts = flags.sort_values("event").hallucinated.values

    for criterion, ghosts in [("null event", None), ("hallucination metric", metric_ghosts)]:
        tpr, ppv, n_duplicates, n_ghosts = tpr_ppv(true_t, test_t, ghosts=ghosts)
        print(f"RESULT dataset {name} [{criterion}]: TPR={tpr:.2f} PPV={ppv:.2f} "
              f"duplicates={n_duplicates} ghosts={n_ghosts}")