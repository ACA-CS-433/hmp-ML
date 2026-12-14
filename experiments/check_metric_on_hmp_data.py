"""
Display the hallucination metric event by event on the test datasets/tests/test_fixed.py.
Usage (from the REPOSITORY ROOT, as in try_tpr_ppv_on_hmp_data.py): python experiments/check_metric_on_hmp_data.py
For each event: diff_median (probability update due to electrodes),
diff_median_ref (median of the other events), threshold, and whether the event is flagged.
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
from hmp.evaluation.metrics import event_update, update_summary, flag_hallucinations

event_b, event_a, epoch_data, positions, sfreq, n_events = init_data()
hmp_data = hmp.basedata.default(epoch_data, n_comp=3, center=True, duration_id="response_time")

for name, subject in [("b (no noise)", "b"), ("a (noisy)", "a")]:
    pdata = PatternData.from_basedata(hmp_data.select_coord(subject, "subject"))
    model = EventModel(n_events=n_events)
    model.fit_transform(pdata)
    flags = flag_hallucinations(update_summary(event_update(model, pdata)))
    flags["threshold"] = np.fmax(0.25 * flags["diff_median_ref"], 0.002)
    cols = ["event", "diff_median", "diff_median_ref", "threshold", "hallucinated"]
    print(f"\nRESULT dataset {name}")
    print(flags[cols].round(4).to_string(index=False))
