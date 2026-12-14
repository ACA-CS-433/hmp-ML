"""
Compare the two ghost criteria event by event (null event / Angéline's metric).
Usage (from experiments/): python compare_criteria.py [file.nc ...]
Without arguments, reads all .nc files in distribution_results*/ that contain ghost_null and ghost_metric
(produced by PS_distributions_server_flags.py). Writes criteria_agreement.csv.
"""
import glob
import sys

import numpy as np
import pandas as pd
import xarray as xr

files = sys.argv[1:] or sorted(glob.glob("distribution_results*/**/*.nc", recursive=True))
rows = []
for f in files:
    r = xr.open_dataset(f)
    if "ghost_null" not in r or "ghost_metric" not in r:
        print("Skipped (no per-event flags):", f)
        continue
    for j in range(r.sizes["all_combination"]):
        n_est = r.test_n_events.values[j]
        if not np.isfinite(n_est):
            continue
        n = min(int(n_est), r.sizes["est_event"])
        null = r.ghost_null.values[j, :n].astype(bool)
        metric = r.ghost_metric.values[j, :n].astype(bool)
        rows.append(dict(
            rows.append(dict(
            amplitude=r.attrs.get("amplitude"), mstep=r.attrs.get("mstep"), seed=r.attrs.get("seed"),
            gen=f"{r.gen_d.values[j]} {float(r.gen_shape.values[j]):g}",
            test=f"{r.test_d.values[j]} {float(r.test_shape.values[j]):g}",
            n_events=n, both=(null & metric).sum(), null_only=(null & ~metric).sum(),
            metric_only=(~null & metric).sum(), neither=(~null & ~metric).sum()))
if not rows:
    sys.exit("No files with per-event flags found.")
df = pd.DataFrame(rows)
df.to_csv("criteria_agreement.csv", index=False)

cols = ["n_events", "both", "null_only", "metric_only", "neither"]
for by in (["amplitude", "mstep"], ["amplitude", "mstep", "gen"]):
    total = df.groupby(by)[cols].sum()
    total["agreement"] = ((total.both + total.neither) / total.n_events).round(2)
    print(f"\n=== Event-by-event agreement, grouped by {' and '.join(by)} ===")
    print("both = flagged by both; null_only / metric_only = flagged by only one; neither = flagged by neither")
    print(total.to_string())
print("\nWritten: criteria_agreement.csv")
