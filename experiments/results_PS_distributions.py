"""Tables and figure from the results of PS_distributions_server.py.
Usage (from experiments/): python results_PS_distributions.py [file.nc]
Without an argument, uses the most recent .nc file in distribution_results*/.
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import pandas as pd

files = sys.argv[1:] or glob.glob("distribution_results*/**/*.nc", recursive=True)
if not files:
    sys.exit("No .nc file found: run from experiments/ or give the path.")

frames = []
for f in files:
    ds = xr.open_dataset(f)
    d = ds[["tpr", "ppv", "n_duplicates", "n_ghosts", "test_n_events"]].to_dataframe().reset_index()
    d["mstep"] = ds.attrs.get("mstep")
    d["amplitude"] = ds.attrs.get("amplitude")
    d["seed"] = ds.attrs.get("seed")
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

df = r[["tpr", "ppv", "n_duplicates", "n_ghosts", "test_n_events"]].to_dataframe().reset_index()
for kind in ("gen", "test"):
    df[kind] = [f"{d} {s:g}" for d, s in zip(df[f"{kind}_d"], df[f"{kind}_shape"])]
order = list(dict.fromkeys(df["gen"]))  # order used in the script
cols = ["gen", "test", "criterion", "test_n_events", "tpr", "ppv", "n_duplicates", "n_ghosts"]
done = df.dropna(subset=["tpr"])
done[cols].to_csv("results.csv", index=False)
print(f"Combinations with scores: {done.all_combination.nunique()} / {df.all_combination.nunique()}")
missing = [g for g in order if g not in set(done.gen)]
print("Generating distributions without any score:", ", ".join(missing) or "none")


def pivot(data, value):
    table = data.pivot(index="gen", columns="test", values=value)
    return table.reindex(index=[g for g in order if g in table.index], columns=order)


panels = []
for criterion, data in done.groupby("criterion", sort=False):
    for value in ("tpr", "ppv", "n_duplicates", "n_ghosts"):
        table = pivot(data, value)
        print(f"\n=== {value} [{criterion}] (rows: generating distribution, columns: tested model) ===")
        print(table.round(2).to_string(na_rep="-"))
    panels.append((f"PPV [{criterion}]", pivot(data, "ppv")))

if not panels:
    sys.exit("No score in this file.")
fig, axes = plt.subplots(len(panels), 1, figsize=(9, 3.8 * len(panels)), squeeze=False,
                         layout="constrained")
for ax, (title, table) in zip(axes[:, 0], panels):
    image = ax.imshow(table.values.astype(float), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set(title=title, xlabel="tested model", ylabel="generating distribution")
    for (i, j), v in np.ndenumerate(table.values.astype(float)):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black")
    fig.colorbar(image, ax=ax)
fig.savefig("ppv.png", dpi=150)
print("\nWritten: results.csv and ppv.png")