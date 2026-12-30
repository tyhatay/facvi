"""Median first-response time by distance to the nearest mapped fire station, both countries."""
import numpy as np, pandas as pd
exec(open(__file__.replace("22_station_distance", "21_open_data_index"), encoding="utf-8").read().split("R = {}\n")[0])
BANDS = [0, 5, 10, 15, 25, 50, 1e9]
LAB = ["<5", "5-10", "10-15", "15-25", "25-50", ">50"]
Vt, _, ct = turkey()
pv = np.load(OUT / "portugal_variables.npz")
cp = pd.read_csv(OUT / "portugal_response_cells.csv", index_col=0)
for name, d, cell in (("Turkiye", Vt["N4"], ct), ("Portugal", pv["N4"], cp)):
    b = pd.cut(d / 1000, BANDS, labels=LAB, right=False)
    c = cell[cell["count"] >= 2]
    t = c["median"].groupby(b[c.index.values.astype(int)], observed=False).agg(["median", "size"])
    share = pd.Series(b).value_counts(normalize=True).reindex(LAB) * 100
    print(name, "| median distance of forest cells %.1f km" % (np.median(d) / 1000))
    print(pd.DataFrame({"response_min": t["median"], "validation_cells": t["size"], "forest_share_pct": share.round(1)}))
