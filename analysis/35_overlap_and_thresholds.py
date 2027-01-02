"""
Two checks on the evaluation against response times.
1. Forest with a long snow season (at least 90 snow-covered days) against other forest; the index is not used.
2. Late shares at 15, 20 and 30 min by constraint class, and the effect of keeping records without a burned area.
Run from the repository root:  python -I -X utf8 analysis/35_overlap_and_thresholds.py
"""
import json
import os
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from scipy.stats import spearmanr

ROOT = Path.cwd()
GDB = os.path.join(os.environ.get("FACVI_OGM_DIR", "data/ogm"), "YANGIN.gdb")

src16 = (ROOT / "analysis/16_access_index_v2.py").read_text(encoding="utf-8")
head = src16.split("# ── 2. spatial structure")[0].replace('wdf.to_csv(OUT / "weights.csv", index=False)', "")
ns = {"__file__": str(ROOT / "analysis/16_access_index_v2.py")}
exec(head, ns)
grid, cls, idx = ns["grid"], np.asarray(ns["cls"]), np.asarray(ns["idx_val"])

with rasterio.open(ROOT / "data/rasters/forest_mask_1km.tif") as s:
    c = grid.geometry.to_crs(s.crs).centroid
    forest = np.array([v[0] for v in s.sample(zip(c.x, c.y))]) == 1
long_snow = forest & (grid["snow_days_mean"].values >= 90)

cells = grid[["geometry"]].reset_index(drop=True)


def locate(points):
    m = gpd.sjoin(points[["response_min", "geometry"]].to_crs(grid.crs).reset_index(drop=True), cells,
                  how="inner", predicate="within")
    return m.rename(columns={"index_right": "i"})


def by_class(m, limit):
    return [round(float(100 * (m.response_min[cls[m.i.values] == k] > limit).mean()), 1) for k in range(1, 6)]


def rho(m):
    g = m.groupby("i").response_min.agg(["median", "size"])
    g = g[g["size"] >= 2]
    return round(float(spearmanr(idx[g.index], g["median"]).statistic), 3), int(len(g))


used = locate(gpd.read_file(ROOT / "data/fire_cache/ogm_response_time.gpkg", engine="pyogrio"))
R = {"long_snow_cells": int(long_snow.sum()), "long_snow_cells_in_classes_4_5": int((long_snow & (cls >= 4)).sum())}
for name, mask in (("long_snow_forest", long_snow), ("other_forest", forest & ~long_snow)):
    j = used[mask[used.i.values]]
    R[name] = {"fires": int(len(j)), "late": int((j.response_min > 20).sum()),
               "late_pct": round(float(100 * (j.response_min > 20).mean()), 3)}

# records of forest fires without a burned area, kept (same duplicate rule as analysis/28)
x = pyogrio.read_dataframe(GDB, layer="Yangin2022", columns=[
    "YANGIN_BASLAMA_TARIHI", "YANGIN_BASLAMA_SAATI", "YANGIN_TURU", "TOPLAM_YANAN_ALAN", "ILK_MUDAHALE_SURESI", "ID"])
x["yil"] = pd.to_datetime(x.YANGIN_BASLAMA_TARIHI, errors="coerce", utc=True).dt.year
x = x[x.yil.between(2015, 2022) & x.geometry.notna() & (x.YANGIN_TURU == "0")].copy()
x["response_min"] = pd.to_numeric(x.ILK_MUDAHALE_SURESI, errors="coerce")
x["info"] = 4 * x.response_min.between(1, 480) + 2 * x.TOPLAM_YANAN_ALAN.notna() + x.ID.notna()
x["px"], x["py"] = x.geometry.x.round(5), x.geometry.y.round(5)
x = x.sort_values("info", ascending=False, kind="stable").drop_duplicates(
    ["px", "py", "YANGIN_BASLAMA_TARIHI", "YANGIN_BASLAMA_SAATI"])
kept = locate(x[x.response_min.between(1, 480)])

for name, m in (("used", used), ("with_records_without_area", kept)):
    r, n = rho(m)
    R[name] = {"fires": int(len(m)), "cells": n, "rho": r, "late_by_class": {str(t): by_class(m, t) for t in (15, 20, 30)}}

out = ROOT / "outputs" / "checks" / "overlap_thresholds.json"
out.write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R))
