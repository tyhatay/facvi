"""
When snow cover shrinks, is the released time frozen, soft (unfrozen and wet) or dry?
Run from the repository root:
  python -I -X utf8 analysis/31_soft_season.py validate   (observed data only)
  python -I -X utf8 analysis/31_soft_season.py project    (needs data/cmip6_monthly_download and data/cmip6_tmax_download)
Mean temperature is (minimum + maximum) / 2, present and future. "halfrange" rows keep the earlier shortcut
(future minimum plus half the present daily range) as a sensitivity. Projection values are in days.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyhdf.SD import SD, SDC
from pyproj import Transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path.cwd()
OUT = ROOT / "outputs" / "checks"
WC = ROOT / "data" / "worldclim"
FUT = ROOT / "data" / "cmip6_monthly_download"
FUT_TX = ROOT / "data" / "cmip6_tmax_download"
OUT3 = ROOT / "outputs" / "checks"
MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
STAGE = sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)

# ── grid, forest mask, access classes ───────────────────────────────────────
src16 = (ROOT / "analysis/16_access_index_v2.py").read_text(encoding="utf-8")
head = src16.split("# ── 2. spatial structure")[0].replace('wdf.to_csv(OUT / "weights.csv", index=False)', "")
ns = {"__file__": str(ROOT / "analysis/16_access_index_v2.py")}
exec(head, ns)
grid, cls = ns["grid"], np.asarray(ns["cls"])
metric = grid.geometry.to_crs("EPSG:32636").centroid
ll = metric.to_crs("EPSG:4326")
lon, lat = ll.x.values, ll.y.values
block = (metric.x.values // 100000).astype(int) * 10000 + (metric.y.values // 100000).astype(int)
with rasterio.open(ROOT / "data/rasters/forest_mask_1km.tif") as s:
    x, y_ = Transformer.from_crs("EPSG:4326", s.crs, always_xy=True).transform(lon, lat)
    forest = np.array([a[0] for a in s.sample(zip(x, y_))]) == 1

# ── observed monthly snow share (MOD10CM) ───────────────────────────────────
cr = ((90.0 - lat) / 0.05).astype(int)
cc = ((lon + 180.0) / 0.05).astype(int)
snow = np.full((23, 12, len(grid)), np.nan, dtype="float32")
for i, year in enumerate(range(2001, 2024)):
    for m in range(12):
        f = ROOT / "data" / "modis_cache" / f"MOD10CM_{year}_{m + 1:02d}.hdf"
        if not f.exists():
            continue
        h = SD(str(f), SDC.READ)
        a = h.select("Snow_Cover_Monthly_CMG")[:][cr, cc].astype("float32")
        h.end()
        a[a > 100] = np.nan
        snow[i, m] = a / 100.0

# ── observed monthly climate ────────────────────────────────────────────────
z = np.load(WC / "observed_monthly_turkey_2001_2023.npz")
with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as s:
    T = s.transform
rows, cols = (np.asarray(v) for v in rasterio.transform.rowcol(T, lon, lat))
wr, wc_ = rows - int(z["row_off"]), cols - int(z["col_off"])
obs = {v: z[v][:, :, wr, wc_].astype("float32") for v in ("tmin", "tmax", "prec")}
ok = np.isfinite(obs["tmin"]).all(axis=(0, 1)) & np.isfinite(obs["prec"]).all(axis=(0, 1))
print("cells with climate", int(ok.sum()), flush=True)


def clim(a, years=slice(None)):
    with np.errstate(invalid="ignore"):
        return np.nanmean(a[years][:, :, ok], axis=0)          # (12, cells)


def snow_clim(years=slice(None)):
    return np.nan_to_num(clim(snow, years))                    # never-valid pixel-months = snow-free


def feats(tmin, prec):
    m = np.arange(12)[:, None]
    n = tmin.shape[1]
    parts = [tmin, np.roll(tmin, 1, axis=0), prec, np.roll(prec, 1, axis=0),
             np.repeat(np.sin(2 * np.pi * m / 12), n, axis=1), np.repeat(np.cos(2 * np.pi * m / 12), n, axis=1)]
    return np.column_stack([p.ravel() for p in parts]).astype("float32")


def make():
    return HistGradientBoostingRegressor(monotonic_cst=[-1, -1, 1, 1, 0, 0], max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=200, random_state=42)


TN, TX, PR, S = clim(obs["tmin"]), clim(obs["tmax"]), clim(obs["prec"]), snow_clim()
X, y = feats(TN, PR), S.ravel()
groups = np.tile(block[ok], 12)
R = {}

if STAGE == "validate":
    days = (S * DAYS[:, None]).sum(axis=0)
    ref = grid["snow_days_mean"].values[ok]
    R["annual_days_check"] = {"mean_monthly_sum": round(float(days.mean()), 2), "mean_paper": round(float(np.nanmean(ref)), 2),
                              "corr": round(float(np.corrcoef(days, ref)[0, 1]), 4)}
    pred = np.zeros_like(y)
    for tr, te in GroupKFold(10).split(X, y, groups):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
        print("fold done", flush=True)
    R["cv"] = {"r2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)), "mae": float(np.abs(y - pred).mean())}
    early, late = slice(0, 12), slice(12, 23)
    Xe = feats(clim(obs["tmin"], early), clim(obs["prec"], early))
    Xl = feats(clim(obs["tmin"], late), clim(obs["prec"], late))
    ye, yl = snow_clim(early).ravel(), snow_clim(late).ravel()
    model = make().fit(Xe, ye)
    est = np.clip(ye + model.predict(Xl) - model.predict(Xe), 0, 1)
    R["temporal"] = {"mae_model": float(np.abs(est - yl).mean()), "mae_no_change": float(np.abs(ye - yl).mean()),
                     "mean_obs_early": float(ye.mean()), "mean_obs_late": float(yl.mean()), "mean_model_late": float(est.mean())}
    (OUT / "soft_season_validation.json").write_text(json.dumps(R, indent=1), encoding="utf-8")

if STAGE == "project":
    def read_future(var, model):
        with rasterio.open((FUT_TX if var == "tmax" else FUT) / f"wc2.1_2.5m_{var}_{model}_ssp245_2041-2060.tif") as s:
            assert s.count == 12 and s.transform.almost_equals(T), (var, model)
            win = rasterio.windows.Window(int(z["col_off"]), int(z["row_off"]), z["tmin"].shape[3], z["tmin"].shape[2])
            a = s.read(window=win).astype("float32")
        return a[:, wr, wc_][:, ok]

    snow90 = grid["snow_days_mean"].values[ok] >= 90
    sets = {"forest_snow90": forest[ok] & snow90, "forest": forest[ok], "classes45": cls[ok] >= 4,
            "classes13": cls[ok] <= 3, "all": np.ones(int(ok.sum()), bool)}
    dtr = TX - TN
    fitted_model = make().fit(X, y)
    fitted = fitted_model.predict(X)

    def split(s, tmin, tmax, prec, frost, wet):
        tmean = (tmin + tmax) / 2
        frozen = tmin < frost
        humid = prec >= (2 * tmean if wet == "gaussen" else wet)
        free = 1 - s
        return {"snow": s, "frozen": free * frozen, "soft": free * (~frozen & humid), "dry": free * (~frozen & ~humid)}

    rows_out, parts = [], []
    for m in MODELS:
        tn, pr, tx = read_future("tmin", m), read_future("prec", m), read_future("tmax", m)
        assert np.isfinite(tn).all() and np.isfinite(pr).all() and np.isfinite(tx).all()
        sf = np.clip(S + (fitted_model.predict(feats(tn, pr)) - fitted).reshape(S.shape), 0, 1)
        for tmean_rule, tx_fut in (("tmax", tx), ("halfrange", tn + dtr)):
            for frost in (-2.0, 0.0, 2.0):
                for wet in ("gaussen", 50.0, 100.0):
                    now, fut = split(S, TN, TX, PR, frost, wet), split(sf, tn, tx_fut, pr, frost, wet)
                    gap = sum(fut[k] - now[k] for k in now)
                    assert np.nanmax(np.abs(gap)) < 1e-4          # the four states always add up to the month
                    for name, mask in sets.items():
                        row = {"tmean": tmean_rule, "model": m, "frost": frost, "wet": str(wet), "set": name, "cells": int(mask.sum())}
                        for k in now:
                            row[k + "_now"] = float((now[k][:, mask] * DAYS[:, None]).sum(axis=0).mean())
                            row[k + "_fut"] = float((fut[k][:, mask] * DAYS[:, None]).sum(axis=0).mean())
                        row["soft_by_month_now"] = [round(float(v), 4) for v in now["soft"][:, mask].mean(axis=1)]
                        row["soft_by_month_fut"] = [round(float(v), 4) for v in fut["soft"][:, mask].mean(axis=1)]
                        if frost == 0.0 and wet == "gaussen":
                            row["snow_by_month_now"] = [round(float(v), 4) for v in S[:, mask].mean(axis=1)]
                            row["snow_by_month_fut"] = [round(float(v), 4) for v in sf[:, mask].mean(axis=1)]
                        rows_out.append(row)
        # which part of the monthly change comes from less snow, which from the warmer and different weather
        sel = sets["forest_snow90"]
        base = split(S, TN, TX, PR, 0.0, "gaussen")["soft"]
        only_snow = split(sf, TN, TX, PR, 0.0, "gaussen")["soft"] - base
        only_climate = split(S, tn, tx, pr, 0.0, "gaussen")["soft"] - base
        total = split(sf, tn, tx, pr, 0.0, "gaussen")["soft"] - base
        for part, d in (("snow", only_snow), ("climate", only_climate), ("interaction", total - only_snow - only_climate), ("total", total)):
            parts.append({"model": m, "part": part, "by_month": [float(v) for v in d[:, sel].mean(axis=1) * DAYS]})
        print(m, "done", flush=True)
    t = pd.DataFrame(rows_out)
    t.to_csv(OUT3 / "soft_season_all.csv", index=False)
    P = pd.DataFrame(parts)
    R["decomposition"] = {part: [round(float(v), 2) for v in np.mean(np.vstack(g.by_month), axis=0)] for part, g in P.groupby("part")}
    half = t[(t.tmean == "halfrange") & (t.frost == 0.0) & (t.wet == "gaussen")]
    R["halfrange"] = {name: {k: round(float((g[k + "_fut"] - g[k + "_now"]).mean()), 2) for k in ("snow", "frozen", "soft", "dry")}
                      for name, g in half.groupby("set")}
    t = t[t.tmean == "tmax"]
    for name in sets:
        main = t[(t.set == name) & (t.frost == 0.0) & (t.wet == "gaussen")]
        R[name] = {}
        for k in ("snow", "frozen", "soft", "dry"):
            d = main[k + "_fut"] - main[k + "_now"]
            alld = t[t.set == name][k + "_fut"] - t[t.set == name][k + "_now"]
            R[name][k] = {"now": round(float(main[k + "_now"].mean()), 2), "change_mean": round(float(d.mean()), 2),
                          "change_by_model": [round(float(v), 2) for v in d],
                          "change_all_thresholds": [round(float(alld.min()), 2), round(float(alld.max()), 2)]}
    (OUT3 / "soft_season_projection.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))
