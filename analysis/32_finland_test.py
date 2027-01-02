"""
The monthly snow and ground-condition proxy of 31_soft_season.py applied to Finnish forest, as a test
against an independent soil-frost model (Lehtonen et al. 2019).
Run from the repository root:  python -I -X utf8 analysis/32_finland_test.py
"""
import glob
import json
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from cartopy.io import shapereader
from pyhdf.SD import SD, SDC
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.windows import Window, from_bounds
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path.cwd()
OUT = ROOT / "outputs" / "checks"
WC = ROOT / "data" / "worldclim"
ZIPS = ROOT / "data" / "climate_hist_download"
FUT = ROOT / "data" / "cmip6_monthly_download"
MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]
YEARS = list(range(2001, 2024))
OUT.mkdir(parents=True, exist_ok=True)
RES = 3 / 333                                     # forest mask pixel, degrees
GAPS = [211, 250, 253, 255]                       # polar night, cloud and fill codes

# ── Finnish forest cells (1 km, tree cover by majority, no buffer) ──────────
shp = shapereader.natural_earth(resolution="10m", category="cultural", name="admin_0_countries")
world = gpd.read_file(shp)
poly = gpd.GeoSeries([world[world.ADMIN == "Finland"].geometry.union_all()], crs=4326).to_crs(3035).iloc[0]
x0, y0, x1, y1 = (np.floor(v / 1000) * 1000 for v in poly.bounds)
shape = (int((y1 - y0) / 1000) + 2, int((x1 - x0) / 1000) + 2)
r, c = np.nonzero(rasterize([(poly, 1)], out_shape=shape,
                            transform=rasterio.transform.from_origin(x0, y1 + 1000, 1000, 1000)))
x, y = x0 + c * 1000 + 500, y1 + 1000 - r * 1000 - 500
lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(x, y)

LON0, LAT1, W, H = 9.0, 72.0, 8 * 333, 6 * 333
mask = np.zeros((H, W), np.uint8)
for f in sorted(glob.glob(str(ROOT / "data/nordic_inputs/worldcover/forest_*.tif"))):
    with rasterio.open(f) as s:
        a = s.read(1, out_shape=(333, 333), resampling=Resampling.mode)
        col, row = int(round((s.bounds.left - LON0) / RES)), int(round((LAT1 - s.bounds.top) / RES))
    mask[row:row + 333, col:col + 333] = np.maximum(mask[row:row + 333, col:col + 333], a)
mc, mr = ((lon - LON0) / RES).astype(int), ((LAT1 - lat) / RES).astype(int)
keep = (mc >= 0) & (mc < W) & (mr >= 0) & (mr < H)
keep[keep] = mask[mr[keep], mc[keep]] == 1
lon, lat, x, y = lon[keep], lat[keep], x[keep], y[keep]
print("forest cells", len(lon), flush=True)

# ── observed monthly climate ────────────────────────────────────────────────
with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as b:
    T, gshape = b.transform, b.shape
win = from_bounds(18.0, 59.0, 33.0, 71.0, T).round_offsets().round_lengths()
rows, cols = (np.asarray(v) for v in rasterio.transform.rowcol(T, lon, lat))
wr, wc_ = rows - int(win.row_off), cols - int(win.col_off)
obs = {}
for var in ("tmin", "tmax", "prec"):
    cube = np.full((len(YEARS), 12, len(lon)), np.nan, dtype="float32")
    for decade in ("2000-2009", "2010-2019", "2020-2024"):
        with zipfile.ZipFile(ZIPS / f"wc2.1_cruts4.09_2.5m_{var}_{decade}.zip") as z:
            names = set(z.namelist())
            for i, year in enumerate(YEARS):
                for m in range(1, 13):
                    name = f"wc2.1_cruts4.09_2.5m_{var}_{year}-{m:02d}.tif"
                    if name not in names:
                        continue
                    with MemoryFile(z.read(name)) as mem, mem.open() as src:
                        assert src.shape == gshape and src.transform.almost_equals(T), name
                        a = src.read(1, window=win).astype("float32")
                        if src.nodata is not None:
                            a[a == src.nodata] = np.nan
                    a[np.abs(a) > 1e5] = np.nan
                    cube[i, m - 1] = a[wr, wc_]
    obs[var] = cube
    print(var, "read", flush=True)

# ── observed monthly snow share (MOD10CM), gaps filled from neighbouring months ──
cr, cc = ((90.0 - lat) / 0.05).astype(int), ((lon + 180.0) / 0.05).astype(int)
raw = np.full((len(YEARS) * 12, len(lon)), 255, dtype="int16")
have = np.zeros(len(YEARS) * 12, bool)
for i, year in enumerate(YEARS):
    for m in range(12):
        f = ROOT / "data" / "modis_cache" / f"MOD10CM_{year}_{m + 1:02d}.hdf"
        if f.exists():
            h = SD(str(f), SDC.READ)
            raw[i * 12 + m] = h.select("Snow_Cover_Monthly_CMG")[:][cr, cc]
            h.end()
            have[i * 12 + m] = True
val = np.where(raw <= 100, raw / 100.0, np.nan).astype("float32")
prev, nxt = np.full_like(val, np.nan), np.full_like(val, np.nan)
for step in range(1, 5):
    for arr, sign in ((prev, -1), (nxt, 1)):
        cand = np.roll(val, -sign * step, axis=0)
        use = np.isnan(arr)
        arr[use] = cand[use]
gap = np.isin(raw, GAPS) & have[:, None]
filled_share = float(gap.mean())
val[gap] = ((prev + nxt) / 2)[gap]
val[~have] = np.nan
snow = val.reshape(len(YEARS), 12, len(lon))
del raw, val, prev, nxt, gap


def clim(a, years=slice(None)):
    with np.errstate(invalid="ignore"):
        return np.nanmean(a[years], axis=0)                     # (12, cells)


S, TN, TX, PR = clim(snow), clim(obs["tmin"]), clim(obs["tmax"]), clim(obs["prec"])
ok = np.isfinite(S).all(axis=0) & np.isfinite(TN).all(axis=0) & np.isfinite(PR).all(axis=0)
S, TN, TX, PR = S[:, ok], TN[:, ok], TX[:, ok], PR[:, ok]
block = (x[ok] // 100000).astype(int) * 10000 + (y[ok] // 100000).astype(int)
print("cells used", int(ok.sum()), "dropped", int((~ok).sum()), flush=True)


def feats(tmin, prec):
    m = np.arange(12)[:, None]
    n = tmin.shape[1]
    parts = [tmin, np.roll(tmin, 1, axis=0), prec, np.roll(prec, 1, axis=0),
             np.repeat(np.sin(2 * np.pi * m / 12), n, axis=1), np.repeat(np.cos(2 * np.pi * m / 12), n, axis=1)]
    return np.column_stack([p.ravel() for p in parts]).astype("float32")


def make():
    return HistGradientBoostingRegressor(monotonic_cst=[-1, -1, 1, 1, 0, 0], max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=200, random_state=42)


R = {"cells": int(ok.sum()), "cells_dropped": int((~ok).sum()), "gap_filled_share": filled_share}

# ── validation ──────────────────────────────────────────────────────────────
X, yy = feats(TN, PR), S.ravel()
groups = np.tile(block, 12)
pred = np.zeros_like(yy)
for tr, te in GroupKFold(10).split(X, yy, groups):
    pred[te] = make().fit(X[tr], yy[tr]).predict(X[te])
    print("fold done", flush=True)
R["cv"] = {"r2": float(1 - np.sum((yy - pred) ** 2) / np.sum((yy - yy.mean()) ** 2)),
           "mae": float(np.abs(yy - pred).mean())}
early, late = slice(0, 12), slice(12, 23)
part = lambda v, s: clim(v, s)[:, ok]
Xe, Xl = feats(part(obs["tmin"], early), part(obs["prec"], early)), feats(part(obs["tmin"], late), part(obs["prec"], late))
ye, yl = np.nan_to_num(part(snow, early)).ravel(), np.nan_to_num(part(snow, late)).ravel()
model = make().fit(Xe, ye)
est = np.clip(ye + model.predict(Xl) - model.predict(Xe), 0, 1)
R["temporal"] = {"mae_model": float(np.abs(est - yl).mean()), "mae_no_change": float(np.abs(ye - yl).mean())}

# ── projection ──────────────────────────────────────────────────────────────
dtr = TX - TN
fitted_model = make().fit(X, yy)
fitted = fitted_model.predict(X)


def read_future(var, gcm):
    with rasterio.open(FUT / f"wc2.1_2.5m_{var}_{gcm}_ssp245_2041-2060.tif") as s:
        assert s.count == 12 and s.transform.almost_equals(T), (var, gcm)
        a = s.read(window=Window(int(win.col_off), int(win.row_off), int(win.width), int(win.height))).astype("float32")
    return a[:, wr[ok], wc_[ok]]


def split(s, tmin, prec, frost):
    tmean = tmin + dtr / 2
    frozen = tmin < frost
    humid = prec >= 2 * tmean
    free = 1 - s
    return {"snow": s, "frozen": free * frozen, "soft": free * (~frozen & humid), "dry": free * (~frozen & ~humid)}


runs = {}
for gcm in MODELS:
    tn, pr = read_future("tmin", gcm), read_future("prec", gcm)
    assert np.isfinite(tn).all() and np.isfinite(pr).all()
    sf = np.clip(S + (fitted_model.predict(feats(tn, pr)) - fitted).reshape(S.shape), 0, 1)
    runs[gcm] = (sf, tn, pr)
    print(gcm, "done", flush=True)

for frost in (-2.0, 0.0, 2.0):
    now = split(S, TN, PR, frost)
    out = {k: [] for k in ("protected", "snow", "frozen", "soft", "dry", "soft_mar_apr", "soft_nov")}
    for gcm in MODELS:
        fut = split(runs[gcm][0], runs[gcm][1], runs[gcm][2], frost)
        d = {k: (fut[k] - now[k]).mean(axis=1) for k in now}     # by month
        for k in ("snow", "frozen", "soft", "dry"):
            out[k].append(float(d[k].sum()))
        out["protected"].append(float(d["snow"].sum() + d["frozen"].sum()))
        out["soft_mar_apr"].append(float(d["soft"][2] + d["soft"][3]))
        out["soft_nov"].append(float(d["soft"][10]))
    R[f"frost_{frost:+.0f}"] = {k: {"mean": round(float(np.mean(v)), 3), "by_model": [round(q, 3) for q in v]}
                                for k, v in out.items()}
    R[f"frost_{frost:+.0f}"]["protected_now"] = round(float((now["snow"] + now["frozen"]).sum(axis=0).mean()), 3)

main = R["frost_+0"]["protected"]
R["criteria"] = {"1_magnitude_0.5_to_1.5_months": bool(-1.5 <= main["mean"] <= -0.5),
                 "2_all_models_decrease": bool(all(v < 0 for v in main["by_model"])),
                 "3_model_valid": bool(R["cv"]["r2"] >= 0.70 and R["temporal"]["mae_model"] < R["temporal"]["mae_no_change"])}
R["passes"] = all(R["criteria"].values())
(OUT / "finland_test.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))
