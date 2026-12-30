"""Snow-cover and summer-climate exposure of forest in Sweden, Finland and Portugal,
with the method used for Turkiye. Exploratory; not part of the manuscript. Run from the project root.
Argument 'night' fills only polar-night gaps (first run); 'all' also fills cloud and fill codes (250, 253, 255)."""
import glob
import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from pyhdf.SD import SD, SDC
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from scipy.ndimage import binary_dilation
from shapely.geometry import box
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

OUT = Path("outputs/other_countries")
OUT.mkdir(parents=True, exist_ok=True)
TAG = sys.argv[1] if len(sys.argv) > 1 else "all"
GAPS = [211] if TAG == "night" else [211, 250, 253, 255]
WC = Path("data/worldclim")
RES = 3 / 333
MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]
SCEN = {"SSP2-4.5 2041-2060": ("ssp245_50", "ssp245", "2041-2060"),
        "SSP5-8.5 2081-2100": ("ssp585_90", "ssp585", "2081-2100")}
BIOS = (1, 5, 11, 18, 19)
F_PRESENT = (2012 - 1985) / (2050.5 - 1985)
world = gpd.read_file(os.environ.get("COUNTRIES_SHP", "data/naturalearth/ne_10m_admin_0_countries.shp"))


def mosaic(files, lon0, lat1, width, height):
    """tree cover on a common 0.009 degree grid (lon0 = west edge, lat1 = north edge)"""
    m = np.zeros((height, width), np.uint8)
    for f in files:
        with rasterio.open(f) as s:
            a = s.read(1, out_shape=(333, 333), resampling=Resampling.mode)
            if "ESA_WorldCover" in f:
                a = (a == 10).astype(np.uint8)
            col, row = int(round((s.bounds.left - lon0) / RES)), int(round((lat1 - s.bounds.top) / RES))
        m[row:row + 333, col:col + 333] = np.maximum(m[row:row + 333, col:col + 333], a)
    yy, xx = np.mgrid[-3:4, -3:4]
    return binary_dilation(m.astype(bool), structure=(xx ** 2 + yy ** 2) <= 9)


def forest_cells(poly, files, lon0, lat1, width, height):
    """1 km cells (EPSG:3035) of a country that are tree cover or within three mask pixels of it"""
    p = gpd.GeoSeries([poly], crs=4326).to_crs(3035).iloc[0]
    x0, y0, x1, y1 = (np.floor(v / 1000) * 1000 for v in p.bounds)
    shape = (int((y1 - y0) / 1000) + 2, int((x1 - x0) / 1000) + 2)
    tr = rasterio.transform.from_origin(x0, y1 + 1000, 1000, 1000)
    inside = rasterize([(p, 1)], out_shape=shape, transform=tr)
    r, c = np.nonzero(inside)
    x, y = x0 + c * 1000 + 500, y1 + 1000 - r * 1000 - 500
    lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform(x, y)
    m = mosaic(files, lon0, lat1, width, height)
    mc = ((lon - lon0) / RES).astype(int)
    mr = ((lat1 - lat) / RES).astype(int)
    ok = (mc >= 0) & (mc < width) & (mr >= 0) & (mr < height)
    ok[ok] = m[mr[ok], mc[ok]]
    return lon[ok], lat[ok], x[ok], y[ok]


def snow_days(lon, lat):
    cols = np.clip(((lon + 180) / 0.05).astype(int), 0, 7199)
    rows = np.clip(((90 - lat) / 0.05).astype(int), 0, 3599)
    total, years = np.zeros(len(lon)), np.zeros(len(lon))
    filled = seen = 0
    mdays = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    for year in range(2001, 2024):
        months, raw = [], []
        for mo in range(1, 13):
            f = Path(f"data/modis_cache/MOD10CM_{year}_{mo:02d}.hdf")
            if not f.exists():
                continue
            raw.append(SD(str(f), SDC.READ).select("Snow_Cover_Monthly_CMG").get()[rows, cols])
            months.append(mo)
        raw = np.stack(raw)
        val = np.where(raw <= 100, raw, np.nan).astype(np.float32)
        night = np.isin(raw, GAPS)
        k = len(months)
        prev, nxt = np.full_like(val, np.nan), np.full_like(val, np.nan)
        for step in range(1, 5):
            for arr, sign in ((prev, -1), (nxt, 1)):
                cand = np.roll(val, -sign * step, axis=0)
                use = np.isnan(arr)
                arr[use] = cand[use]
        val[night] = ((prev + nxt) / 2)[night]
        filled += night.sum()
        seen += night.size
        days = np.array([29 if (m == 2 and year % 4 == 0) else mdays[m - 1] for m in months], np.float32)
        annual = (val * days[:, None] / 100).sum(axis=0) * 12 / k  # NaN if any month is still missing
        good = np.isfinite(annual)
        total[good] += annual[good]
        years[good] += 1
    out = np.where(years >= 15, total / np.maximum(years, 1), np.nan)
    return out, float(filled / seen)


def take(path, band, rows, cols):
    with rasterio.open(path) as s:
        a = s.read(band)[rows, cols].astype(float)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
    a[np.abs(a) > 1e6] = np.nan
    return a


def make():
    return HistGradientBoostingRegressor(monotonic_cst=[-1, -1, 1], max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=31, min_samples_leaf=200, random_state=42)


def run(name, lon, lat, x, y):
    snow, night_share = snow_days(lon, lat)
    with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as s:
        rows, cols = (np.asarray(v) for v in rasterio.transform.rowcol(s.transform, lon, lat))
    base = {b: take(WC / "baseline" / f"wc2.1_2.5m_bio{b}.tif", 1, rows, cols) for b in BIOS}
    fut = {lab: {m: {b: take(WC / d / f"wc2.1_2.5m_bioc_{m}_{ssp}_{per}.tif", b, rows, cols) for b in BIOS}
                 for m in MODELS} for lab, (d, ssp, per) in SCEN.items()}
    near = {b: np.nanmean([fut["SSP2-4.5 2041-2060"][m][b] for m in MODELS], axis=0) for b in BIOS}
    pres = {b: base[b] + F_PRESENT * (near[b] - base[b]) for b in BIOS}
    ok = np.isfinite(snow) & np.all([np.isfinite(pres[b]) for b in BIOS], axis=0)
    X = lambda d: np.column_stack([d[1][ok], d[11][ok], d[19][ok]])
    Xc, yc, latk = X(pres), snow[ok], lat[ok]
    block = (x[ok] // 100000).astype(int) * 1000 + (y[ok] // 100000).astype(int)
    pred = np.zeros_like(yc)
    for tr, te in GroupKFold(10).split(Xc, yc, block):
        pred[te] = make().fit(Xc[tr], yc[tr]).predict(Xc[te])
    r2 = 1 - np.sum((yc - pred) ** 2) / np.sum((yc - yc.mean()) ** 2)
    mae = np.mean(np.abs(yc - pred))
    south = latk < np.median(latk)
    halves = {}
    for lab, tr in (("train_south", south), ("train_north", ~south)):
        p = make().fit(Xc[tr], yc[tr]).predict(Xc[~tr])
        halves[lab] = {"r2": float(1 - np.sum((yc[~tr] - p) ** 2) / np.sum((yc[~tr] - yc[~tr].mean()) ** 2)),
                       "mae": float(np.mean(np.abs(yc[~tr] - p))), "bias": float(np.mean(p - yc[~tr]))}
    model = make().fit(Xc, yc)
    fitted = model.predict(Xc)
    res = {"cells": int(ok.sum()), "cells_dropped": int((~ok).sum()), "night_filled_share": night_share,
           "cv_r2": float(r2), "cv_mae": float(mae), "passes": bool(r2 >= 0.70 and mae <= 15), "halves": halves,
           "today": {"mean": float(yc.mean()), "over90": int((yc >= 90).sum()), "over150": int((yc >= 150).sum()),
                     "tmax": float(pres[5][ok].mean()), "rain": float(pres[18][ok].mean())}}
    for lab in SCEN:
        per = []
        for m in MODELS:
            Xf = X(fut[lab][m])
            Xf = np.where(np.isfinite(Xf), Xf, Xc)
            per.append(np.clip(yc + model.predict(Xf) - fitted, 0, 366))
        per = np.stack(per)
        mean = per.mean(axis=0)
        warm = np.nanmean([fut[lab][m][1][ok] for m in MODELS], axis=0)
        dt = [float(np.nanmean(fut[lab][m][5][ok] - pres[5][ok])) for m in MODELS]
        dr = [float(100 * np.nanmean(fut[lab][m][18][ok] - pres[18][ok]) / np.nanmean(pres[18][ok])) for m in MODELS]
        res[lab] = {"mean": float(mean.mean()), "over90": int((mean >= 90).sum()), "over150": int((mean >= 150).sum()),
                    "over90_gcm": [int((p >= 90).sum()) for p in per],
                    "beyond_range": float((warm > Xc[:, 0].max()).mean()),
                    "dtmax": [float(np.mean(dt)), min(dt), max(dt)], "drain_pct": [float(np.mean(dr)), min(dr), max(dr)]}
    np.savez_compressed(OUT / f"{name}_{TAG}.npz", lon=lon[ok], lat=lat[ok], snow=yc,
                        snow_245_50=np.clip(yc + model.predict(X(near)) - fitted, 0, 366))
    print(name, json.dumps(res, indent=1), flush=True)
    return res


R = {}
nordic = sorted(glob.glob("data/nordic_inputs/worldcover/forest_*.tif"))
for country in ("Sweden", "Finland"):
    poly = world[world.ADMIN == country].geometry.union_all()
    R[country] = run(country, *forest_cells(poly, nordic, 9.0, 72.0, 8 * 333, 6 * 333))
if TAG == "night":
    pt = world[world.ADMIN == "Portugal"].geometry.union_all().intersection(box(-10, 36.8, -6, 42.3))
    files = sorted(glob.glob("data/portugal_inputs/worldcover/*.tif"))
    R["Portugal"] = run("Portugal", *forest_cells(pt, files, -12.0, 45.0, 2 * 333, 3 * 333))
json.dump(R, open(OUT / f"results_{TAG}.json", "w"), indent=1)
