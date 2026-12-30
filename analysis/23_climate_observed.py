"""
Observed climate for 2001-2023 from the WorldClim historical monthly series
(CRU-TS 4.09, bias-corrected with WorldClim 2.1). Cuts the Turkey window out of
the zip archives, checks the values and writes monthly arrays.

Run from the repository root:  python -I -X utf8 analysis/23_climate_observed.py
"""
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.windows import Window, from_bounds

ROOT = Path.cwd()
ZIPS = ROOT / "data" / "climate_hist_download"
WC = ROOT / "data" / "worldclim"
YEARS = list(range(2001, 2024))

with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as b:
    T, shape = b.transform, b.shape
    win = from_bounds(25.0, 35.0, 46.0, 43.0, T).round_offsets().round_lengths()
    wT = b.window_transform(win)

data = {}
for var in ("tmin", "tmax", "prec"):
    cube = np.full((len(YEARS), 12, int(win.height), int(win.width)), np.nan, dtype="float32")
    for decade in ("2000-2009", "2010-2019", "2020-2024"):
        with zipfile.ZipFile(ZIPS / f"wc2.1_cruts4.09_2.5m_{var}_{decade}.zip") as z:
            names = set(z.namelist())
            for i, year in enumerate(YEARS):
                for m in range(1, 13):
                    name = f"wc2.1_cruts4.09_2.5m_{var}_{year}-{m:02d}.tif"
                    if name not in names:
                        continue
                    with MemoryFile(z.read(name)) as mem, mem.open() as src:
                        assert src.shape == shape and src.transform.almost_equals(T), name
                        a = src.read(1, window=win).astype("float32")
                        if src.nodata is not None:
                            a[a == src.nodata] = np.nan
                    a[np.abs(a) > 1e5] = np.nan
                    cube[i, m - 1] = a
        print(var, decade, "read", flush=True)
    land = np.isfinite(cube).any(axis=(0, 1))
    assert np.isfinite(cube[:, :, land]).all(), f"missing months in {var}"
    data[var] = cube

np.savez_compressed(WC / "observed_monthly_turkey_2001_2023.npz", years=np.array(YEARS),
                    transform=np.array(wT[:6]), row_off=int(win.row_off), col_off=int(win.col_off), **data)

# ── checks on the values, not on the file names ──
tn, tx, pr = (data[k] for k in ("tmin", "tmax", "prec"))
land = np.isfinite(tn[0, 0]) & np.isfinite(tx[0, 0]) & np.isfinite(pr[0, 0])
cm = lambda c: c.mean(axis=0)[:, land]  # monthly climatology on land, (12, cells)
TN, TX, PR = cm(tn), cm(tx), cm(pr)
print("land pixels", int(land.sum()))
for label, a in (("tmin", TN), ("tmax", TX), ("prec", PR)):
    print(f"{label} monthly window mean:", np.round(a.mean(axis=1), 1).tolist())
print("share of pixel-months with tmax < tmin:", float((tx[:, :, land] < tn[:, :, land]).mean()))
print("min precipitation:", float(np.nanmin(pr)))
base = {}
with np.errstate(invalid="ignore"):
    for n in (1, 5, 11, 13, 18, 19):
        with rasterio.open(WC / "baseline" / f"wc2.1_2.5m_bio{n}.tif") as src:
            base[n] = src.read(1, window=win)[land].astype(float)
TM = (TN + TX) / 2
q = lambda a: np.stack([a[[(s + k) % 12 for k in range(3)]].sum(axis=0) for s in range(12)])
tq, pq = q(TM) / 3, q(PR)
pick = lambda a, k: np.take_along_axis(a, k[None, :], axis=0)[0]
obs = {1: TM.mean(axis=0), 5: TX.max(axis=0), 11: tq.min(axis=0), 13: PR.max(axis=0),
       18: pick(pq, tq.argmax(axis=0)), 19: pick(pq, tq.argmin(axis=0))}
ok = np.all([np.abs(base[n]) < 1e5 for n in base], axis=0)
for n in obs:
    d = obs[n][ok] - base[n][ok]
    print(f"bio{n:<3d} 1970-2000 {base[n][ok].mean():8.2f}   2001-2023 {obs[n][ok].mean():8.2f}   "
          f"change {d.mean():+6.2f}   r={np.corrcoef(obs[n][ok], base[n][ok])[0, 1]:.3f}")

# ── bioclimatic grids of the observed period, same window as above ──
full = {k: data[k].mean(axis=0) for k in data}  # (12, rows, cols)
tm = (full["tmin"] + full["tmax"]) / 2
tq2, pq2 = q(tm) / 3, q(full["prec"])
at = lambda a, k: np.take_along_axis(a, k[None], axis=0)[0]
sea = ~np.isfinite(tm).all(axis=0)
warm, cold = np.where(sea, 0, np.argmax(np.nan_to_num(tq2, nan=-1e9), axis=0)), \
    np.where(sea, 0, np.argmin(np.nan_to_num(tq2, nan=1e9), axis=0))
grids = {"bio1": tm.mean(axis=0), "bio5": full["tmax"].max(axis=0), "bio11": tq2.min(axis=0),
         "bio13": full["prec"].max(axis=0), "bio18": at(pq2, warm), "bio19": at(pq2, cold)}
for g in grids.values():
    g[sea] = np.nan
np.savez_compressed(WC / "observed_bio_turkey_2001_2023.npz", row_off=int(win.row_off), col_off=int(win.col_off),
                    **grids)
print("bio grids written")
