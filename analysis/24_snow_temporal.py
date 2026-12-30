"""
Temporal check of the snow projection method: fit on 2001-2012, then predict
the change to 2013-2023 from the change in observed climate alone, using the
same delta form as the future projections.

Run from the repository root after analysis/23_climate_observed.py.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path.cwd()
C = pd.read_pickle(ROOT / "outputs/v2/cells.pkl")
spec = importlib.util.spec_from_file_location("m10", Path(__file__).with_name("10b_modis_snow.py"))
m10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m10)

lons, lats = C.lon.values, C.lat.values
yearly = {}
for year in range(2001, 2024):
    total, months = np.zeros(len(C)), 0
    for month in range(1, 13):
        f = m10.CACHE_DIR / f"MOD10CM_{year}_{month:02d}.hdf"
        if not f.exists():
            continue
        arr = m10.read_snow_cover_hdf(f)
        if arr is None:
            continue
        days = m10.MONTH_DAYS[month - 1] + int(month == 2 and year % 4 == 0)
        total += np.nan_to_num(m10.snow_to_grid_cells(arr, lons, lats)) * days / 100.0
        months += 1
    yearly[year] = total * 12.0 / months
    print(year, months, round(float(yearly[year].mean()), 1), flush=True)

obs = np.load(ROOT / "data/worldclim/observed_monthly_turkey_2001_2023.npz")
a, b, c, d, e, f_ = obs["transform"]
col = ((lons - c) // a).astype(int)
row = ((lats - f_) // e).astype(int)


def features(years):
    i = np.isin(obs["years"], years)
    tn, tx, pr = (obs[k][i].mean(axis=0)[:, row, col] for k in ("tmin", "tmax", "prec"))
    tm = (tn + tx) / 2
    q = lambda v: np.stack([v[[(s + k) % 12 for k in range(3)]].sum(axis=0) for s in range(12)])
    tq, pq = q(tm) / 3, q(pr)
    cold = tq.argmin(axis=0)
    return np.column_stack([tm.mean(axis=0), tq.min(axis=0), np.take_along_axis(pq, cold[None], axis=0)[0]])


early, late = list(range(2001, 2013)), list(range(2013, 2024))
Xe, Xl = features(early), features(late)
ye = np.mean([yearly[y] for y in early], axis=0)
yl = np.mean([yearly[y] for y in late], axis=0)
ok = np.isfinite(Xe).all(axis=1) & np.isfinite(Xl).all(axis=1)
model = HistGradientBoostingRegressor(monotonic_cst=[-1, -1, 1], max_iter=300, learning_rate=0.05,
                                      max_leaf_nodes=31, min_samples_leaf=200, random_state=42).fit(Xe[ok], ye[ok])
pred = np.clip(ye[ok] + model.predict(Xl[ok]) - model.predict(Xe[ok]), 0, 366)
ye, yl = ye[ok], yl[ok]
R = {"check_mean_all_years": float(np.mean([yearly[y] for y in range(2001, 2024)], axis=0).mean()),
     "stored_mean": float(C.snow.mean()),
     "climate_change_bio1": float((Xl[ok, 0] - Xe[ok, 0]).mean()),
     "snow_early": float(ye.mean()), "snow_late_observed": float(yl.mean()), "snow_late_predicted": float(pred.mean()),
     "over90_early": int((ye >= 90).sum()), "over90_late_observed": int((yl >= 90).sum()),
     "over90_late_predicted": int((pred >= 90).sum()),
     "mae_model": float(np.mean(np.abs(pred - yl))), "mae_no_change": float(np.mean(np.abs(ye - yl))),
     "corr_change": float(np.corrcoef(pred - ye, yl - ye)[0, 1])}
json.dump(R, open(ROOT / "outputs/v2/snow_temporal.json", "w"), indent=1)
print(json.dumps(R, indent=1))
