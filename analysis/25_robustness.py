"""
Robustness numbers for the supplement: index variants, forest cells without the
buffer, elevation fifths, the summer comparison under two reference periods and
by climate model, and how far future climate leaves the snow model's range.
Run from the repository root after scripts/16 and 17.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from pyproj import Transformer
from scipy.stats import spearmanr

ROOT = Path.cwd()
src = (Path(__file__).with_name("16_access_index_v2.py")).read_text(encoding="utf-8")
head = src.split("# ── 2. spatial structure")[0].replace('wdf.to_csv(OUT / "weights.csv", index=False)', "")
ns = {"__file__": str(Path(__file__).with_name("16_access_index_v2.py"))}
exec(head, ns)
grid, X, names, idx0, m05 = ns["grid"], ns["X"], ns["names"], ns["idx_val"], ns["m05"]
w0 = ns["w"]

C = pd.read_pickle(ROOT / "outputs/v2/cells.pkl")
ok = np.isfinite(grid["snow_days_mean"].values.astype(float))
metric = grid.geometry.to_crs("EPSG:32636").centroid
ll = metric.to_crs("EPSG:4326")
# align the cell table with the grid by coordinates
key = pd.MultiIndex.from_arrays([ll.x.values.round(5), ll.y.values.round(5)])
pos = key.get_indexer(pd.MultiIndex.from_arrays([C.lon.values.round(5), C.lat.values.round(5)]))
assert (pos >= 0).all() and np.allclose(idx0[pos], C.idx.values, atol=1e-6)

def sample(path):
    with rasterio.open(path) as r:
        t = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True)
        x, y = t.transform(C.lon.values, C.lat.values)
        v = np.array([a[0] for a in r.sample(zip(x, y))], dtype=float)
        if r.nodata is not None:
            v[v == r.nodata] = np.nan
    return v

forest = sample(ROOT / "data/rasters/forest_mask_1km.tif") == 1
elev = sample(ROOT / "data/rasters/_srtm_250m.tif")

warm = (C.dt_s245_50 > C.dt_s245_50.median()).values
rel = C.dr_s245_50 / C.rain
dry = (rel < rel.median()).values
both = warm & dry
snow, fut = C.snow.values, C.snow_s245_50.values

rt = ns["gpd"].read_file(ROOT / "data/fire_cache/ogm_response_time.gpkg", engine="pyogrio").to_crs(grid.crs)
g = grid[["geometry"]].copy(); g["_i"] = np.arange(len(grid))
j = ns["gpd"].sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
cell = j.groupby("_i")["response_min"].agg(["median", "count"]); cell = cell[cell["count"] >= 2]
vi, y = cell.index.values, cell["median"].values


m17 = {"s245_50": ("ssp245_50", "ssp245", "2041-2060"), "s245_90": ("ssp245_90", "ssp245", "2081-2100"),
       "s585_50": ("ssp585_50", "ssp585", "2041-2060"), "s585_90": ("ssp585_90", "ssp585", "2081-2100")}
MODELS = ["BCC-CSM2-MR", "CNRM-CM6-1", "IPSL-CM6A-LR", "MRI-ESM2-0"]
WC = ROOT / "data" / "worldclim"
with rasterio.open(WC / "baseline" / "wc2.1_2.5m_bio1.tif") as s_:
    T = s_.transform
r_, c_ = (np.asarray(v) for v in rasterio.transform.rowcol(T, C.lon.values, C.lat.values))


def take(path, band):
    with rasterio.open(path) as s_:
        return s_.read(band)[r_, c_].astype(float)


base = {b: take(WC / "baseline" / f"wc2.1_2.5m_bio{b}.tif", 1) for b in (5, 18)}
fut = {k: {m: {b: take(WC / f / f"wc2.1_2.5m_bioc_{m}_{ssp}_{per}.tif", b) for b in (1, 5, 11, 18, 19)} for m in MODELS}
       for k, (f, ssp, per) in m17.items()}
obs = np.load(WC / "observed_bio_turkey_2001_2023.npz")
pres = {b: obs[f"bio{b}"][r_ - int(obs["row_off"]), c_ - int(obs["col_off"])].astype(float) for b in (1, 11, 19)}
hi = C.cls.values >= 4
R = {}


def shares(dt, rel, m):
    both = (dt > np.median(dt)) & (rel < np.median(rel))
    return [round(float(100 * both[hi & m].mean()), 1), round(float(100 * both[~hi & m].mean()), 1)]


every = np.ones(len(C), bool)
R["summer"] = {}
for k in m17:
    dt, dr = C[f"dt_{k}"].values, C[f"dr_{k}"].values
    fr = dr + C.rain.values
    per = [shares(fut[k][m][5] - C.tmax.values, (fut[k][m][18] - C.rain.values) / C.rain.values, every) for m in MODELS]
    R["summer"][k] = {"present": shares(dt, dr / C.rain.values, every),
                      "forest_only": shares(dt, dr / C.rain.values, forest),
                      "baseline_1970_2000": shares(dt + C.tmax.values - base[5], (fr - base[18]) / base[18], every),
                      "models_hi": [min(p[0] for p in per), max(p[0] for p in per)],
                      "models_other": [min(p[1] for p in per), max(p[1] for p in per)]}

q = np.percentile(elev, [0, 20, 40, 60, 80, 100])
R["elevation"] = []
for a, b in zip(q[:-1], q[1:]):
    m = (elev >= a) & (elev <= b)
    R["elevation"].append({"from": float(a), "to": float(b), "both": shares(C.dt_s245_50.values,
                                                                          C.dr_s245_50.values / C.rain.values, m),
                           "snow_loss": [float((C.snow - C.snow_s245_50)[m & hi].mean()),
                                         float((C.snow - C.snow_s245_50)[m & ~hi].mean())]})

R["forest"] = {"cells": int(forest.sum()), "today": {"mean": float(C.snow[forest].mean()),
                                                     "over90": int((C.snow[forest] >= 90).sum())}}
for k in m17:
    R["forest"][k] = {"mean": float(C[f"snow_{k}"][forest].mean()), "over90": int((C[f"snow_{k}"][forest] >= 90).sum())}

rng_ = {b: (np.nanmin(pres[b]), np.nanmax(pres[b])) for b in (1, 11, 19)}
R["outside_training_range_pct"] = {}
for k in m17:
    out = [np.any([(fut[k][m][b] < rng_[b][0]) | (fut[k][m][b] > rng_[b][1]) for b in (1, 11, 19)], axis=0)
           for m in MODELS]
    R["outside_training_range_pct"][k] = round(float(100 * np.mean(out)), 1)
    # share of cells that are warmer than anything the model was fitted on
    R.setdefault("warmer_than_training_pct", {})[k] = round(float(100 * np.mean(
        [fut[k][m][1] > rng_[1][1] for m in MODELS])), 1)

R["class_model_range"] = {}
for k in ("s245_50", "s585_90"):
    R["class_model_range"][k] = {}
    for cl_ in range(1, 6):
        m = C.cls.values == cl_
        d_t = [float(np.nanmean(fut[k][g_][5][m] - C.tmax.values[m])) for g_ in MODELS]
        d_r = [float(100 * np.nanmean(fut[k][g_][18][m] - C.rain.values[m]) / C.rain.values[m].mean()) for g_ in MODELS]
        R["class_model_range"][k][str(cl_)] = {"dt": [min(d_t), max(d_t)], "dr_pct": [min(d_r), max(d_r)]}


def variant(label, idx):
    cl = np.digitize(idx, np.percentile(idx, [20, 40, 60, 80])) + 1
    c = cl[pos]
    h = c >= 4
    dt, rel = C.dt_s245_50.values, C.dr_s245_50.values / C.rain.values
    both = (dt > np.median(dt)) & (rel < np.median(rel))
    return {"variant": label, "rho": float(spearmanr(idx[vi], y).statistic),
            "resp": [float(np.median(y[cl[vi] == 1])), float(np.median(y[cl[vi] == 5]))],
            "both": [float(100 * both[h].mean()), float(100 * both[~h].mean())],
            "loss": [float((snow - fut_)[h].mean()), float((snow - fut_)[~h].mean())],
            "loss_pct": [float(100 * (snow - fut_)[h].sum() / snow[h].sum()),
                         float(100 * (snow - fut_)[~h].sum() / snow[~h].sum())],
            "same_high": float(100 * (h & hi).sum() / hi.sum())}


def weights_nocap(Xs, nm, dimw):
    P = Xs / Xs.sum(0)
    logP = np.where(P > 0, np.log(np.where(P > 0, P, 1)), 0)
    d = 1 - (-(P * logP).sum(0) / np.log(len(Xs)))
    w = np.zeros(len(nm))
    for pref, dw in dimw.items():
        i = [k for k, v in enumerate(nm) if v.startswith(pref)]
        w[i] = dw * d[i] / d[i].sum()
    return w / w.sum()


fut_ = C.snow_s245_50.values
V = [variant("As used in the article", idx0)]
keep = [i for i, v in enumerate(names) if v != "S5"]
V.append(variant("Snow cover removed", np.clip(X[:, keep] @ ns["original"](X[:, keep], [names[i] for i in keep])[0], 0, 1)))
saved = dict(m05.DIM_WEIGHTS)
m05.DIM_WEIGHTS.update({"Physical": 0.5, "Network": 0.5})
V.append(variant("Equal dimension weights", np.clip(X @ ns["original"](X, names)[0], 0, 1)))
m05.DIM_WEIGHTS.update(saved)
V.append(variant("No 50% cap", X @ weights_nocap(X, names, {"S": 0.35, "N": 0.25})))
V.append(variant("All variables equal", X.mean(1)))
R["variants"] = V
json.dump(R, open(ROOT / "outputs/v2/robustness_r1.json", "w"), indent=1)
print(json.dumps(R))
