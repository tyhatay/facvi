"""
Additional checks on the evaluation and on the snow projection.
  A. Circularity: does the index still separate response times without the fire-facility
     distances, and among places equally far from a fire management centre?
  B. Spatial dependence: intervals under different block sizes, a clustered logistic
     model of late arrival, residual spatial autocorrelation.
  C. Uncertainty of projected snow cover from the four climate models AND the snow model
     (block-bootstrap refits).
Run from the repository root after analysis/16 and 28. Usage: python analysis/30_revision_checks.py [A|B|C]
Writes outputs/checks/checks_<part>.json
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path.cwd()
OUT = ROOT / "outputs" / "checks"
OUT.mkdir(parents=True, exist_ok=True)
PART = sys.argv[1] if len(sys.argv) > 1 else "A"

src16 = (ROOT / "analysis/16_access_index_v2.py").read_text(encoding="utf-8")
head = src16.split("# ── 2. spatial structure")[0].replace('wdf.to_csv(OUT / "weights.csv", index=False)', "")
ns = {"__file__": str(ROOT / "analysis/16_access_index_v2.py")}
exec(head, ns)
grid, X, names, idx, w = ns["grid"], ns["X"], ns["names"], ns["idx_val"], ns["w"]
cls = np.asarray(ns["cls"])
original = ns["original"]
col = {v: X[:, i] for i, v in enumerate(names)}
metric = grid.geometry.to_crs("EPSG:32636").centroid
ll = metric.to_crs("EPSG:4326")
lon, lat = ll.x.values, ll.y.values


def blocks_of(size):
    return (metric.x.values // size).astype(int) * 10000 + (metric.y.values // size).astype(int)


block = blocks_of(100000)
R = {}


def fires():
    rt = gpd.read_file(ROOT / "data/fire_cache/ogm_response_time.gpkg", engine="pyogrio").to_crs(grid.crs)
    g = grid[["geometry"]].copy()
    g["_i"] = np.arange(len(grid))
    j = gpd.sjoin(rt[["response_min", "geometry"]].reset_index(drop=True), g, how="inner", predicate="within")
    j["late"] = (j.response_min > 20).astype(float)
    return j


def cell_table(j):
    c = j.groupby("_i")["response_min"].agg(["median", "count"])
    c = c[c["count"] >= 2]
    return c.index.values, c["median"].values


def boot_rho(score, vi, y, size, n=1000, other=None):
    b = blocks_of(size)[vi]
    groups = [np.where(b == u)[0] for u in np.unique(b)]
    rng = np.random.default_rng(42)
    out = []
    for _ in range(n):
        s = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        r = spearmanr(score[vi][s], y[s]).statistic
        if other is not None:
            r -= spearmanr(other[vi][s], y[s]).statistic
        out.append(r)
    return [round(float(np.percentile(out, q)), 3) for q in (2.5, 97.5)]


if PART == "A":
    j = fires()
    vi, y = cell_table(j)
    variants = {"full": idx}
    for label, drop in (("without_N4_N5", ("N4", "N5")), ("without_N5", ("N5",))):
        keep = [i for i, v in enumerate(names) if v not in drop]
        wk = original(X[:, keep], [names[i] for i in keep])[0]
        variants[label] = X[:, keep] @ wk
    for label, s in variants.items():
        k = np.searchsorted(np.quantile(s, [0.2, 0.4, 0.6, 0.8]), s, side="left") + 1
        jk = k[j["_i"].values]
        R[label] = {"rho": round(float(spearmanr(s[vi], y).statistic), 3), "rho_ci": boot_rho(s, vi, y, 100000),
                    "median_by_class": [float(np.median(y[k[vi] == c])) for c in range(1, 6)],
                    "late_pct_by_class": [round(float(100 * j.late.values[jk == c].mean()), 1) for c in range(1, 6)],
                    "fires_by_class": [int((jk == c).sum()) for c in range(1, 6)]}
    # same distance to a fire management centre: classes 4-5 against 1-3 inside each distance tenth
    tenth = pd.qcut(col["N5"], 10, labels=False)
    j["tenth"], j["hard"], j["block"] = tenth[j["_i"].values], cls[j["_i"].values] >= 4, block[j["_i"].values]

    def gap(frame):
        t = frame.groupby(["tenth", "hard"]).late.agg(["mean", "size"]).unstack()
        t = t[(t[("size", False)] >= 20) & (t[("size", True)] >= 20)]
        diff = 100 * (t[("mean", True)] - t[("mean", False)]).values
        return float(np.average(diff, weights=t["size"].min(axis=1).values)), diff

    point, diff = gap(j)
    groups = [g for _, g in j[["block", "tenth", "hard", "late"]].groupby("block")]
    rng = np.random.default_rng(42)
    bs = [gap(pd.concat([groups[k] for k in rng.integers(0, len(groups), len(groups))]))[0] for _ in range(1000)]
    R["same_distance_to_centre"] = {"points": round(point, 1), "ci95": [round(float(np.percentile(bs, q)), 1) for q in (2.5, 97.5)],
                                    "tenths": int(len(diff)), "tenths_positive": int((diff > 0).sum()),
                                    "by_tenth": [round(float(v), 1) for v in diff]}

if PART == "B":
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    j = fires()
    vi, y = cell_table(j)
    slope_dist = col["S1"] + col["N5"]
    R["rho_ci_by_block_km"] = {s // 1000: {"index": boot_rho(idx, vi, y, s), "index_minus_slope_distance": boot_rho(idx, vi, y, s, other=slope_dist)}
                               for s in (50000, 100000, 200000)}
    i = j["_i"].values
    d = pd.DataFrame({"late": j.late.values, "hard": (cls[i] >= 4).astype(int), "cls": cls[i],
                      "dist": (col["N5"][i] - col["N5"].mean()) / col["N5"].std(), "block": block[i]})
    for label, f in (("hard", "late ~ hard"), ("hard_and_distance", "late ~ hard + dist"), ("classes", "late ~ C(cls)")):
        res = smf.gee(f, groups="block", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = res.conf_int()
        R["gee_" + label] = {k: {"or": round(float(np.exp(res.params[k])), 2), "ci95": [round(float(np.exp(ci.loc[k, q])), 2) for q in (0, 1)],
                                 "p": float(res.pvalues[k])} for k in res.params.index if k != "Intercept"}
    # residual autocorrelation of cell median response after removing the index
    ly = np.log(y)
    A = np.column_stack([np.ones(len(vi)), idx[vi]])
    resid = ly - A @ np.linalg.lstsq(A, ly, rcond=None)[0]
    xy = np.column_stack([metric.x.values[vi], metric.y.values[vi]])
    nb = cKDTree(xy).query(xy, 9)[1][:, 1:]

    def moran(v):
        z = v - v.mean()
        return float((z[:, None] * z[nb]).sum() / 8 / (z ** 2).sum())

    rng = np.random.default_rng(42)
    for label, v in (("response", ly), ("residual", resid)):
        obs = moran(v)
        perm = np.array([moran(rng.permutation(v)) for _ in range(999)])
        R["moran_" + label] = {"I": round(obs, 3), "p": float((1 + (perm >= obs).sum()) / 1000)}

if PART == "C":
    import rasterio

    for name, val in (("metric", metric), ("ll", ll), ("lon", lon), ("lat", lat), ("N", len(grid))):
        ns[name] = val
    part = src16[src16.index("MODELS = ["):src16.index('out_snow, R["snow"]')]
    ns.setdefault("block", block)
    exec(part, ns)
    feats, make, fut, present, ok, snow = (ns[k] for k in ("feats", "make", "fut", "present", "ok", "snow"))
    MODELS, SCEN = ns["MODELS"], ns["SCEN"]
    with rasterio.open(ROOT / "data/rasters/forest_mask_1km.tif") as s:
        from pyproj import Transformer
        x, y_ = Transformer.from_crs("EPSG:4326", s.crs, always_xy=True).transform(lon[ok], lat[ok])
        forest = np.array([a[0] for a in s.sample(zip(x, y_))]) == 1
    Xc, yc = feats(present, ok), snow[ok]
    hard = cls[ok] >= 4
    Xf = {}
    for lab, *_ in SCEN:
        for mod in MODELS:
            f = feats(fut[lab][mod], ok)
            Xf[lab, mod] = np.where(np.isfinite(f), f, Xc)
    b_ok = block[ok]
    ub, inv = np.unique(b_ok, return_inverse=True)
    rng = np.random.default_rng(42)
    n_boot = 100
    rows = []

    def describe(values):
        return {"over90_domain": int((values >= 90).sum()), "over90_forest": int((values[forest] >= 90).sum()),
                "mean": float(values.mean()), "loss_hard": float((yc - values)[hard].mean()),
                "loss_other": float((yc - values)[~hard].mean())}

    for b in range(n_boot + 1):                       # b = 0 is the model fitted to all cells
        weight = np.ones(len(yc)) if b == 0 else np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))[inv].astype(float)
        use = weight > 0
        model = make().fit(Xc[use], yc[use], sample_weight=weight[use])
        fitted = model.predict(Xc)
        for lab, *_ in SCEN:
            per = [np.clip(yc + model.predict(Xf[lab, m]) - fitted, 0, 366) for m in MODELS]
            for m, v in zip(MODELS, per):
                rows.append({"boot": b, "scenario": lab, "model": m, **describe(v)})
            rows.append({"boot": b, "scenario": lab, "model": "ensemble", **describe(np.mean(per, axis=0))})
        if b % 10 == 0:
            print("refit", b, flush=True)
            pd.DataFrame(rows).to_csv(OUT / "snow_uncertainty_draws.csv", index=False)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "snow_uncertainty_draws.csv", index=False)
    R["today"] = describe(yc)
    keys = ["over90_domain", "over90_forest", "mean", "loss_hard", "loss_other"]

    def span(frame, k):
        return [round(float(frame[k].quantile(q)), 1) for q in (0.025, 0.975)]

    for lab, *_ in SCEN:
        s = t[t.scenario == lab]
        R[lab] = {k: {"central": round(float(s[(s.boot == 0) & (s.model == "ensemble")][k].iloc[0]), 1),
                      "climate_models_only": [round(float(v), 1) for v in (s[(s.boot == 0) & (s.model != "ensemble")][k].min(),
                                                                          s[(s.boot == 0) & (s.model != "ensemble")][k].max())],
                      "snow_model_only_95": span(s[(s.boot > 0) & (s.model == "ensemble")], k),
                      "both_95": span(s[(s.boot > 0) & (s.model != "ensemble")], k)} for k in keys}

(OUT / f"checks_{PART}.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
print(json.dumps(R, indent=1))
